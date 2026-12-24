//! WGPU implementation of [`hephaestus_core::AdaptivePoolingOps`].
//!
//! One thread per `(lane, out_idx)` pair (flat-dispatched over
//! `lanes * out_len`, matching `interpolation_seam`'s dispatch shape)
//! computes its own `[start, end)` window and reduces it directly — no
//! shared state between threads. The reduction mode and required index width
//! specialize the cached WGSL, with axis order packed in the strides.

use std::any::TypeId;

use eunomia::{Pod, Zeroable};
use hephaestus_core::domain::adaptive_pooling::plan_adaptive_pooling_dispatch;
use hephaestus_core::{
    AdaptivePoolingMode, AdaptivePoolingOps, BlockWidth, DialectScalar, HephaestusError, Result,
    StridedView, Wgsl,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{cached_pipeline, encode_compute_pass};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// WGSL `AdaptivePoolingMeta` uniform. Every field is a full `vec4` for the
/// same reason `ArgReduceMeta` documents (ADR 0063).
///
/// `in_strides`/`out_strides` use lanes `[axis, other]`; lanes `[2]`/`[3]`
/// are unused padding. `offsets` is `[in_offset, out_offset, 0, 0]`.
/// `params` is `[in_len, out_len, work_items, 0]`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AdaptivePoolingMeta {
    in_strides: [i32; 4],
    out_strides: [i32; 4],
    offsets: [u32; 4],
    params: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<AdaptivePoolingMeta>() == 64);

const WGSL_ADAPTIVE_POOLING_META: &str = r"struct AdaptivePoolingMeta {
    in_strides: vec4<i32>,
    out_strides: vec4<i32>,
    offsets: vec4<u32>,
    params: vec4<u32>,
}
";

struct AdaptivePoolingKernel;
struct WideAdaptivePoolingKernel;

const NARROW_WINDOW: &str = r"
fn adaptive_pool_window(out_idx: u32, in_len: u32, out_len: u32) -> vec2<u32> {
    let upper = (out_idx + 1u) * in_len;
    return vec2<u32>((upper - in_len) / out_len, (upper - 1u) / out_len + 1u);
}
";
const WIDE_WINDOW: &str = include_str!("adaptive_pooling_seam/wide_window.wgsl");

fn adaptive_pooling_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    mode: AdaptivePoolingMode,
    wide_windows: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let reduce_body = match mode {
        AdaptivePoolingMode::Average => format!(
            r"    var acc: {ty} = {ty}(0.0);
    for (var i: u32 = start; i < end; i = i + 1u) {{
        acc = acc + input[u32(in_base + i32(i) * ameta.in_strides.x)];
    }}
    let value = acc / {ty}(end - start);"
        ),
        AdaptivePoolingMode::Maximum => format!(
            r"    var acc: {ty} = input[u32(in_base + i32(start) * ameta.in_strides.x)];
    for (var i: u32 = start + 1u; i < end; i = i + 1u) {{
        let candidate = input[u32(in_base + i32(i) * ameta.in_strides.x)];
        if (candidate > acc) {{
            acc = candidate;
        }}
    }}
    let value = acc;"
        ),
    };
    let window = if wide_windows {
        WIDE_WINDOW
    } else {
        NARROW_WINDOW
    };
    format!(
        r#"{meta}
{window}
@group(0) @binding(0) var<uniform> ameta: AdaptivePoolingMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let in_len = ameta.params.x;
    let out_len = ameta.params.y;
    let total = ameta.params.z;
    if (gid.x >= total) {{
        return;
    }}
    let lane = gid.x / out_len;
    let out_idx = gid.x % out_len;

    let bounds = adaptive_pool_window(out_idx, in_len, out_len);
    let start = bounds.x;
    let end = bounds.y;
    let in_base = i32(ameta.offsets.x) + i32(lane) * ameta.in_strides.y;

{reduce_body}

    let out_off = i32(ameta.offsets.y) + i32(lane) * ameta.out_strides.y
        + i32(out_idx) * ameta.out_strides.x;
    out[u32(out_off)] = value;
}}
"#,
        meta = WGSL_ADAPTIVE_POOLING_META,
        ty = ty,
        wg = width.get(),
        reduce_body = reduce_body,
    )
}

/// WGPU device marker implementing [`AdaptivePoolingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuAdaptivePoolingOps;

impl<T> AdaptivePoolingOps<WgpuDevice, T> for WgpuAdaptivePoolingOps
where
    T: DialectScalar<Wgsl> + Pod,
{
    fn adaptive_pool_axis_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        mode: AdaptivePoolingMode,
        output: StridedView<'_, WgpuBuffer<T>, 2>,
    ) -> Result<()> {
        let Some(plan) = plan_adaptive_pooling_dispatch(
            input.layout,
            input.buffer.len,
            output.layout,
            output.buffer.len,
            axis,
        )?
        else {
            return Ok(());
        };
        let block_width = BlockWidth::DEFAULT;
        let groups = plan.work_items.div_ceil(block_width.get());
        let limit = device.inner().limits().max_compute_workgroups_per_dimension;
        if groups > limit {
            return Err(HephaestusError::DispatchFailed {
                message: format!(
                    "adaptive-pooling dispatch requires {groups} workgroups, device limit is {limit}"
                ),
            });
        }
        let wide_windows = plan.wide_windows();

        let meta = AdaptivePoolingMeta {
            in_strides: [plan.input_strides[0], plan.input_strides[1], 0, 0],
            out_strides: [plan.output_strides[0], plan.output_strides[1], 0, 0],
            offsets: [plan.offsets[0], plan.offsets[1], 0, 0],
            params: [plan.in_len, plan.out_len, plan.work_items, 0],
        };

        let meta_buffer =
            device.get_uniform_buffer(WgpuDevice::byte_size::<AdaptivePoolingMeta>(1)?)?;
        device
            .queue()
            .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));

        let pipeline = cached_pipeline(
            device,
            (
                if wide_windows {
                    TypeId::of::<WideAdaptivePoolingKernel>()
                } else {
                    TypeId::of::<AdaptivePoolingKernel>()
                },
                TypeId::of::<T>(),
                block_width.get() * 2 + matches!(mode, AdaptivePoolingMode::Maximum) as u32,
            ),
            "hephaestus-adaptive-pooling",
            || adaptive_pooling_shader::<T>(block_width, mode, wide_windows),
        );

        let mut entries = BindGroupEntries::with_capacity(3);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: meta_buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: input.buffer.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: output.buffer.buffer.as_entire_binding(),
        });
        let bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-adaptive-pooling"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });

        let mut encoder = device
            .inner()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hephaestus-adaptive-pooling"),
            });
        encode_compute_pass(
            &mut encoder,
            &pipeline,
            &bind_group,
            groups,
            "hephaestus-adaptive-pooling",
        );
        device.flush_batch()?;
        device.queue().submit(Some(encoder.finish()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga::{
        front::wgsl::parse_str,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    #[test]
    fn adaptive_pooling_wgsl_validates_both_window_widths_and_modes() {
        for wide in [false, true] {
            for mode in [AdaptivePoolingMode::Average, AdaptivePoolingMode::Maximum] {
                let shader = adaptive_pooling_shader::<f32>(BlockWidth::DEFAULT, mode, wide);
                let module = parse_str(&shader).expect("valid adaptive-pooling WGSL");
                Validator::new(ValidationFlags::all(), Capabilities::empty())
                    .validate(&module)
                    .expect("core WGSL supports both window widths");
            }
        }
    }
}
