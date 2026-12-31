//! WGPU implementation of [`hephaestus_core::InterpolationOps`].
//!
//! One thread per `(lane, out_idx)` pair (flat-dispatched over
//! `lanes * out_len`) computes its own mapped source coordinate and samples
//! or blends directly — no shared state between threads, so the kernel needs
//! no synchronization. `mode` and `axis` are baked into the generated WGSL
//! at pipeline-cache-key granularity (matching `arg_reduce_seam`'s
//! convention), so each combination monomorphizes to its own kernel with no
//! per-invocation branch on either.

use std::any::TypeId;

use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, DialectScalar, HephaestusError, InterpolationMode, InterpolationOps, Result,
    StridedView, Wgsl, validate_interpolation_shape,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{cached_pipeline, encode_compute_pass, workgroups};
use crate::application::strided::{map_layout_err, to_i32, to_u32};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// WGSL `InterpolationMeta` uniform. Every field is a full `vec4` for the
/// same reason `ArgReduceMeta` documents (ADR 0063): WGSL's uniform address
/// space aligns each member to its own size, and packing anything smaller
/// than `vec4` ahead of one would let the compiler silently insert padding
/// that desynchronizes this struct's Rust-side layout.
///
/// `in_strides`/`out_strides` use lanes `[axis, other]`; lanes `[2]`/`[3]`
/// are unused padding. `offsets` is `[in_offset, out_offset, 0, 0]`.
/// `params` is `[in_len, out_len, lanes, 0]`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InterpolationMeta {
    in_strides: [i32; 4],
    out_strides: [i32; 4],
    offsets: [u32; 4],
    params: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<InterpolationMeta>() == 64);

const WGSL_INTERPOLATION_META: &str = r"struct InterpolationMeta {
    in_strides: vec4<i32>,
    out_strides: vec4<i32>,
    offsets: vec4<u32>,
    params: vec4<u32>,
}
";

struct InterpolationKernel;

fn interpolation_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    mode: InterpolationMode,
) -> String {
    let ty = T::TYPE_TOKEN;
    let sample_body = match mode {
        InterpolationMode::Nearest => format!(
            r"    var value: {ty};
    if (frac < {ty}(0.5)) {{
        value = input[u32(lower_off)];
    }} else {{
        let upper = min(lower + 1u, in_len - 1u);
        let upper_off = in_base + i32(upper) * ameta.in_strides.x;
        value = input[u32(upper_off)];
    }}"
        ),
        InterpolationMode::Linear => r"    let upper = min(lower + 1u, in_len - 1u);
    let upper_off = in_base + i32(upper) * ameta.in_strides.x;
    let lower_val = input[u32(lower_off)];
    let upper_val = input[u32(upper_off)];
    let value = lower_val + (upper_val - lower_val) * frac;"
            .to_string(),
    };
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> ameta: InterpolationMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let in_len = ameta.params.x;
    let out_len = ameta.params.y;
    let lanes = ameta.params.z;
    let total = lanes * out_len;
    if (gid.x >= total) {{
        return;
    }}
    let lane = gid.x / out_len;
    let out_idx = gid.x % out_len;

    let in_base = i32(ameta.offsets.x) + i32(lane) * ameta.in_strides.y;
    var lower: u32 = 0u;
    var frac: {ty} = {ty}(0.0);
    if (in_len > 1u && out_len > 1u) {{
        // Exact 32x32->64-bit unsigned mul + shift-subtract div/rem avoids f16
        // overflow and f32 precision loss above 2^24.
        let a = out_idx;
        let b = in_len - 1u;
        let den = out_len - 1u;
        let a_lo = a & 0xffffu;
        let a_hi = a >> 16u;
        let b_lo = b & 0xffffu;
        let b_hi = b >> 16u;
        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;
        let mid = p1 + p2;
        let carry_mid = select(0u, 65536u, mid < p1);
        let lo = p0 + (mid << 16u);
        let carry_lo = select(0u, 1u, lo < p0);
        let hi = p3 + (mid >> 16u) + carry_mid + carry_lo;
        var q: u32 = 0u;
        var r: u32 = 0u;
        if (hi == 0u) {{
            q = lo / den;
            r = lo % den;
        }} else {{
            for (var bit: i32 = 31; bit >= 0; bit = bit - 1) {{
                let next_bit = (hi >> u32(bit)) & 1u;
                let r_high = (r >> 31u) != 0u;
                r = (r << 1u) | next_bit;
                if (r_high || r >= den) {{
                    r = r - den;
                }}
            }}
            for (var bit: i32 = 31; bit >= 0; bit = bit - 1) {{
                let shift = u32(bit);
                let next_bit = (lo >> shift) & 1u;
                let r_high = (r >> 31u) != 0u;
                r = (r << 1u) | next_bit;
                if (r_high || r >= den) {{
                    r = r - den;
                    q = q | (1u << shift);
                }}
            }}
        }}
        lower = min(q, in_len - 1u);
        frac = {ty}(f32(r) / f32(den));
    }}
    let lower_off = in_base + i32(lower) * ameta.in_strides.x;

{sample_body}

    let out_off = i32(ameta.offsets.y) + i32(lane) * ameta.out_strides.y
        + i32(out_idx) * ameta.out_strides.x;
    out[u32(out_off)] = value;
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_INTERPOLATION_META,
        ty = ty,
        wg = width.get(),
        sample_body = sample_body,
    )
}

/// WGPU device marker implementing [`InterpolationOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuInterpolationOps;

impl<T> InterpolationOps<WgpuDevice, T> for WgpuInterpolationOps
where
    T: DialectScalar<Wgsl> + Pod,
{
    fn interpolate_axis_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        mode: InterpolationMode,
        output: StridedView<'_, WgpuBuffer<T>, 2>,
    ) -> Result<()> {
        let in_layout = input.layout;
        let out_layout = output.layout;
        let (lanes, in_len, out_len) =
            validate_interpolation_shape(axis, in_layout.shape(), out_layout.shape())?;

        in_layout
            .validate_storage_len(input.buffer.len)
            .map_err(map_layout_err)?;
        out_layout
            .validate_storage_len(output.buffer.len)
            .map_err(map_layout_err)?;
        if !out_layout.is_injective().map_err(map_layout_err)? {
            return Err(HephaestusError::DispatchFailed {
                message: "interpolation output layout must be non-overlapping".to_string(),
            });
        }
        if lanes == 0 {
            return Ok(());
        }
        let block_width = BlockWidth::DEFAULT;
        let other = 1 - axis;

        let in_strides = in_layout.strides();
        let out_strides = out_layout.strides();
        let meta = InterpolationMeta {
            in_strides: [
                to_i32(in_strides[axis], "input stride")?,
                to_i32(in_strides[other], "input stride")?,
                0,
                0,
            ],
            out_strides: [
                to_i32(out_strides[axis], "output stride")?,
                to_i32(out_strides[other], "output stride")?,
                0,
                0,
            ],
            offsets: [
                to_u32(in_layout.offset(), "input offset")?,
                to_u32(out_layout.offset(), "output offset")?,
                0,
                0,
            ],
            params: [
                to_u32(in_len, "input axis length")?,
                to_u32(out_len, "output axis length")?,
                to_u32(lanes, "dispatch size")?,
                0,
            ],
        };

        let meta_buffer =
            device.get_uniform_buffer(WgpuDevice::byte_size::<InterpolationMeta>(1)?)?;
        device
            .queue()
            .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));

        let pipeline = cached_pipeline(
            device,
            (
                TypeId::of::<InterpolationKernel>(),
                TypeId::of::<T>(),
                block_width.get() * 2 + matches!(mode, InterpolationMode::Nearest) as u32,
            ),
            "hephaestus-interpolation",
            || interpolation_shader::<T>(block_width, mode),
        );

        let total =
            lanes
                .checked_mul(out_len)
                .ok_or_else(|| HephaestusError::InvalidConfiguration {
                    message: "interpolation dispatch size overflows".to_string(),
                })?;
        let groups = workgroups(total, block_width)?;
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
                label: Some("hephaestus-interpolation"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });

        let mut encoder = device
            .inner()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hephaestus-interpolation"),
            });
        encode_compute_pass(
            &mut encoder,
            &pipeline,
            &bind_group,
            groups,
            "hephaestus-interpolation",
        );
        device.flush_batch()?;
        device.queue().submit(Some(encoder.finish()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_interpolation_shader_emits_prelude_and_u64_math() {
        let src =
            interpolation_shader::<eunomia::F16>(BlockWidth::DEFAULT, InterpolationMode::Linear);
        assert!(src.starts_with("enable f16;"));
        assert!(src.contains("a_lo * b_lo"));
    }
}
