//! Rank-specialized WGPU roll (also used by Metal).

use core::{any::TypeId, fmt::Write};

use eunomia::Pod;
use hephaestus_core::domain::roll::device::plan_roll;
use hephaestus_core::{
    BlockWidth, DialectScalar, HephaestusError, Result, RollOps, StridedView, Wgsl,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{encode_compute_pass, try_cached_pipeline};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

fn uniform_size<const N: usize>() -> usize {
    16 * (1 + N.max(1))
}

fn roll_shader<T: DialectScalar<Wgsl>, const N: usize>(width: BlockWidth) -> String {
    let mut axes = String::new();
    for d in (0..N).rev() {
        let coord = if d == 0 {
            "let c = rem;"
        } else {
            "let q = rem / axis.x;\n        let c = rem - q * axis.x;\n        rem = q;"
        };
        write!(
            axes,
            r"    {{
        let axis = rmeta.axes[{d}];
        {coord}
        let src = select(axis.x - (axis.w - c), c - axis.w, c >= axis.w);
        input_offset += src * axis.y;
        output_offset += c * axis.z;
    }}
"
        )
        .expect("writing to a string");
    }
    let remainder = if N == 0 { "" } else { "var rem = i;" };
    format!(
        r#"{prelude}struct RollMeta {{
    offsets: vec4<u32>,
    axes: array<vec4<u32>, {slots}>,
}}

@group(0) @binding(0) var<uniform> rmeta: RollMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= rmeta.offsets.z) {{
        return;
    }}
    {remainder}
    var input_offset = rmeta.offsets.x;
    var output_offset = rmeta.offsets.y;
{axes}    out[output_offset] = input[input_offset];
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        slots = N.max(1),
        wg = width.get(),
    )
}

struct RollKernel<const N: usize>;

/// WGPU device marker implementing [`hephaestus_core::RollOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuRollOps;

impl<T> RollOps<WgpuDevice, T> for WgpuRollOps
where
    T: DialectScalar<Wgsl> + Pod,
{
    fn roll_into<const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, N>,
        shifts: &[isize],
        dims: &[usize],
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()> {
        roll_into::<T, N>(device, input, shifts, dims, output, BlockWidth::DEFAULT)
    }
}

/// Write `input` circularly shifted by `shifts[k]` along `dims[k]` at a
/// caller-selected [`BlockWidth`].
///
/// # Errors
///
/// Returns a typed dispatch error when `shifts` and `dims` disagree in
/// length, a dim is out of range, the output shape is not the input shape,
/// the output buffer aliases the input buffer, a layout is unsupported,
/// or the backend dispatch fails.
pub fn roll_into<T, const N: usize>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, N>,
    shifts: &[isize],
    dims: &[usize],
    output: StridedView<'_, WgpuBuffer<T>, N>,
    block_width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod,
{
    let Some(plan) = plan_roll(
        &input,
        shifts,
        dims,
        &output,
        output.buffer.aliases(input.buffer),
    )?
    else {
        return Ok(());
    };
    let groups = plan.offsets[2].div_ceil(block_width.get());
    let limit = device.inner().limits().max_compute_workgroups_per_dimension;
    if groups > limit {
        return Err(HephaestusError::DispatchFailed {
            message: format!("roll requires {groups} workgroups, device limit is {limit}"),
        });
    }

    let bytes = &eunomia::layout::bytes_of(&plan)[..uniform_size::<N>()];
    let meta_buffer = device.get_uniform_buffer(
        u64::try_from(bytes.len()).expect("roll uniforms fit the buffer-size word"),
    )?;
    device.queue().write_buffer(&meta_buffer, 0, bytes);

    let pipeline = try_cached_pipeline(
        device,
        (
            TypeId::of::<RollKernel<N>>(),
            TypeId::of::<T>(),
            block_width.get(),
        ),
        "hephaestus-roll",
        || roll_shader::<T, N>(block_width),
    )?;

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
            label: Some("hephaestus-roll"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

    let mut encoder = device
        .inner()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hephaestus-roll"),
        });
    encode_compute_pass(
        &mut encoder,
        &pipeline,
        &bind_group,
        groups,
        "hephaestus-roll",
    );
    device.queue().submit(Some(encoder.finish()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga::{
        front::wgsl::parse_str,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    fn check_shader<const N: usize>(bytes: usize) {
        let source = roll_shader::<f32, N>(BlockWidth::DEFAULT);
        assert_eq!(uniform_size::<N>(), bytes);
        assert_eq!(source.matches("rem /").count(), N.saturating_sub(1));
        let module = parse_str(&source).expect("roll WGSL");
        assert!(module.types.iter().any(|(_, ty)| {
            ty.name.as_deref() == Some("RollMeta")
                && matches!(ty.inner, wgpu::naga::TypeInner::Struct { span, .. }
                    if usize::try_from(span) == Ok(bytes))
        }));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("valid roll module");
    }

    #[test]
    fn roll_wgsl_uses_only_rank_specific_metadata_and_divisions() {
        check_shader::<0>(32);
        check_shader::<1>(32);
        check_shader::<2>(48);
        check_shader::<3>(64);
        check_shader::<8>(144);
    }
}
