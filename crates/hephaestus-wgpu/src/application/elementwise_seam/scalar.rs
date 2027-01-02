use std::any::TypeId;

use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, BlockWidth, DialectScalar, HephaestusError, Result, StridedView, Wgsl,
};

use crate::application::canary;
use crate::application::pipeline::{try_cached_pipeline, workgroups, workgroups_2d};
use crate::application::prepared::{checked_bind_group, device_owner};
use crate::application::strided::{map_layout_err, pad_shape, pad_strides, validate_out};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

use super::types::PreparedElementwise;
use super::types::SeamScalarKernel;
use super::validate::validate_rank;

pub(crate) fn scalar_shader<T: DialectScalar<Wgsl>, Op: BinaryExpr<Wgsl>>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> lmeta: Meta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<uniform> scalar: {ty};
@group(0) @binding(3) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {{
    let g = wid.y * nwg.x + wid.x;
    let max_g = lmeta.offsets.w / {wg}u + select(0u, 1u, (lmeta.offsets.w % {wg}u) != 0u);
    if (g >= max_g) {{ return; }}
    let i = g * {wg}u + lid.x;
    if (i >= lmeta.offsets.w) {{ return; }}
{decode}    let lhs = a[u32(a_off)];
    let rhs = scalar;
    out[u32(o_off)] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        meta = crate::application::strided::WGSL_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        decode = crate::application::strided::WGSL_DECODE,
        expr = <Op as BinaryExpr<Wgsl>>::EXPR,
    )
}

/// Meta-building and bind-group creation for broadcast-scalar dispatches.
pub(crate) fn prepare_scalar_inner<Op, T, const N: usize>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, N>,
    scalar: T,
    output: StridedView<'_, WgpuBuffer<T>, N>,
) -> Result<PreparedElementwise>
where
    Op: BinaryExpr<Wgsl> + 'static,
    T: DialectScalar<Wgsl> + Pod + 'static,
{
    canary::require_template_safe::<T>(device, Op::EXPR, "prepared scalar elementwise")?;
    validate_rank::<N>()?;

    let out_layout = output.layout;
    let a_layout = input
        .layout
        .broadcast(out_layout.shape())
        .map_err(map_layout_err)?;
    a_layout
        .validate_storage_len(input.buffer.len)
        .map_err(map_layout_err)?;
    if output.buffer.aliases(input.buffer) {
        return Err(HephaestusError::DispatchFailed {
            message: "output buffer must not alias input buffer".to_string(),
        });
    }
    let len = validate_out(output.buffer, out_layout)?;
    if len == 0 {
        return Ok(PreparedElementwise {
            owner: device_owner(device),
            pipeline: None,
            bind_group: None,
            groups_x: 0,
            groups_y: 0,
            _meta_buffer: None,
            _scalar_buffer: None,
        });
    }

    let meta = crate::application::strided::StridedMeta {
        shape: pad_shape(out_layout.shape())?,
        a_strides: pad_strides(a_layout.strides())?,
        b_strides: [0; 8],
        out_strides: pad_strides(out_layout.strides())?,
        offsets: [
            crate::application::strided::to_u32(a_layout.offset(), "input offset")?,
            0,
            crate::application::strided::to_u32(out_layout.offset(), "output offset")?,
            crate::application::strided::to_u32(len, "dispatch size")?,
        ],
    };

    let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
    let pipeline = try_cached_pipeline(
        device,
        (
            TypeId::of::<SeamScalarKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-scalar",
        || scalar_shader::<T, Op>(BlockWidth::DEFAULT),
    )?;

    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<
        crate::application::strided::StridedMeta,
    >(1)?)?;

    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));

    let scalar_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<T>(1)?.max(4))?;
    WgpuDevice::with_padded_host_bytes(core::slice::from_ref(&scalar), |scalar_bytes| {
        device.queue().write_buffer(&scalar_buffer, 0, scalar_bytes);
        Ok(())
    })?;

    let bind_group = checked_bind_group(
        device,
        &pipeline,
        "hephaestus-seam-scalar",
        &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: meta_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: input.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scalar_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: output.buffer.as_entire_binding(),
            },
        ],
    )?;

    Ok(PreparedElementwise {
        owner: device_owner(device),
        pipeline: Some(pipeline),
        bind_group: Some(bind_group),
        groups_x,
        groups_y,
        _meta_buffer: Some(std::sync::Arc::new(meta_buffer)),
        _scalar_buffer: Some(std::sync::Arc::new(scalar_buffer)),
    })
}
