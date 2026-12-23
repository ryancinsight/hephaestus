use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, BlockWidth, ComputeDevice, DialectScalar, HephaestusError, Result, Wgsl,
};

use super::reject_output_alias;
use crate::application::canary;
use crate::application::pipeline::{cached_pipeline, workgroups};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// ZST wrapper to generate a unique TypeId in the pipeline cache for scalar operations.
struct ScalarOpWrapper<Op>(core::marker::PhantomData<Op>);

fn shader_source<Op: BinaryExpr<Wgsl>, T: DialectScalar<Wgsl>>(width: BlockWidth) -> String {
    format!(
        r#"{prelude}@group(0) @binding(0) var<storage, read> a: array<{ty}>;
@group(0) @binding(1) var<uniform> scalar: {ty};
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&out)) {{
        return;
    }}
    let lhs = a[i];
    let rhs = scalar;
    out[i] = {expr};
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        expr = <Op as BinaryExpr<Wgsl>>::EXPR,
    )
}

/// Run `out[i] = op(a[i], scalar)` on the device into distinct caller-owned storage.
pub fn scalar_elementwise_into<Op, T>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    scalar: T,
    out: &WgpuBuffer<T>,
    width: BlockWidth,
) -> Result<()>
where
    Op: BinaryExpr<Wgsl>,
    T: DialectScalar<Wgsl> + Pod,
{
    canary::require_template_safe::<T>(device, Op::EXPR, "scalar elementwise")?;
    if out.len != a.len {
        return Err(HephaestusError::LengthMismatch {
            host_len: out.len,
            device_len: a.len,
        });
    }
    reject_output_alias("scalar", a, out)?;
    if out.len == 0 {
        return Ok(());
    }
    let groups = workgroups(out.len, width)?;

    let scalar_bytes = WgpuDevice::padded_host_bytes(core::slice::from_ref(&scalar))?;
    let scalar_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<T>(1)?.max(4))?;

    device
        .queue()
        .write_buffer(&scalar_buffer, 0, &scalar_bytes);

    let key = (
        std::any::TypeId::of::<ScalarOpWrapper<Op>>(),
        std::any::TypeId::of::<T>(),
        width.get(),
    );
    let pipeline = cached_pipeline(device, key, "hephaestus-scalar", || {
        shader_source::<Op, T>(width)
    });

    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-scalar"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scalar_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.buffer.as_entire_binding(),
                },
            ],
        });
    device.submit_or_batch("hephaestus-scalar", [scalar_buffer], |encoder| {
        crate::application::pipeline::encode_compute_pass(
            encoder,
            &pipeline,
            &bind_group,
            groups,
            "hephaestus-scalar",
        );
    })
}

/// Run `out[i] = op(a[i], scalar)` on the device, allocating the output buffer.
pub fn scalar_elementwise<Op, T>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    scalar: T,
) -> Result<WgpuBuffer<T>>
where
    Op: BinaryExpr<Wgsl>,
    T: DialectScalar<Wgsl> + Pod,
{
    let out = device.alloc_uninitialized::<T>(a.len)?;
    scalar_elementwise_into::<Op, T>(device, a, scalar, &out, BlockWidth::DEFAULT)?;
    Ok(out)
}
