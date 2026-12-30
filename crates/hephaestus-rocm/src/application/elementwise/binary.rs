use super::{checked_work_items, reject_output_alias};
use crate::application::pipeline::{
    LaunchConfig, PipelineKey, cached_kernel, grid_size, launch_kernel,
};
use crate::infrastructure::DevicePtr;
use crate::{RocmBuffer, RocmDevice};
use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, BlockWidth, ComputeDevice, DeviceBuffer, DialectScalar, HephaestusError, HipC,
    Result, TypedBinaryExpr,
};

pub use hephaestus_core::{AddOp, DivOp, EqOp, GeOp, GtOp, LeOp, LtOp, MulOp, NeOp, PowOp, SubOp};

fn shader_source<T: DialectScalar<HipC>>(expr: &'static str) -> String {
    format!(
        r#"
extern "C" __global__ void binary_kernel(
    const {ty}* lhs_in,
    const {ty}* rhs_in,
    {ty}* out,
    unsigned int n
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        {ty} lhs = lhs_in[i];
        {ty} rhs = rhs_in[i];
        out[i] = {expr};
    }}
}}
"#,
        ty = T::TYPE_TOKEN,
        expr = expr,
    )
}

/// Run `out[i] = op(lhs[i], rhs[i])` into distinct caller-owned storage.
fn binary_elementwise_into_expression<T>(
    device: &RocmDevice,
    lhs: &RocmBuffer<T>,
    rhs: &RocmBuffer<T>,
    out: &RocmBuffer<T>,
    width: BlockWidth,
    operation: std::any::TypeId,
    expr: &'static str,
) -> Result<()>
where
    T: DialectScalar<HipC> + Pod,
{
    if lhs.len() != rhs.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: lhs.len(),
            device_len: rhs.len(),
        });
    }
    if out.len() != lhs.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: out.len(),
            device_len: lhs.len(),
        });
    }
    if !lhs.belongs_to(device) || !rhs.belongs_to(device) || !out.belongs_to(device) {
        return Err(HephaestusError::DispatchFailed {
            message:
                "binary elementwise operand or output buffer belongs to a different ROCm device"
                    .to_string(),
        });
    }
    reject_output_alias("binary left", lhs, out)?;
    reject_output_alias("binary right", rhs, out)?;
    if out.is_empty() {
        return Ok(());
    }

    let grid_size_val = grid_size(out.len(), width)?;
    let mut n_val = checked_work_items(out.len())?;
    let key = PipelineKey::Binary {
        op: operation,
        scalar: std::any::TypeId::of::<T>(),
        width: width.get(),
    };
    let kernel = cached_kernel(device, key, "binary_kernel", || shader_source::<T>(expr))?;

    let mut lhs_ptr: DevicePtr = lhs.raw();
    let mut rhs_ptr: DevicePtr = rhs.raw();
    let mut out_ptr: DevicePtr = out.raw();
    let mut args: [*mut core::ffi::c_void; 4] = [
        core::ptr::addr_of_mut!(lhs_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(rhs_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(out_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(n_val).cast::<u32>().cast(),
    ];
    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid_size_val, width),
        &mut args,
    )
}

/// Run a scalar-aware binary operation into caller-owned storage.
pub fn binary_elementwise_typed_into<Op, T>(
    device: &RocmDevice,
    lhs: &RocmBuffer<T>,
    rhs: &RocmBuffer<T>,
    out: &RocmBuffer<T>,
    width: BlockWidth,
) -> Result<()>
where
    Op: TypedBinaryExpr<HipC, T>,
    T: DialectScalar<HipC> + Pod,
{
    binary_elementwise_into_expression::<T>(
        device,
        lhs,
        rhs,
        out,
        width,
        std::any::TypeId::of::<Op>(),
        <Op as TypedBinaryExpr<HipC, T>>::EXPR,
    )
}

/// Run a scalar-aware binary operation, allocating the output buffer.
pub fn binary_elementwise_typed<Op, T>(
    device: &RocmDevice,
    lhs: &RocmBuffer<T>,
    rhs: &RocmBuffer<T>,
) -> Result<RocmBuffer<T>>
where
    Op: TypedBinaryExpr<HipC, T>,
    T: DialectScalar<HipC> + Pod,
{
    let out = device.alloc_uninitialized::<T>(lhs.len())?;
    binary_elementwise_typed_into::<Op, T>(device, lhs, rhs, &out, BlockWidth::DEFAULT)?;
    Ok(out)
}

/// Run `out[i] = op(lhs[i], rhs[i])` into caller-owned storage.
pub fn binary_elementwise_into<Op, T>(
    device: &RocmDevice,
    lhs: &RocmBuffer<T>,
    rhs: &RocmBuffer<T>,
    out: &RocmBuffer<T>,
    width: BlockWidth,
) -> Result<()>
where
    Op: BinaryExpr<HipC>,
    T: DialectScalar<HipC> + Pod,
{
    binary_elementwise_into_expression::<T>(
        device,
        lhs,
        rhs,
        out,
        width,
        std::any::TypeId::of::<Op>(),
        <Op as BinaryExpr<HipC>>::EXPR,
    )
}

/// Run `out[i] = op(lhs[i], rhs[i])`, allocating the output buffer.
pub fn binary_elementwise<Op, T>(
    device: &RocmDevice,
    lhs: &RocmBuffer<T>,
    rhs: &RocmBuffer<T>,
) -> Result<RocmBuffer<T>>
where
    Op: BinaryExpr<HipC>,
    T: DialectScalar<HipC> + Pod,
{
    if lhs.len() != rhs.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: lhs.len(),
            device_len: rhs.len(),
        });
    }
    let out = device.alloc_uninitialized::<T>(lhs.len())?;
    binary_elementwise_into::<Op, T>(device, lhs, rhs, &out, BlockWidth::DEFAULT)?;
    Ok(out)
}
