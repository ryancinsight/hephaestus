use super::reject_output_alias;
use crate::CudaDevice;
use crate::application::pipeline::{
    LaunchConfig, PipelineKey, cached_kernel, grid_size, launch_kernel,
};
use crate::infrastructure::buffer::CudaBuffer;
use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, BlockWidth, ComputeDevice, CudaC, DeviceBuffer, DialectScalar, HephaestusError,
    Result,
};

pub(crate) fn shader_source<Op: BinaryExpr<CudaC>, T: DialectScalar<CudaC>>() -> String {
    format!(
        r#"{prelude}
extern "C" __global__ void scalar_kernel(
    const {ty}* input_ptr,
    {ty} scalar,
    {ty}* out,
    unsigned int n
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        {ty} lhs = input_ptr[i];
        {ty} rhs = scalar;
        out[i] = {expr};
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        expr = Op::EXPR,
    )
}

/// Run `out[i] = op(a[i], scalar)` on the CUDA device into distinct caller-owned storage.
pub fn scalar_elementwise_into<Op, T>(
    device: &CudaDevice,
    a: &CudaBuffer<T>,
    scalar: T,
    out: &CudaBuffer<T>,
    width: BlockWidth,
) -> Result<()>
where
    Op: BinaryExpr<CudaC>,
    T: DialectScalar<CudaC> + Pod,
{
    if out.len() != a.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: out.len(),
            device_len: a.len(),
        });
    }
    if !a.belongs_to(device) || !out.belongs_to(device) {
        return Err(HephaestusError::DispatchFailed {
            message:
                "scalar elementwise operand or output buffer belongs to a different CUDA device"
                    .to_string(),
        });
    }
    reject_output_alias("scalar", a, out)?;
    if out.is_empty() {
        return Ok(());
    }

    let grid_size_val = grid_size(out.len(), width)?;

    let key = PipelineKey::Scalar {
        op: std::any::TypeId::of::<Op>(),
        scalar: std::any::TypeId::of::<T>(),
        width: width.get(),
    };

    let kernel = cached_kernel(device, key, "scalar_kernel", || shader_source::<Op, T>())?;

    let mut a_ptr = a.raw();
    let mut val = scalar;
    let mut out_ptr = out.raw();
    let mut n_val = u32::try_from(out.len()).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("scalar elementwise length {} exceeds u32::MAX", out.len()),
    })?;

    // Argument list mirrors `scalar_kernel(const T*, T, T*, unsigned int)`.
    let mut args: [*mut std::ffi::c_void; 4] = [
        &mut a_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut val as *mut T as *mut std::ffi::c_void,
        &mut out_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut n_val as *mut u32 as *mut std::ffi::c_void,
    ];

    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid_size_val, width),
        &mut args,
    )
}

/// Run `out[i] = op(a[i], scalar)` on the CUDA device, allocating the output buffer.
pub fn scalar_elementwise<Op, T>(
    device: &CudaDevice,
    a: &CudaBuffer<T>,
    scalar: T,
) -> Result<CudaBuffer<T>>
where
    Op: BinaryExpr<CudaC>,
    T: DialectScalar<CudaC> + Pod,
{
    let out = device.alloc_uninitialized::<T>(a.len())?;
    scalar_elementwise_into::<Op, T>(device, a, scalar, &out, BlockWidth::DEFAULT)?;
    Ok(out)
}
