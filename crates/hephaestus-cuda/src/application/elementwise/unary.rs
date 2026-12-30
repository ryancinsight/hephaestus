use super::reject_output_alias;
use crate::CudaDevice;
use crate::application::pipeline::{
    LaunchConfig, PipelineKey, cached_kernel, grid_size, launch_kernel,
};
use crate::infrastructure::buffer::CudaBuffer;
use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, ComputeDevice, CudaC, DeviceBuffer, DialectScalar, HephaestusError, Result,
    UnaryExpr,
};

pub use hephaestus_core::{
    AbsOp, AcosOp, AcoshOp, AsinOp, AsinhOp, AtanOp, AtanhOp, CeilOp, CosOp, CoshOp, EluGradOp,
    EluOp, ErfOp, ErfcOp, Exp2Op, ExpNegOp, ExpOp, Expm1Op, FloorOp, GeluGradOp, GeluOp,
    GeluTanhGradOp, GeluTanhOp, HardsigmoidGradOp, HardsigmoidOp, HardswishGradOp, HardswishOp,
    IdentityOp, J0Op, J1Op, K0Op, LgammaOp, LnOp, Log1pOp, Log2Op, Log10Op, MishGradOp, MishOp,
    NegOp, RecipOp, ReluGradOp, ReluOp, RoundOp, SigmoidGradOp, SigmoidOp, SignOp, SiluGradOp,
    SiluOp, SinOp, SincOp, SinhOp, SoftplusGradOp, SoftplusOp, SoftsignGradOp, SoftsignOp, SqrtOp,
    TanOp, TanhGradOp, TanhOp, TruncOp,
};

pub(crate) fn shader_source<Op: UnaryExpr<CudaC>, T: DialectScalar<CudaC>>() -> String {
    format!(
        r#"{prelude}
extern "C" __global__ void unary_kernel(
    const {ty}* a,
    {ty}* out,
    unsigned int n
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        {ty} x = a[i];
        out[i] = {expr};
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        expr = Op::EXPR,
    )
}

/// Run `out[i] = op(a[i])` on the CUDA device into distinct caller-owned storage.
pub fn unary_elementwise_into<Op, T>(
    device: &CudaDevice,
    a: &CudaBuffer<T>,
    out: &CudaBuffer<T>,
    width: BlockWidth,
) -> Result<()>
where
    Op: UnaryExpr<CudaC>,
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
                "unary elementwise operand or output buffer belongs to a different CUDA device"
                    .to_string(),
        });
    }
    reject_output_alias("unary", a, out)?;
    if out.is_empty() {
        return Ok(());
    }

    let grid_size_val = grid_size(out.len(), width)?;

    let key = PipelineKey::Unary {
        op: std::any::TypeId::of::<Op>(),
        scalar: std::any::TypeId::of::<T>(),
        width: width.get(),
    };

    let kernel = cached_kernel(device, key, "unary_kernel", || shader_source::<Op, T>())?;

    let mut a_ptr = a.raw();
    let mut out_ptr = out.raw();
    let mut n_val = u32::try_from(out.len()).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("unary elementwise length {} exceeds u32::MAX", out.len()),
    })?;

    // Argument list mirrors `unary_kernel(const T*, T*, unsigned int)`.
    let mut args: [*mut std::ffi::c_void; 3] = [
        &mut a_ptr as *mut u64 as *mut std::ffi::c_void,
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

/// Run `out[i] = op(a[i])` on the CUDA device, allocating the output buffer.
pub fn unary_elementwise<Op, T>(device: &CudaDevice, a: &CudaBuffer<T>) -> Result<CudaBuffer<T>>
where
    Op: UnaryExpr<CudaC>,
    T: DialectScalar<CudaC> + Pod,
{
    let out = device.alloc_uninitialized::<T>(a.len())?;
    unary_elementwise_into::<Op, T>(device, a, &out, BlockWidth::DEFAULT)?;
    Ok(out)
}
