//! Reusable rank-2 axis reduction plans for CUDA.

use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, CombineExpr, CudaC, DialectScalar, IdentityToken, MaxOp, MinOp, OpIdentity, Result,
    SumOp,
};

use crate::CudaDevice;
use crate::application::reduction::{
    AxisProgram, axis_len, prepare_axis_program, reject_empty_axis,
};
use crate::application::strided::StridedOperand;

/// A reusable CUDA rank-2 axis reduction over fixed input and output views.
pub struct PreparedAxisReduction<'a, T> {
    input: StridedOperand<'a, T, 2>,
    output: StridedOperand<'a, T, 2>,
    program: Option<AxisProgram<T>>,
}

impl<T> PreparedAxisReduction<'_, T> {
    /// Dispatch the prepared axis reduction once.
    ///
    /// # Errors
    ///
    /// Returns a typed dispatch error when the native CUDA launch fails.
    pub fn dispatch(&self, device: &CudaDevice) -> Result<()> {
        if let Some(program) = &self.program {
            program.dispatch(device, self.input.buffer, self.output.buffer)?;
        }
        Ok(())
    }
}

/// Submit several prepared CUDA axis reductions in order.
///
/// # Errors
///
/// Returns the first native launch error encountered.
pub fn submit_prepared_axis_reduction_batch<T>(
    device: &CudaDevice,
    reductions: &[&PreparedAxisReduction<'_, T>],
) -> Result<()> {
    for reduction in reductions {
        reduction.dispatch(device)?;
    }
    Ok(())
}

/// Prepare a generic CUDA rank-2 axis reduction into fixed output storage.
///
/// # Errors
///
/// Returns a typed error when the shared axis planner rejects the axis, shape,
/// layout, width, aliasing, or buffer-size contract, or when kernel
/// compilation fails.
pub fn prepare_reduce_axis_into<'a, Op, T>(
    device: &CudaDevice,
    input: StridedOperand<'a, T, 2>,
    axis: usize,
    output: StridedOperand<'a, T, 2>,
    width: BlockWidth,
) -> Result<PreparedAxisReduction<'a, T>>
where
    Op: CombineExpr<CudaC>,
    T: DialectScalar<CudaC> + Pod + OpIdentity<Op> + IdentityToken<Op, CudaC>,
{
    let program = prepare_axis_program::<Op, T>(device, input, axis, output, width, false)?;
    Ok(PreparedAxisReduction {
        input,
        output,
        program,
    })
}

/// Prepare a CUDA rank-2 sum reduction along `axis` into fixed output storage.
///
/// # Errors
///
/// Returns a typed preparation or validation error.
pub fn prepare_sum_axis_into<'a, T>(
    device: &CudaDevice,
    input: StridedOperand<'a, T, 2>,
    axis: usize,
    output: StridedOperand<'a, T, 2>,
    width: BlockWidth,
) -> Result<PreparedAxisReduction<'a, T>>
where
    T: DialectScalar<CudaC> + Pod + OpIdentity<SumOp> + IdentityToken<SumOp, CudaC>,
{
    prepare_reduce_axis_into::<SumOp, T>(device, input, axis, output, width)
}

/// Prepare a CUDA rank-2 min reduction along `axis` into fixed output storage.
///
/// # Errors
///
/// Returns a typed preparation or validation error, including rejection of an
/// empty reduced axis.
pub fn prepare_min_axis_into<'a, T>(
    device: &CudaDevice,
    input: StridedOperand<'a, T, 2>,
    axis: usize,
    output: StridedOperand<'a, T, 2>,
    width: BlockWidth,
) -> Result<PreparedAxisReduction<'a, T>>
where
    T: DialectScalar<CudaC> + Pod + OpIdentity<MinOp> + IdentityToken<MinOp, CudaC>,
{
    reject_empty_axis(axis_len(input, axis)?, "min_axis", axis)?;
    prepare_reduce_axis_into::<MinOp, T>(device, input, axis, output, width)
}

/// Prepare a CUDA rank-2 max reduction along `axis` into fixed output storage.
///
/// # Errors
///
/// Returns a typed preparation or validation error, including rejection of an
/// empty reduced axis.
pub fn prepare_max_axis_into<'a, T>(
    device: &CudaDevice,
    input: StridedOperand<'a, T, 2>,
    axis: usize,
    output: StridedOperand<'a, T, 2>,
    width: BlockWidth,
) -> Result<PreparedAxisReduction<'a, T>>
where
    T: DialectScalar<CudaC> + Pod + OpIdentity<MaxOp> + IdentityToken<MaxOp, CudaC>,
{
    reject_empty_axis(axis_len(input, axis)?, "max_axis", axis)?;
    prepare_reduce_axis_into::<MaxOp, T>(device, input, axis, output, width)
}

/// Prepare a CUDA rank-2 mean reduction along `axis` into fixed output storage.
///
/// # Errors
///
/// Returns a typed preparation or validation error, including rejection of an
/// empty reduced axis.
pub fn prepare_mean_axis_into<'a, T>(
    device: &CudaDevice,
    input: StridedOperand<'a, T, 2>,
    axis: usize,
    output: StridedOperand<'a, T, 2>,
    width: BlockWidth,
) -> Result<PreparedAxisReduction<'a, T>>
where
    T: DialectScalar<CudaC> + Pod + OpIdentity<SumOp> + IdentityToken<SumOp, CudaC>,
{
    let program = prepare_axis_program::<SumOp, T>(device, input, axis, output, width, true)?;
    Ok(PreparedAxisReduction {
        input,
        output,
        program,
    })
}
