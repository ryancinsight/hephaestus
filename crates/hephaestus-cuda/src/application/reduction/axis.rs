use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, CombineExpr, ComputeDevice, CudaC, DeviceBuffer, DialectScalar, HephaestusError,
    IdentityToken, OpIdentity, Result,
};
use leto::Layout;

use crate::CudaDevice;
use crate::application::prepared_axis_reduction::prepare_reduce_axis_into;
use crate::application::strided::{StridedOperand, map_layout_err};
use crate::infrastructure::buffer::CudaBuffer;

use super::full::reduction;
use super::plan::validate_axis;

/// Whether a rank-2 layout is a dense scalar collapse along `axis` —
/// one output over a C-contiguous full-extent input.
///
/// Strides on unit extents are don't-care: a left-padded `[1, n]` spelling
/// with strides `[0, 1]` addresses the same dense block as canonical `[n, 1]`.
pub(crate) fn is_dense_scalar_layout(layout: &Layout<2>, axis: usize) -> bool {
    let shape = layout.shape();
    let scalar_output = (axis == 0 && shape[1] == 1) || (axis == 1 && shape[0] == 1);
    // Dense stride/offset judgment belongs to leto: `is_c_contiguous`
    // already ignores strides on unit extents, so consumer spellings such
    // as left-padded `[1, n]` with strides `[0, 1]` qualify.
    scalar_output && layout.is_c_contiguous()
}

/// Whether a rank-2 axis reduction collapses to a scalar over a dense
/// full-buffer input — exactly a full reduction.
///
/// This layout can use the dedicated full-reduction kernel.
fn is_dense_scalar_reduction<T>(input: &StridedOperand<'_, T, 2>, axis: usize) -> bool {
    let shape = input.layout.shape();
    // Keep empty-axis handling in the shared strided planner.
    is_dense_scalar_layout(input.layout, axis)
        && !input.buffer.is_empty()
        && shape[0].checked_mul(shape[1]) == Some(input.buffer.len())
}

/// Reduce a rank-2 strided matrix along `axis`, preserving the reduced axis as length one.
///
/// Long f32 and f64 sums use a parallel tree. Floating-point rounding can
/// differ from a left-to-right sum.
pub fn reduce_axis_into<Op, T>(
    device: &CudaDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<()>
where
    Op: CombineExpr<CudaC>,
    T: DialectScalar<CudaC> + Pod + OpIdentity<Op> + IdentityToken<Op, CudaC>,
{
    if is_dense_scalar_reduction(&input, axis) && output.buffer.len() == 1 {
        validate_axis(input, axis, output, width)?;
        return device.copy_buffer(&reduction::<Op, T>(device, input.buffer)?, output.buffer);
    }
    prepare_reduce_axis_into::<Op, T>(device, input, axis, output, width)?.dispatch(device)
}

/// Reduce a rank-2 strided matrix along `axis`, allocating a C-contiguous output buffer.
pub fn reduce_axis<Op, T>(
    device: &CudaDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    width: BlockWidth,
) -> Result<CudaBuffer<T>>
where
    Op: CombineExpr<CudaC>,
    T: DialectScalar<CudaC> + Pod + OpIdentity<Op> + IdentityToken<Op, CudaC>,
{
    if axis >= 2 {
        return Err(HephaestusError::DispatchFailed {
            message: format!("axis {axis} is out of bounds for rank-2 reduction"),
        });
    }
    if is_dense_scalar_reduction(&input, axis) {
        return reduction::<Op, T>(device, input.buffer);
    }
    let mut output_shape = input.layout.shape();
    output_shape[axis] = 1;
    let output_layout = Layout::c_contiguous(output_shape).map_err(map_layout_err)?;
    let output_len = output_layout.checked_size().map_err(map_layout_err)?;
    let output = device.alloc_uninitialized::<T>(output_len)?;
    reduce_axis_into::<Op, T>(
        device,
        input,
        axis,
        StridedOperand {
            buffer: &output,
            layout: &output_layout,
        },
        width,
    )?;
    Ok(output)
}
