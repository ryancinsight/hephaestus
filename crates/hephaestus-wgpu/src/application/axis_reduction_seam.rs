//! WGPU implementation of the device-neutral axis-reduction seam.
//!
//! The kernels themselves live in [`crate::application::reduction`]; this module
//! only adapts them to [`hephaestus_core::AxisReductionOps`] so a consumer — or a conformance
//! suite — can reduce along an axis without naming `WgpuDevice`. It is the
//! reduction counterpart of [`crate::WgpuSparseOps`] and [`crate::WgpuVectorOps`].

use hephaestus_core::{
    AxisReductionOps, BlockWidth, CombineExpr, DialectScalar, IdentityToken, MaxOp, MinOp,
    OpIdentity, ProdOp, Result, StridedView, SumOp, Wgsl,
};

use crate::application::reduction::{
    PreparedAxisReduction, max_axis3_into, mean_axis_into, mean_axis3_into, min_axis3_into,
    prepare_reduce_axis_into, prod_axis_into, prod_axis3_into, reduce_axis_into, reduce_axis3_into,
};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// Axis reductions for one WGPU device.
///
/// Zero-sized: reduction pipelines are cached on the device, so the seam holds
/// no prepared resources of its own. It exists as a value rather than a set of
/// free functions so consumers hold one object per concern, matching
/// [`crate::WgpuSparseOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuAxisReductionOps;

// The device-neutral `StridedView` *is* this backend's `StridedOperand` (a
// `hephaestus_core::StridedOperand` aliased over `WgpuBuffer<T>`), so the seam's
// operands pass to the kernel entry points without a per-seam conversion.

impl<T> AxisReductionOps<WgpuDevice, T> for WgpuAxisReductionOps
where
    T: DialectScalar<Wgsl> + eunomia::Pod,
{
    type Dialect = Wgsl;
    type Prepared<'op>
        = PreparedAxisReduction<T>
    where
        T: 'op;

    #[inline]
    fn reduce_axis_into<Op>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 2>,
    ) -> Result<()>
    where
        Op: CombineExpr<Wgsl>,
        T: OpIdentity<Op> + IdentityToken<Op, Wgsl>,
    {
        reduce_axis_into::<Op, T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn prod_axis_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 2>,
    ) -> Result<()>
    where
        T: OpIdentity<ProdOp> + IdentityToken<ProdOp, Wgsl>,
    {
        prod_axis_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn mean_axis_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 2>,
    ) -> Result<()>
    where
        T: OpIdentity<SumOp> + IdentityToken<SumOp, Wgsl>,
    {
        mean_axis_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    fn prepare_reduce_axis_into<'op, Op>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'op, WgpuBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'op, WgpuBuffer<T>, 2>,
    ) -> Result<Self::Prepared<'op>>
    where
        Op: CombineExpr<Wgsl>,
        T: OpIdentity<Op> + IdentityToken<Op, Wgsl>,
    {
        prepare_reduce_axis_into::<Op, T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn dispatch_prepared(&self, device: &WgpuDevice, prepared: &Self::Prepared<'_>) -> Result<()> {
        prepared.dispatch(device)
    }

    #[inline]
    fn reduce_axis3_into<Op>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 3>,
    ) -> Result<()>
    where
        Op: CombineExpr<Wgsl>,
        T: OpIdentity<Op> + IdentityToken<Op, Wgsl>,
    {
        reduce_axis3_into::<Op, T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn prod_axis3_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<ProdOp> + IdentityToken<ProdOp, Wgsl>,
    {
        prod_axis3_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn mean_axis3_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<SumOp> + IdentityToken<SumOp, Wgsl>,
    {
        mean_axis3_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn min_axis3_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<MinOp> + IdentityToken<MinOp, Wgsl>,
    {
        min_axis3_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn max_axis3_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<MaxOp> + IdentityToken<MaxOp, Wgsl>,
    {
        max_axis3_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }
}
