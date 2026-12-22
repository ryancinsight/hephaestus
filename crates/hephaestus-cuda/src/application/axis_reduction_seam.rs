//! CUDA implementation of the device-neutral axis-reduction seam.
//!
//! The kernels live in [`crate::application::reduction`] and the reusable
//! plans in [`crate::application::prepared_axis_reduction`]; this module only
//! adapts them to [`hephaestus_core::AxisReductionOps`] so a consumer — or the
//! conformance suite — can reduce along an axis without naming `CudaDevice`.
//! The prepared form borrows its operand pair, so re-dispatch observes writes
//! made to the bound input between dispatches (the seam's rebind contract).

use eunomia::Pod;
use hephaestus_core::{
    AxisReductionOps, BlockWidth, CombineExpr, CudaC, DialectScalar, IdentityToken, MaxOp, MinOp,
    OpIdentity, ProdOp, Result, StridedView, SumOp,
};

use crate::application::pipeline::{PipelineKey, cached_kernel};
use crate::application::prepared_axis_reduction::{
    PreparedAxisReduction, prepare_reduce_axis_into,
};
use crate::application::reduction::{mean_axis_into, prod_axis_into, reduce_axis_into};
use crate::infrastructure::buffer::CudaBuffer;
use crate::infrastructure::device::CudaDevice;

/// Axis reductions for one CUDA device.
///
/// Zero-sized: kernels are cached on the device, so the seam holds no
/// prepared resources of its own.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaAxisReductionOps;

impl<T> AxisReductionOps<CudaDevice, T> for CudaAxisReductionOps
where
    T: DialectScalar<CudaC> + Pod,
{
    type Dialect = CudaC;
    type Prepared<'op>
        = PreparedAxisReduction<'op, T>
    where
        T: 'op;

    #[inline]
    fn reduce_axis_into<Op>(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 2>,
    ) -> Result<()>
    where
        Op: CombineExpr<CudaC>,
        T: OpIdentity<Op> + IdentityToken<Op, CudaC>,
    {
        reduce_axis_into::<Op, T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn prod_axis_into(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 2>,
    ) -> Result<()>
    where
        T: OpIdentity<ProdOp> + IdentityToken<ProdOp, CudaC>,
    {
        prod_axis_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn mean_axis_into(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 2>,
    ) -> Result<()>
    where
        T: OpIdentity<SumOp> + IdentityToken<SumOp, CudaC>,
    {
        mean_axis_into::<T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    fn prepare_reduce_axis_into<'op, Op>(
        &self,
        device: &CudaDevice,
        input: StridedView<'op, CudaBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'op, CudaBuffer<T>, 2>,
    ) -> Result<Self::Prepared<'op>>
    where
        Op: CombineExpr<CudaC>,
        T: OpIdentity<Op> + IdentityToken<Op, CudaC>,
    {
        prepare_reduce_axis_into::<Op, T>(device, input, axis, output, BlockWidth::DEFAULT)
    }

    #[inline]
    fn dispatch_prepared(&self, device: &CudaDevice, prepared: &Self::Prepared<'_>) -> Result<()> {
        prepared.dispatch(device)
    }

    fn reduce_axis3_into<Op>(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 3>,
    ) -> Result<()>
    where
        Op: CombineExpr<CudaC>,
        T: OpIdentity<Op> + IdentityToken<Op, CudaC>,
    {
        let width = BlockWidth::DEFAULT;
        let Some(dispatch) = crate::application::reduction::plan_axis_reduction3_dispatch(
            input, axis, output, width,
        )?
        else {
            return Ok(());
        };
        let preserve_extremes = core::any::TypeId::of::<Op>() == core::any::TypeId::of::<MinOp>()
            || core::any::TypeId::of::<Op>() == core::any::TypeId::of::<MaxOp>();
        let key = PipelineKey::AxisReduction3 {
            op: core::any::TypeId::of::<Op>(),
            scalar: core::any::TypeId::of::<T>(),
            axis,
            width: width.get(),
        };
        let kernel = cached_kernel(device, key, "axis_reduction3_kernel", || {
            crate::application::reduction::axis_reduction3_shader_source::<Op, T>(preserve_extremes)
        })?;
        crate::application::reduction::launch_axis3_dispatch(
            device, &kernel, dispatch, &input, &output, width,
        )
    }

    fn mean_axis3_into(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<SumOp> + IdentityToken<SumOp, CudaC>,
    {
        let width = BlockWidth::DEFAULT;
        let reduced_len = crate::application::reduction::axis3_len(input, axis)?;
        crate::application::reduction::reject_empty_axis(reduced_len, "mean_axis3", axis)?;
        let Some(dispatch) = crate::application::reduction::plan_axis_reduction3_dispatch(
            input, axis, output, width,
        )?
        else {
            return Ok(());
        };
        let key = PipelineKey::MeanAxis3 {
            scalar: core::any::TypeId::of::<T>(),
            axis,
            width: width.get(),
        };
        let kernel = cached_kernel(device, key, "mean_axis3_kernel", || {
            crate::application::reduction::mean_axis3_shader_source::<T>()
        })?;
        crate::application::reduction::launch_axis3_dispatch(
            device, &kernel, dispatch, &input, &output, width,
        )
    }

    fn min_axis3_into(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<MinOp> + IdentityToken<MinOp, CudaC>,
    {
        let reduced_len = crate::application::reduction::axis3_len(input, axis)?;
        crate::application::reduction::reject_empty_axis(reduced_len, "min_axis3", axis)?;
        self.reduce_axis3_into::<MinOp>(device, input, axis, output)
    }

    fn max_axis3_into(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, CudaBuffer<T>, 3>,
    ) -> Result<()>
    where
        T: OpIdentity<MaxOp> + IdentityToken<MaxOp, CudaC>,
    {
        let reduced_len = crate::application::reduction::axis3_len(input, axis)?;
        crate::application::reduction::reject_empty_axis(reduced_len, "max_axis3", axis)?;
        self.reduce_axis3_into::<MaxOp>(device, input, axis, output)
    }
}
