//! The [`ElementwiseOps`] implementation over the prepared forms.

use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, DialectScalar, ElementwiseOps, HephaestusError, Host, Result, StridedView,
    TypedBinaryExpr, UnaryExpr,
};
use leto::{ArrayView, ArrayViewMut};

use super::binary::{HostPreparedBinary, dispatch_binary, prepare_binary};
use super::dispatch::ElementwiseDispatch;
use super::scalar::{HostPreparedScalar, dispatch_scalar, prepare_scalar};
use super::unary::{HostPreparedUnary, dispatch_unary, prepare_unary};
use super::view::{broadcast_operand, map_layout_err, validate_elementwise_output};
use crate::combine::unsupported_operator;
use crate::{HostBuffer, HostDevice};

/// Unary and binary elementwise operations for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostElementwiseOps;

impl<T> ElementwiseOps<HostDevice, T> for HostElementwiseOps
where
    T: Pod + ElementwiseDispatch,
{
    type Dialect = Host;
    type PreparedUnary<'op, const N: usize>
        = HostPreparedUnary<'op, T, N>
    where
        T: 'op;
    type PreparedBinary<'op, const N: usize>
        = HostPreparedBinary<'op, T, N>
    where
        T: 'op;
    type PreparedScalar<'op, const N: usize>
        = HostPreparedScalar<'op, T, N>
    where
        T: 'op;
    type PreparedTypedBinary<'op, const N: usize>
        = HostPreparedBinary<'op, T, N>
    where
        T: 'op;

    fn prepare_unary_into<'op, Op, const N: usize>(
        &self,
        _device: &HostDevice,
        input: StridedView<'op, HostBuffer<T>, N>,
        output: StridedView<'op, HostBuffer<T>, N>,
    ) -> Result<Self::PreparedUnary<'op, N>>
    where
        Op: UnaryExpr<Self::Dialect>,
    {
        prepare_unary::<Op, T, N>(input, output)
    }

    fn dispatch_unary<const N: usize>(
        &self,
        _device: &HostDevice,
        prepared: &Self::PreparedUnary<'_, N>,
    ) -> Result<()> {
        dispatch_unary::<T, N>(prepared)
    }

    fn prepare_binary_into<'op, Op, const N: usize>(
        &self,
        _device: &HostDevice,
        lhs: StridedView<'op, HostBuffer<T>, N>,
        rhs: StridedView<'op, HostBuffer<T>, N>,
        output: StridedView<'op, HostBuffer<T>, N>,
    ) -> Result<Self::PreparedBinary<'op, N>>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        prepare_binary(
            lhs,
            rhs,
            output,
            T::binary_fn::<Op>(),
            core::any::type_name::<Op>(),
        )
    }

    fn dispatch_binary<const N: usize>(
        &self,
        _device: &HostDevice,
        prepared: &Self::PreparedBinary<'_, N>,
    ) -> Result<()> {
        dispatch_binary::<T, N>(prepared)
    }

    fn prepare_scalar_into<'op, Op, const N: usize>(
        &self,
        _device: &HostDevice,
        input: StridedView<'op, HostBuffer<T>, N>,
        scalar: T,
        output: StridedView<'op, HostBuffer<T>, N>,
    ) -> Result<Self::PreparedScalar<'op, N>>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        prepare_scalar(
            input,
            scalar,
            output,
            T::binary_fn::<Op>(),
            core::any::type_name::<Op>(),
        )
    }

    fn dispatch_scalar<const N: usize>(
        &self,
        _device: &HostDevice,
        prepared: &Self::PreparedScalar<'_, N>,
    ) -> Result<()> {
        dispatch_scalar::<T, N>(prepared)
    }

    fn prepare_typed_binary_into<'op, Op, const N: usize>(
        &self,
        _device: &HostDevice,
        lhs: StridedView<'op, HostBuffer<T>, N>,
        rhs: StridedView<'op, HostBuffer<T>, N>,
        output: StridedView<'op, HostBuffer<T>, N>,
    ) -> Result<Self::PreparedTypedBinary<'op, N>>
    where
        Op: TypedBinaryExpr<Self::Dialect, T>,
        T: DialectScalar<Self::Dialect>,
    {
        prepare_binary(
            lhs,
            rhs,
            output,
            T::typed_binary_fn::<Op>(),
            core::any::type_name::<Op>(),
        )
    }

    fn dispatch_typed_binary<const N: usize>(
        &self,
        _device: &HostDevice,
        prepared: &Self::PreparedTypedBinary<'_, N>,
    ) -> Result<()> {
        dispatch_binary::<T, N>(prepared)
    }

    fn copy_strided_into<const N: usize>(
        &self,
        _device: &HostDevice,
        src: StridedView<'_, HostBuffer<T>, N>,
        dst: StridedView<'_, HostBuffer<T>, N>,
    ) -> Result<()> {
        if dst.buffer.aliases(src.buffer) {
            return Err(HephaestusError::DispatchFailed {
                message: "output buffer must not alias input buffer".to_string(),
            });
        }
        let src_layout =
            broadcast_operand(src.layout, dst.layout.shape(), src.buffer.read().len())?;
        validate_elementwise_output(dst.buffer, dst.layout)?;

        let src_cells = src.buffer.read();
        let src_view = ArrayView::try_new(src_layout, &src_cells).map_err(map_layout_err)?;
        let mut dst_cells = dst.buffer.write();
        let dst_view =
            ArrayViewMut::try_new(*dst.layout, &mut dst_cells).map_err(map_layout_err)?;
        let mut dst_iter = dst_view.try_iter_mut().map_err(map_layout_err)?;
        for &x in &src_view {
            let slot = dst_iter
                .next()
                .expect("invariant: broadcast operands and output share element count");
            *slot = x;
        }
        Ok(())
    }

    fn binary_update_inplace_into<Op, const N: usize>(
        &self,
        _device: &HostDevice,
        dst: StridedView<'_, HostBuffer<T>, N>,
        rhs: StridedView<'_, HostBuffer<T>, N>,
    ) -> Result<()>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        if dst.buffer.aliases(rhs.buffer) {
            return Err(HephaestusError::DispatchFailed {
                message: "destination buffer must not alias rhs buffer".to_string(),
            });
        }
        let rhs_layout =
            broadcast_operand(rhs.layout, dst.layout.shape(), rhs.buffer.read().len())?;
        validate_elementwise_output(dst.buffer, dst.layout)?;

        let rhs_cells = rhs.buffer.read();
        let rhs_view = ArrayView::try_new(rhs_layout, &rhs_cells).map_err(map_layout_err)?;
        let mut dst_cells = dst.buffer.write();
        let dst_view =
            ArrayViewMut::try_new(*dst.layout, &mut dst_cells).map_err(map_layout_err)?;
        let mut dst_iter = dst_view.try_iter_mut().map_err(map_layout_err)?;
        let apply = T::binary_fn::<Op>();
        let op_name = core::any::type_name::<Op>();
        for &r in &rhs_view {
            let slot = dst_iter
                .next()
                .expect("invariant: broadcast operands and output share element count");
            *slot = apply(*slot, r).ok_or_else(|| unsupported_operator(op_name))?;
        }
        Ok(())
    }
}
