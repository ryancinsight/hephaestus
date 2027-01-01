//! Whole-operand and rank-2 axis reductions for the host reference device
//! (ADR 0061).
//!
//! `Host` never renders a kernel: [`HostFullReductionOps`] and
//! [`HostAxisReductionOps`] resolve the combining operator through
//! `<Op as CombineExpr<Host>>::value`, captured as a plain function pointer
//! at prepare time (`crate::combine::combine_fn`) together with the
//! operator's host-side identity (`OpIdentity::IDENTITY`), so the erased
//! `Prepared` associated types never need to name `Op` again. An operator
//! with no host value function is the typed
//! [`hephaestus_core::HephaestusError::DispatchFailed`] from
//! `crate::combine::unsupported_operator`, never a silent identity or no-op.
//!
//! # Reduction order
//!
//! Every reduction folds its elements as a **sequential left fold**, in the
//! operand's logical row-major order: `elements.fold(identity, combine)`,
//! one element at a time, never a tree or a parallel partial-sum
//! regrouping. This is a deliberate choice, not an incidental
//! implementation detail — it is what makes the host the one backend whose
//! result follows directly from this specification rather than from
//! hardware scheduling, and therefore the deterministic reference every
//! other backend's differential test compares against. GPU backends
//! reassociate for parallelism; the host does not need to and therefore
//! never does.
//!
//! `mean_axis_into` divides the accumulated sum by the reduced axis length
//! as `T`, matching the WGSL kernels' `partials[0] / T(axis_len)`: for
//! an integer `T` this is truncating integer division, safe here because an
//! empty reduced axis is rejected before any division executes. A length an
//! integer `T` cannot represent is refused, never wrapped into a wrong divisor.

use std::any::TypeId;

use eunomia::{NumericElement, Pod};
use hephaestus_core::{
    AxisReduction3Meta, AxisReductionMeta, AxisReductionOps, BlockWidth, CombineExpr,
    DialectScalar, FullReductionOps, HephaestusError, Host, IdentityToken, MaxOp, MinOp,
    OpIdentity, Result, StridedView, SumOp, plan_axis_reduction, plan_axis_reduction_3d,
};
use leto::{ArrayView, Layout};

use crate::combine::{axis_len, axis3_len, combine_fn, unsupported_operator};
use crate::{HostBuffer, HostDevice, element_count, map_leto_error};

/// Whole-operand reductions for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostFullReductionOps;

/// A full reduction bound to its input view and one-element output.
///
/// Holds the resolved combine function and identity (ADR 0061) rather than
/// the erased `Op`; dispatch re-reads the input view fresh on every call, so
/// a write to the bound input made after preparation is observed.
pub struct HostPreparedFullReduction<'op, T, const N: usize> {
    input: StridedView<'op, HostBuffer<T>, N>,
    output: StridedView<'op, HostBuffer<T>, 1>,
    combine: fn(T, T) -> Option<T>,
    identity: T,
    op_name: &'static str,
}

/// Validate a full-reduction output: exactly one element, and not the same
/// allocation as `input`. Mirrors `hephaestus-wgpu`'s
/// `WgpuFullReductionOps::prepare_reduce_full`.
fn validate_full_reduction_output<T>(
    input: &HostBuffer<T>,
    output: &HostBuffer<T>,
    output_layout: &Layout<1>,
) -> Result<()> {
    output_layout
        .validate_storage_len(output.read().len())
        .map_err(map_leto_error)?;
    let output_len = output_layout.checked_size().map_err(map_leto_error)?;
    if output_len != 1 {
        return Err(HephaestusError::DispatchFailed {
            message: "full reduction output must have exactly 1 element".to_string(),
        });
    }
    if output.aliases(input) {
        return Err(HephaestusError::DispatchFailed {
            message: "full reduction output buffer must not alias input buffer".to_string(),
        });
    }
    Ok(())
}

impl<T> FullReductionOps<HostDevice, T> for HostFullReductionOps
where
    T: DialectScalar<Host> + Pod + NumericElement,
{
    type Dialect = Host;
    type Prepared<'op, const N: usize>
        = HostPreparedFullReduction<'op, T, N>
    where
        T: 'op;

    fn prepare_reduce_full<'op, Op, const N: usize>(
        &self,
        _device: &HostDevice,
        input: StridedView<'op, HostBuffer<T>, N>,
        output: StridedView<'op, HostBuffer<T>, 1>,
    ) -> Result<Self::Prepared<'op, N>>
    where
        Op: CombineExpr<Host>,
        T: OpIdentity<Op> + IdentityToken<Op, Host>,
    {
        validate_full_reduction_output(input.buffer, output.buffer, output.layout)?;
        Ok(HostPreparedFullReduction {
            input,
            output,
            combine: combine_fn::<Op, T>(),
            identity: <T as OpIdentity<Op>>::IDENTITY,
            op_name: core::any::type_name::<Op>(),
        })
    }

    fn dispatch_full<const N: usize>(
        &self,
        _device: &HostDevice,
        prepared: &Self::Prepared<'_, N>,
    ) -> Result<()> {
        let input_cells = prepared.input.buffer.read();
        let view =
            ArrayView::try_new(*prepared.input.layout, &input_cells).map_err(map_leto_error)?;
        let mut acc = prepared.identity;
        for &value in &view {
            acc = (prepared.combine)(acc, value)
                .ok_or_else(|| unsupported_operator(prepared.op_name))?;
        }
        let output_index = prepared.output.layout.offset();
        let mut output_cells = prepared.output.buffer.write();
        output_cells[output_index] = acc;
        Ok(())
    }
}

/// Rank-2 axis reductions for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostAxisReductionOps;

/// An axis reduction bound to its input/output views and a validated
/// dispatch plan; `meta` is `None` for an empty output (a no-op dispatch,
/// matching [`hephaestus_core::plan_axis_reduction`]'s contract).
pub struct HostPreparedAxisReduction<'op, T> {
    input: StridedView<'op, HostBuffer<T>, 2>,
    output: StridedView<'op, HostBuffer<T>, 2>,
    meta: Option<AxisReductionMeta>,
    combine: fn(T, T) -> Option<T>,
    identity: T,
    op_name: &'static str,
    preserve_extremes: bool,
}

#[inline]
fn is_extremum_op<Op: 'static>() -> bool {
    TypeId::of::<Op>() == TypeId::of::<MinOp>() || TypeId::of::<Op>() == TypeId::of::<MaxOp>()
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fold_lane<T: Copy>(
    input: &[T],
    lane_base: i64,
    axis_stride: i64,
    axis_len: usize,
    combine: fn(T, T) -> Option<T>,
    identity: T,
    op_name: &str,
    preserve_extremes: bool,
) -> Result<T> {
    if axis_len == 0 {
        return Ok(identity);
    }
    let mut off = lane_base;
    let (mut acc, start_idx) = if preserve_extremes {
        let first_idx =
            usize::try_from(off).expect("invariant: validated layout offset stays in-bounds");
        off += axis_stride;
        (input[first_idx], 1)
    } else {
        (identity, 0)
    };
    for _ in start_idx..axis_len {
        let idx = usize::try_from(off).expect("invariant: validated layout offset stays in-bounds");
        acc = combine(acc, input[idx]).ok_or_else(|| unsupported_operator(op_name))?;
        off += axis_stride;
    }
    Ok(acc)
}

/// Fold each output position's lane under `combine`, in the sequential
/// left-fold order this module documents, applying `finalize` to the
/// accumulated value before it is written — identity for a plain reduction,
/// division by the reduced length for `mean_axis_into`.
#[allow(clippy::too_many_arguments)]
fn fold_axis_reduction<T: Copy>(
    meta: &AxisReductionMeta,
    input: &[T],
    output: &mut [T],
    combine: fn(T, T) -> Option<T>,
    identity: T,
    op_name: &str,
    preserve_extremes: bool,
    finalize: impl Fn(T) -> T,
) -> Result<()> {
    let axis = meta.offsets[2] as usize;
    let output_len = meta.offsets[3] as usize;
    let axis_len = meta.input_shape[axis] as usize;
    let in_base = i64::from(meta.offsets[0]);
    let out_base = i64::from(meta.offsets[1]);
    let (in_axis_stride, in_outer_stride, out_outer_stride) = if axis == 0 {
        (
            i64::from(meta.input_strides[0]),
            i64::from(meta.input_strides[1]),
            i64::from(meta.output_strides[1]),
        )
    } else {
        (
            i64::from(meta.input_strides[1]),
            i64::from(meta.input_strides[0]),
            i64::from(meta.output_strides[0]),
        )
    };
    for i in 0..output_len {
        let i_i64 = i64::try_from(i).expect("invariant: axis index fits i64");
        let lane_base = in_base + i_i64 * in_outer_stride;
        let acc = fold_lane(
            input,
            lane_base,
            in_axis_stride,
            axis_len,
            combine,
            identity,
            op_name,
            preserve_extremes,
        )?;
        let out_off = usize::try_from(out_base + i_i64 * out_outer_stride)
            .expect("invariant: validated layout offset stays in-bounds");
        output[out_off] = finalize(acc);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fold_axis3_reduction<T: Copy>(
    meta: &AxisReduction3Meta,
    input: &[T],
    output: &mut [T],
    combine: fn(T, T) -> Option<T>,
    identity: T,
    op_name: &str,
    preserve_extremes: bool,
    finalize: impl Fn(T) -> T,
) -> Result<()> {
    let axis = meta.offsets[2] as usize;
    let output_len = meta.offsets[3] as usize;
    let d0 = meta.input_shape[0] as usize;
    let d1 = meta.input_shape[1] as usize;
    let d2 = meta.input_shape[2] as usize;
    let in_base = i64::from(meta.offsets[0]);
    let out_base = i64::from(meta.offsets[1]);
    let (axis_len, in_axis_stride, outer_dim1, in_s0, in_s1, out_s0, out_s1) = match axis {
        0 => (
            d0,
            i64::from(meta.input_strides[0]),
            d2,
            i64::from(meta.input_strides[1]),
            i64::from(meta.input_strides[2]),
            i64::from(meta.output_strides[1]),
            i64::from(meta.output_strides[2]),
        ),
        1 => (
            d1,
            i64::from(meta.input_strides[1]),
            d2,
            i64::from(meta.input_strides[0]),
            i64::from(meta.input_strides[2]),
            i64::from(meta.output_strides[0]),
            i64::from(meta.output_strides[2]),
        ),
        _ => (
            d2,
            i64::from(meta.input_strides[2]),
            d1,
            i64::from(meta.input_strides[0]),
            i64::from(meta.input_strides[1]),
            i64::from(meta.output_strides[0]),
            i64::from(meta.output_strides[1]),
        ),
    };
    let mut o0: usize = 0;
    let mut o1: usize = 0;
    for _ in 0..output_len {
        let o0_i64 = i64::try_from(o0).expect("invariant: axis index fits i64");
        let o1_i64 = i64::try_from(o1).expect("invariant: axis index fits i64");
        let lane_base = in_base + o0_i64 * in_s0 + o1_i64 * in_s1;
        let acc = fold_lane(
            input,
            lane_base,
            in_axis_stride,
            axis_len,
            combine,
            identity,
            op_name,
            preserve_extremes,
        )?;
        let out_off = usize::try_from(out_base + o0_i64 * out_s0 + o1_i64 * out_s1)
            .expect("invariant: validated layout offset stays in-bounds");
        output[out_off] = finalize(acc);
        o1 += 1;
        if o1 == outer_dim1 {
            o1 = 0;
            o0 += 1;
        }
    }
    Ok(())
}

impl<T> AxisReductionOps<HostDevice, T> for HostAxisReductionOps
where
    T: DialectScalar<Host> + Pod + NumericElement,
{
    type Dialect = Host;
    type Prepared<'op>
        = HostPreparedAxisReduction<'op, T>
    where
        T: 'op;

    fn mean_axis_into(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, 2>,
    ) -> Result<()>
    where
        SumOp: CombineExpr<Host>,
        T: OpIdentity<SumOp> + IdentityToken<SumOp, Host>,
    {
        let reduced_len = axis_len(input.layout.shape(), axis)?;
        if reduced_len == 0 {
            return Err(HephaestusError::DispatchFailed {
                message: format!("mean_axis is undefined for empty axis {axis}"),
            });
        }
        let Some(dispatch) = plan_axis_reduction(
            input.layout,
            input.buffer.read().len(),
            output.layout,
            output.buffer.read().len(),
            axis,
            BlockWidth::DEFAULT,
            input.buffer.aliases(output.buffer),
        )?
        else {
            return Ok(());
        };
        let divisor = element_count::<T>(reduced_len)?;
        let input_cells = input.buffer.read();
        let mut output_cells = output.buffer.write();
        fold_axis_reduction(
            &dispatch.meta,
            &input_cells,
            &mut output_cells,
            combine_fn::<SumOp, T>(),
            <T as OpIdentity<SumOp>>::IDENTITY,
            core::any::type_name::<SumOp>(),
            false,
            |sum| {
                sum.checked_div(divisor)
                    .expect("invariant: reduced axis length is non-zero (rejected above)")
            },
        )
    }

    fn prepare_reduce_axis_into<'op, Op>(
        &self,
        _device: &HostDevice,
        input: StridedView<'op, HostBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'op, HostBuffer<T>, 2>,
    ) -> Result<Self::Prepared<'op>>
    where
        Op: CombineExpr<Host>,
        T: OpIdentity<Op> + IdentityToken<Op, Host>,
    {
        let dispatch = plan_axis_reduction(
            input.layout,
            input.buffer.read().len(),
            output.layout,
            output.buffer.read().len(),
            axis,
            BlockWidth::DEFAULT,
            input.buffer.aliases(output.buffer),
        )?;
        Ok(HostPreparedAxisReduction {
            input,
            output,
            meta: dispatch.map(|d| d.meta),
            combine: combine_fn::<Op, T>(),
            identity: <T as OpIdentity<Op>>::IDENTITY,
            op_name: core::any::type_name::<Op>(),
            preserve_extremes: is_extremum_op::<Op>(),
        })
    }

    fn dispatch_prepared(&self, _device: &HostDevice, prepared: &Self::Prepared<'_>) -> Result<()> {
        let Some(meta) = prepared.meta else {
            return Ok(());
        };
        let input_cells = prepared.input.buffer.read();
        let mut output_cells = prepared.output.buffer.write();
        fold_axis_reduction(
            &meta,
            &input_cells,
            &mut output_cells,
            prepared.combine,
            prepared.identity,
            prepared.op_name,
            prepared.preserve_extremes,
            |acc| acc,
        )
    }

    fn reduce_axis3_into<Op>(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, 3>,
    ) -> Result<()>
    where
        Op: CombineExpr<Host>,
        T: OpIdentity<Op> + IdentityToken<Op, Host>,
    {
        let Some(dispatch) = plan_axis_reduction_3d(
            input.layout,
            input.buffer.read().len(),
            output.layout,
            output.buffer.read().len(),
            axis,
            BlockWidth::DEFAULT,
            input.buffer.aliases(output.buffer),
        )?
        else {
            return Ok(());
        };
        let input_cells = input.buffer.read();
        let mut output_cells = output.buffer.write();
        fold_axis3_reduction(
            &dispatch.meta,
            &input_cells,
            &mut output_cells,
            combine_fn::<Op, T>(),
            <T as OpIdentity<Op>>::IDENTITY,
            core::any::type_name::<Op>(),
            is_extremum_op::<Op>(),
            |acc| acc,
        )
    }

    fn mean_axis3_into(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, 3>,
    ) -> Result<()>
    where
        SumOp: CombineExpr<Host>,
        T: OpIdentity<SumOp> + IdentityToken<SumOp, Host>,
    {
        let reduced_len = axis3_len(input.layout.shape(), axis)?;
        if reduced_len == 0 {
            return Err(HephaestusError::DispatchFailed {
                message: format!("mean_axis3 is undefined for empty axis {axis}"),
            });
        }
        let Some(dispatch) = plan_axis_reduction_3d(
            input.layout,
            input.buffer.read().len(),
            output.layout,
            output.buffer.read().len(),
            axis,
            BlockWidth::DEFAULT,
            input.buffer.aliases(output.buffer),
        )?
        else {
            return Ok(());
        };
        let divisor = element_count::<T>(reduced_len)?;
        let input_cells = input.buffer.read();
        let mut output_cells = output.buffer.write();
        fold_axis3_reduction(
            &dispatch.meta,
            &input_cells,
            &mut output_cells,
            combine_fn::<SumOp, T>(),
            <T as OpIdentity<SumOp>>::IDENTITY,
            core::any::type_name::<SumOp>(),
            false,
            |sum| {
                sum.checked_div(divisor)
                    .expect("invariant: reduced axis length is non-zero (rejected above)")
            },
        )
    }

    fn min_axis3_into(
        &self,
        device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, 3>,
    ) -> Result<()>
    where
        MinOp: CombineExpr<Host>,
        T: OpIdentity<MinOp> + IdentityToken<MinOp, Host>,
    {
        if axis3_len(input.layout.shape(), axis)? == 0 {
            return Err(HephaestusError::DispatchFailed {
                message: format!("min_axis3 is undefined for empty axis {axis}"),
            });
        }
        self.reduce_axis3_into::<MinOp>(device, input, axis, output)
    }

    fn max_axis3_into(
        &self,
        device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, 3>,
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, 3>,
    ) -> Result<()>
    where
        MaxOp: CombineExpr<Host>,
        T: OpIdentity<MaxOp> + IdentityToken<MaxOp, Host>,
    {
        if axis3_len(input.layout.shape(), axis)? == 0 {
            return Err(HephaestusError::DispatchFailed {
                message: format!("max_axis3 is undefined for empty axis {axis}"),
            });
        }
        self.reduce_axis3_into::<MaxOp>(device, input, axis, output)
    }
}
