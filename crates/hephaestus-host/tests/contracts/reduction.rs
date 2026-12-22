//! Host instantiation of the shared full- and axis-reduction conformance
//! clauses, plus the host-specific cases the shared fixtures do not reach:
//! the `CombineExpr<Host>::value` `None` path (ADR 0061) and integer
//! wraparound.

use hephaestus_conformance::{assert_axis_reduction_contract, assert_full_reduction_contract};
use hephaestus_core::{
    CombineExpr, ComputeDevice, FullReductionOps, HephaestusError, Host, OpIdentity, ProdOp,
    Result, StridedView, SumOp,
};
use hephaestus_host::{HostDevice, HostFullReductionOps};
use leto::Layout;

#[test]
fn host_satisfies_the_full_reduction_contract() {
    assert_full_reduction_contract(&HostDevice::new(), &HostFullReductionOps);
}

#[test]
fn host_satisfies_the_axis_reduction_contract() {
    assert_axis_reduction_contract(&HostDevice::new(), &hephaestus_host::HostAxisReductionOps);
}

#[test]
fn host_rank3_axis_reduction_preserves_infinities_and_handles_all_axes() {
    use hephaestus_core::{AxisReductionOps, MaxOp, MinOp};

    let device = HostDevice::new();
    let ops = hephaestus_host::HostAxisReductionOps;
    let data = [
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        -2.0,
        3.0,
        4.0,
        -5.0,
        1.0,
        2.0,
        3.0,
        4.0,
    ];
    let input = device.upload(&data).expect("upload rank-3 data");
    let in_layout = Layout::c_contiguous([2, 2, 3]).expect("in layout");

    // axis 1 max: preserves -inf in row 0, col 0? Let's check exact slices:
    // Slice (0, *, 0) = [-inf, inf], (0, *, 1) = [-inf, -2], (0, *, 2) = [inf, 3]
    let out = device.alloc_zeroed::<f32>(6).expect("out alloc");
    let out_layout = Layout::c_contiguous([2, 1, 3]).expect("out layout");
    ops.max_axis3_into(
        &device,
        StridedView::new(&input, &in_layout),
        1,
        StridedView::new(&out, &out_layout),
    )
    .expect("host max_axis3");
    assert_eq!(
        device.download_owned(&out).expect("download"),
        vec![f32::INFINITY, -2.0, f32::INFINITY, 4.0, 3.0, 4.0]
    );

    // All -inf slice preserves -inf for MaxOp and all +inf preserves +inf for MinOp
    let inf_data = [
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
    ];
    let inf_buf = device.upload(&inf_data).expect("upload inf");
    let inf_layout = Layout::c_contiguous([2, 2, 1]).expect("inf layout");
    let inf_out = device.alloc_zeroed::<f32>(2).expect("inf out");
    let inf_out_layout = Layout::c_contiguous([2, 1, 1]).expect("inf out layout");
    ops.reduce_axis3_into::<MaxOp>(
        &device,
        StridedView::new(&inf_buf, &inf_layout),
        1,
        StridedView::new(&inf_out, &inf_out_layout),
    )
    .expect("host max inf");
    assert_eq!(
        device.download_owned(&inf_out).expect("download max inf"),
        vec![f32::NEG_INFINITY, f32::INFINITY]
    );
    ops.reduce_axis3_into::<MinOp>(
        &device,
        StridedView::new(&inf_buf, &inf_layout),
        1,
        StridedView::new(&inf_out, &inf_out_layout),
    )
    .expect("host min inf");
    assert_eq!(
        device.download_owned(&inf_out).expect("download min inf"),
        vec![f32::NEG_INFINITY, f32::INFINITY]
    );

    // Axis 0 sum & axis 2 mean
    let out0 = device.alloc_zeroed::<f32>(6).expect("out0");
    let out0_layout = Layout::c_contiguous([1, 2, 3]).expect("out0 layout");
    ops.reduce_axis3_into::<SumOp>(
        &device,
        StridedView::new(&input, &in_layout),
        0,
        StridedView::new(&out0, &out0_layout),
    )
    .expect("host sum axis 0");
    assert_eq!(
        device.download_owned(&out0).expect("download out0"),
        vec![
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            1.0,
            7.0
        ]
    );

    let out2 = device.alloc_zeroed::<f32>(4).expect("out2");
    let out2_layout = Layout::c_contiguous([2, 2, 1]).expect("out2 layout");
    ops.mean_axis3_into(
        &device,
        StridedView::new(&input, &in_layout),
        2,
        StridedView::new(&out2, &out2_layout),
    )
    .expect("host mean axis 2");
    let mean2 = device.download_owned(&out2).expect("download mean2");
    assert!(mean2[0].is_nan()); // (-inf + -inf + +inf) / 3
    assert!(mean2[1].is_infinite() && mean2[1].is_sign_positive());
    assert!((mean2[2] - 0.0).abs() < 1e-6);
    assert!((mean2[3] - 3.0).abs() < 1e-6);
}

/// A combine marker that implements the source trait for `Host` directly,
/// without `CombineValue` — the overlap analysis ADR 0061 Consequences
/// documents: legal, and `value` reports `None`.
#[derive(Clone, Copy, Debug)]
struct LocalNoValueOp;

impl CombineExpr<Host> for LocalNoValueOp {
    const EXPR: &'static str = "unused: the host never renders this operator";
}

impl OpIdentity<LocalNoValueOp> for f32 {
    const IDENTITY: Self = 0.0;
}

/// An operator with no host value function is a typed dispatch failure, not
/// a silent identity fallback.
#[test]
fn an_operator_without_a_host_value_function_is_a_typed_dispatch_failure() {
    let device = HostDevice::new();
    let ops = HostFullReductionOps;
    let source = device.upload(&[1.0f32, 2.0, 3.0]).expect("upload");
    let source_layout = Layout::c_contiguous([3]).expect("layout");
    let out = device.alloc_zeroed::<f32>(1).expect("output alloc");
    let out_layout = Layout::c_contiguous([1]).expect("scalar layout");

    let error = ops
        .reduce_full_into::<LocalNoValueOp, 1>(
            &device,
            StridedView::new(&source, &source_layout),
            StridedView::new(&out, &out_layout),
        )
        .expect_err("an operator with no host value function must be rejected");
    let rendered = format!("{error}");
    assert!(
        rendered.contains("LocalNoValueOp") && rendered.contains("no host value function"),
        "error must name the unsupported operator, got {rendered:?}"
    );
    let mut got = [9.0f32; 1];
    device.download(&out, &mut got).expect("download");
    assert_eq!(
        got,
        [0.0],
        "a rejected reduction must not touch the output past its zeroed allocation"
    );
}

fn reduce_u32<Op>(device: &HostDevice, ops: &HostFullReductionOps, values: &[u32; 2]) -> u32
where
    Op: CombineExpr<Host>,
    u32: OpIdentity<Op> + hephaestus_core::IdentityToken<Op, Host>,
{
    let source = device.upload(values.as_slice()).expect("upload");
    let source_layout = Layout::c_contiguous([2]).expect("layout");
    let out = device.alloc_zeroed::<u32>(1).expect("output alloc");
    let out_layout = Layout::c_contiguous([1]).expect("scalar layout");
    ops.reduce_full_into::<Op, 1>(
        device,
        StridedView::new(&source, &source_layout),
        StridedView::new(&out, &out_layout),
    )
    .expect("reduction dispatch");
    let mut got = [0u32; 1];
    device.download(&out, &mut got).expect("download");
    got[0]
}

/// `SumOp` and `ProdOp` wrap in two's complement (ADR 0061 Decision 6, via
/// `eunomia::NumericElement::wrapping_add`/`wrapping_mul`), matching WGSL's
/// integer arithmetic rather than panicking on overflow.
#[test]
fn integer_reductions_wrap_on_overflow() {
    let device = HostDevice::new();
    let ops = HostFullReductionOps;
    assert_eq!(
        reduce_u32::<SumOp>(&device, &ops, &[u32::MAX, 1]),
        0,
        "u32::MAX + 1 must wrap to 0, not panic"
    );
    assert_eq!(
        reduce_u32::<ProdOp>(&device, &ops, &[u32::MAX, 2]),
        u32::MAX.wrapping_mul(2),
        "u32::MAX * 2 must wrap, not panic"
    );
}

/// `mean_axis_into` rejects an empty reduced axis rather than dividing by
/// zero, matching `hephaestus-wgpu`'s `mean_axis_into` free function.
#[test]
fn mean_axis_rejects_an_empty_reduced_axis() {
    use hephaestus_core::AxisReductionOps;
    let device = HostDevice::new();
    let ops = hephaestus_host::HostAxisReductionOps;
    let input = device.upload::<f32>(&[]).expect("upload");
    let input_layout = Layout::c_contiguous([0, 3]).expect("input layout");
    let out = device.alloc_zeroed::<f32>(3).expect("output alloc");
    let out_layout = Layout::c_contiguous([1, 3]).expect("output layout");

    let result: Result<()> = ops.mean_axis_into(
        &device,
        StridedView::new(&input, &input_layout),
        0,
        StridedView::new(&out, &out_layout),
    );
    assert!(
        matches!(result, Err(HephaestusError::DispatchFailed { .. })),
        "{result:?}"
    );
}

/// `mean_axis_into` divides the column sums by the reduced axis length as the
/// element type: exact for floats, truncating for integers.
#[test]
fn mean_axis_divides_by_the_reduced_axis_length() {
    use hephaestus_core::AxisReductionOps;
    let device = HostDevice::new();
    let ops = hephaestus_host::HostAxisReductionOps;
    let input_layout = Layout::c_contiguous([3, 2]).expect("input layout");
    let out_layout = Layout::c_contiguous([1, 2]).expect("output layout");

    let floats = device
        .upload::<f32>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .expect("upload");
    let float_out = device.alloc_zeroed::<f32>(2).expect("output alloc");
    ops.mean_axis_into(
        &device,
        StridedView::new(&floats, &input_layout),
        0,
        StridedView::new(&float_out, &out_layout),
    )
    .expect("float mean");
    let mut mean = [0.0_f32; 2];
    device.download(&float_out, &mut mean).expect("download");
    assert_eq!(mean, [3.0, 4.0]);

    let integers = device.upload::<i32>(&[1, 2, 3, 4, 4, 6]).expect("upload");
    let integer_out = device.alloc_zeroed::<i32>(2).expect("output alloc");
    ops.mean_axis_into(
        &device,
        StridedView::new(&integers, &input_layout),
        0,
        StridedView::new(&integer_out, &out_layout),
    )
    .expect("integer mean");
    let mut mean = [0_i32; 2];
    device.download(&integer_out, &mut mean).expect("download");
    // Column sums 8 and 12 over three rows: 8 / 3 truncates to 2, 12 / 3 is 4.
    assert_eq!(mean, [2, 4]);
}
