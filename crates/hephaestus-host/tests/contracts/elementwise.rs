//! Host instantiation of the shared elementwise conformance clauses
//! (ADR 0061), plus the host-specific dispatch cases its Verification plan
//! names: `f32` `Add` reaching `apply` through the `apply_real` default, and
//! `Pow`/a real-only unary operator on a non-real scalar as the typed host
//! error.

use eunomia::F16;
use hephaestus_conformance::{
    assert_bessel_contract, assert_elementwise_contract, assert_elu_contract,
    assert_expm1_log1p_contract, assert_gelu_contract, assert_grad_tails_contract,
    assert_k0_contract, assert_mish_contract, assert_sinc_contract, assert_softplus_contract,
    assert_typed_elementwise_contract,
};
use hephaestus_core::{
    AddOp, ComputeDevice, ElementwiseOps, ExpOp, HephaestusError, MulOp, PowOp, StridedView,
};
use hephaestus_host::{HostDevice, HostElementwiseOps};
use leto::Layout;

#[test]
fn host_satisfies_the_elementwise_contract() {
    assert_elementwise_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_sinc_contract() {
    assert_sinc_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_bessel_contract() {
    assert_bessel_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_k0_contract() {
    assert_k0_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_expm1_log1p_contract() {
    assert_expm1_log1p_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_softplus_contract() {
    assert_softplus_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_elu_contract() {
    assert_elu_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_mish_contract() {
    assert_mish_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_gelu_contract() {
    assert_gelu_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_grad_tails_contract() {
    assert_grad_tails_contract(&HostDevice::new(), &HostElementwiseOps);
}

#[test]
fn host_satisfies_the_typed_elementwise_contract() {
    assert_typed_elementwise_contract(&HostDevice::new(), &HostElementwiseOps);
}

/// ADR 0061 Verification plan: `f32` `Add` reaches `apply` through the
/// `apply_real` default (`AddOp` implements only `apply`, never
/// `apply_real`), because the host's per-scalar dispatch routes `f32`
/// through `BinaryExpr::real_value`.
#[test]
fn f32_add_reaches_apply_through_the_apply_real_default() {
    let device = HostDevice::new();
    let ops = HostElementwiseOps;
    let a = device.upload(&[1.5f32, -2.0]).expect("lhs upload");
    let b = device.upload(&[0.5f32, 4.0]).expect("rhs upload");
    let out = device.alloc_zeroed::<f32>(2).expect("output alloc");
    let layout = Layout::c_contiguous([2]).expect("layout");
    ops.binary_into::<AddOp, 1>(
        &device,
        StridedView::new(&a, &layout),
        StridedView::new(&b, &layout),
        StridedView::new(&out, &layout),
    )
    .expect("add dispatch");
    let mut got = [0.0f32; 2];
    device.download(&out, &mut got).expect("download");
    assert_eq!(
        got,
        [2.0, 2.0],
        "f32 Add must compute through apply_real's default"
    );
}

/// `Pow` is real-only (ADR 0061 Decision 3): `apply` reports no definition
/// over the full `NumericElement` set, so `i32` and `F16` dispatch through
/// `BinaryExpr::value` is the typed `DispatchFailed`, never a silent
/// identity or zero (ADR 0061 Verification plan).
#[test]
fn pow_on_a_non_real_scalar_is_the_typed_dispatch_failure() {
    let device = HostDevice::new();
    let ops = HostElementwiseOps;
    let layout = Layout::c_contiguous([1]).expect("layout");

    let a = device.upload(&[2i32]).expect("lhs upload");
    let b = device.upload(&[3i32]).expect("rhs upload");
    let out = device.alloc_zeroed::<i32>(1).expect("output alloc");
    let error = ops
        .binary_into::<PowOp, 1>(
            &device,
            StridedView::new(&a, &layout),
            StridedView::new(&b, &layout),
            StridedView::new(&out, &layout),
        )
        .expect_err("i32 Pow must have no host application");
    let rendered = format!("{error}");
    assert!(
        rendered.contains("PowOp") && rendered.contains("no host value function"),
        "error must name the unsupported operator, got {rendered:?}"
    );

    let a16 = device.upload(&[F16::from_f32(2.0)]).expect("lhs upload");
    let b16 = device.upload(&[F16::from_f32(3.0)]).expect("rhs upload");
    let out16 = device.alloc_zeroed::<F16>(1).expect("output alloc");
    let error16 = ops
        .binary_into::<PowOp, 1>(
            &device,
            StridedView::new(&a16, &layout),
            StridedView::new(&b16, &layout),
            StridedView::new(&out16, &layout),
        )
        .expect_err("F16 Pow must have no host application");
    assert!(format!("{error16}").contains("PowOp"));
}

/// Every unary operator is real-only (ADR 0061 Decision 2): an integer
/// scalar's per-type dispatch reports no application at all, the typed
/// `DispatchFailed` naming the operator.
#[test]
fn a_real_only_unary_operator_on_an_integer_scalar_is_the_typed_dispatch_failure() {
    let device = HostDevice::new();
    let ops = HostElementwiseOps;
    let a = device.upload(&[4i32]).expect("input upload");
    let out = device.alloc_zeroed::<i32>(1).expect("output alloc");
    let layout = Layout::c_contiguous([1]).expect("layout");
    let error = ops
        .unary_into::<ExpOp, 1>(
            &device,
            StridedView::new(&a, &layout),
            StridedView::new(&out, &layout),
        )
        .expect_err("i32 has no real-valued unary application");
    assert!(format!("{error}").contains("ExpOp"));
}

#[test]
fn host_copy_strided_and_binary_update_inplace_contracts() {
    let device = HostDevice::new();
    let ops = HostElementwiseOps;

    // F16 copy_strided_into and binary_update_inplace_into (including outside preservation)
    let h_dst = device
        .upload(&[F16::from_f32(10.0); 6])
        .expect("h_dst upload");
    let h_src = device
        .upload(&[F16::from_f32(2.0), F16::from_f32(3.0)])
        .expect("h_src upload");
    let src_l = Layout::c_contiguous([2]).expect("src_l");
    let dst_l = Layout::try_new([2], [2], 1).expect("dst_l");
    ops.copy_strided_into(
        &device,
        StridedView::new(&h_src, &src_l),
        StridedView::new(&h_dst, &dst_l),
    )
    .expect("host F16 copy_strided_into");
    ops.binary_update_inplace_into::<MulOp, 1>(
        &device,
        StridedView::new(&h_dst, &dst_l),
        StridedView::new(&h_src, &src_l),
    )
    .expect("host F16 binary_update_inplace_into");
    assert_eq!(
        device
            .download_owned(&h_dst)
            .expect("dl")
            .into_iter()
            .map(F16::to_f32)
            .collect::<Vec<_>>(),
        vec![10.0, 4.0, 10.0, 9.0, 10.0, 10.0]
    );

    // i32 strided copy & RMW
    let i_dst = device.upload(&[100_i32; 5]).expect("i_dst");
    let i_src = device.upload(&[-5_i32, 7]).expect("i_src");
    ops.copy_strided_into(
        &device,
        StridedView::new(&i_src, &src_l),
        StridedView::new(&i_dst, &dst_l),
    )
    .expect("host i32 copy_strided_into");
    ops.binary_update_inplace_into::<AddOp, 1>(
        &device,
        StridedView::new(&i_dst, &dst_l),
        StridedView::new(&i_src, &src_l),
    )
    .expect("host i32 binary_update_inplace_into");
    assert_eq!(
        device.download_owned(&i_dst).expect("dl i_dst"),
        vec![100, -10, 100, 14, 100]
    );

    // Aliasing and zero-stride dst rejections
    assert!(matches!(
        ops.copy_strided_into(
            &device,
            StridedView::new(&i_dst, &dst_l),
            StridedView::new(&i_dst, &dst_l),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    let zs = Layout::try_new([2, 2], [0, 1], 0).expect("zero stride");
    let rhs_l = Layout::c_contiguous([2, 2]).expect("2x2");
    assert!(matches!(
        ops.binary_update_inplace_into::<AddOp, 2>(
            &device,
            StridedView::new(&i_dst, &zs),
            StridedView::new(&i_src, &rhs_l),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
}
