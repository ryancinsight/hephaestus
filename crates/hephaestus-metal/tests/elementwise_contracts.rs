//! Metal instantiation of the shared untyped elementwise clauses.
//!
//! The assertions live once in `hephaestus-conformance`, generic over
//! [`hephaestus_core::ComputeDevice`] and [`hephaestus_core::ElementwiseOps`];
//! this file only supplies the device and the backend's seam value.

#![cfg(target_os = "macos")]

use eunomia::F16;
use hephaestus_conformance::{
    assert_bessel_contract, assert_elementwise_contract, assert_elu_contract,
    assert_expm1_log1p_contract, assert_gelu_contract, assert_grad_tails_contract,
    assert_k0_contract, assert_mish_contract, assert_sinc_contract, assert_softplus_contract,
};
use hephaestus_core::{
    AddOp, ComputeDevice, ComputeDeviceAcquisition, DeviceFeature, DevicePreference,
    ElementwiseOps, HephaestusError, MulOp, StridedView,
};
use hephaestus_metal::{MetalDevice, MetalElementwiseOps};
use leto::Layout;

#[test]
fn metal_satisfies_the_elementwise_contract() {
    let device = MetalDevice::try_default()
        .expect("Metal elementwise conformance requires a physical device");
    assert_elementwise_contract(&device, &MetalElementwiseOps::default());
    assert_sinc_contract(&device, &MetalElementwiseOps::default());
    assert_bessel_contract(&device, &MetalElementwiseOps::default());
    assert_k0_contract(&device, &MetalElementwiseOps::default());
    assert_expm1_log1p_contract(&device, &MetalElementwiseOps::default());
    assert_softplus_contract(&device, &MetalElementwiseOps::default());
    assert_elu_contract(&device, &MetalElementwiseOps::default());
    assert_mish_contract(&device, &MetalElementwiseOps::default());
    assert_gelu_contract(&device, &MetalElementwiseOps::default());
    assert_grad_tails_contract(&device, &MetalElementwiseOps::default());
}

#[test]
fn metal_copy_strided_and_binary_update_inplace_contracts() {
    let base =
        MetalDevice::try_default().expect("Metal elementwise contract requires a physical device");
    let limits = base.wgpu_device().device_limits();
    let device = MetalDevice::try_acquire_device(
        "hephaestus-metal-rmw-f16",
        DevicePreference::HighPerformance,
        &[DeviceFeature::ShaderF16],
        limits,
    )
    .expect("Metal ShaderF16 device acquisition");
    let ops = MetalElementwiseOps::default();

    // f32 strided copy_strided_into preserving outside elements
    let dst = device.upload(&[77.0_f32; 12]).expect("upload dst");
    let src = device
        .upload(&[1.0_f32, 2.0, 3.0, 4.0])
        .expect("upload src");
    let src_l = Layout::c_contiguous([2, 2]).expect("src_l");
    let dst_l = Layout::try_new([2, 2], [4, 1], 3).expect("dst_l"); // writes 3,4,7,8
    ops.copy_strided_into(
        &device,
        StridedView::new(&src, &src_l),
        StridedView::new(&dst, &dst_l),
    )
    .expect("metal copy_strided_into");
    assert_eq!(
        device.download_owned(&dst).expect("dl dst"),
        vec![
            77.0, 77.0, 77.0, 1.0, 2.0, 77.0, 77.0, 3.0, 4.0, 77.0, 77.0, 77.0
        ]
    );

    // f32 binary_update_inplace_into preserving outside elements
    let rhs = device.upload(&[10.0_f32, 20.0]).expect("upload rhs");
    let rhs_l = Layout::try_new([1, 2], [0, 1], 0).expect("rhs_l");
    ops.binary_update_inplace_into::<AddOp, 2>(
        &device,
        StridedView::new(&dst, &dst_l),
        StridedView::new(&rhs, &rhs_l),
    )
    .expect("metal binary_update_inplace_into");
    assert_eq!(
        device.download_owned(&dst).expect("dl dst rmw"),
        vec![
            77.0, 77.0, 77.0, 11.0, 22.0, 77.0, 77.0, 13.0, 24.0, 77.0, 77.0, 77.0
        ]
    );

    // Aliasing and zero-stride dst rejections
    assert!(matches!(
        ops.copy_strided_into(
            &device,
            StridedView::new(&dst, &dst_l),
            StridedView::new(&dst, &dst_l),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    let zs = Layout::try_new([2, 2], [0, 1], 0).expect("zero stride");
    assert!(matches!(
        ops.binary_update_inplace_into::<MulOp, 2>(
            &device,
            StridedView::new(&dst, &zs),
            StridedView::new(&rhs, &rhs_l),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));

    if device
        .wgpu_device()
        .supports_device_feature(DeviceFeature::ShaderF16)
    {
        let h_dst = device
            .upload(&[F16::from_f32(5.0); 6])
            .expect("upload h_dst");
        let h_src = device
            .upload(&[F16::from_f32(2.0), F16::from_f32(3.0)])
            .expect("upload h_src");
        let h_src_l = Layout::c_contiguous([2]).expect("h_src_l");
        let h_dst_l = Layout::try_new([2], [2], 1).expect("h_dst_l"); // writes 1 and 3
        ops.copy_strided_into(
            &device,
            StridedView::new(&h_src, &h_src_l),
            StridedView::new(&h_dst, &h_dst_l),
        )
        .expect("metal f16 copy_strided_into");
        ops.binary_update_inplace_into::<MulOp, 1>(
            &device,
            StridedView::new(&h_dst, &h_dst_l),
            StridedView::new(&h_src, &h_src_l),
        )
        .expect("metal f16 binary_update_inplace_into");
        let bits: Vec<u16> = device
            .download_owned(&h_dst)
            .expect("dl h_dst")
            .into_iter()
            .map(F16::to_bits)
            .collect();
        let expected: Vec<u16> = [5.0, 4.0, 5.0, 9.0, 5.0, 5.0]
            .into_iter()
            .map(|v| F16::from_f32(v).to_bits())
            .collect();
        assert_eq!(bits, expected);
    }
}
