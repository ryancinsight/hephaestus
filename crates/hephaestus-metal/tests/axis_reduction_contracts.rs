//! Metal instantiation of the shared axis-reduction conformance clauses.
//!
//! The assertions live once in `hephaestus-conformance`, generic over
//! [`hephaestus_core::ComputeDevice`] and [`hephaestus_core::AxisReductionOps`];
//! this file only supplies the device and the backend's seam value. The clauses
//! cover `prod_axis_into` and `prepare_reduce_axis_into`, two of the six shared
//! entry points no backend exercised before `ATLAS-ARCH-001`.

#![cfg(target_os = "macos")]

use hephaestus_conformance::assert_axis_reduction_contract;
use hephaestus_core::{
    AxisReductionOps, ComputeDevice, ComputeDeviceAcquisition, DeviceFeature, DevicePreference,
    MaxOp, MinOp, StridedView, SumOp,
};
use hephaestus_metal::{MetalAxisReductionOps, MetalDevice};
use leto::Layout;

#[test]
fn metal_satisfies_the_axis_reduction_contract() {
    let device = MetalDevice::try_default()
        .expect("Metal axis-reduction conformance requires a physical device");
    assert_axis_reduction_contract(&device, &MetalAxisReductionOps::default());
}

fn cpu_reduce_axis3(
    data: &[f32],
    layout: &Layout<3>,
    axis: usize,
    combine: impl Fn(f32, f32) -> f32,
    mean: bool,
) -> Vec<f32> {
    let shape = layout.shape();
    let strides = layout.strides();
    let base = layout.offset() as isize;
    let mut out_shape = shape;
    out_shape[axis] = 1;
    let out_len = out_shape[0] * out_shape[1] * out_shape[2];
    let mut out = vec![0.0_f32; out_len];
    for o0 in 0..out_shape[0] {
        for o1 in 0..out_shape[1] {
            for o2 in 0..out_shape[2] {
                let mut acc = 0.0_f32;
                for r in 0..shape[axis] {
                    let i0 = if axis == 0 { r } else { o0 };
                    let i1 = if axis == 1 { r } else { o1 };
                    let i2 = if axis == 2 { r } else { o2 };
                    let off = (base
                        + i0 as isize * strides[0]
                        + i1 as isize * strides[1]
                        + i2 as isize * strides[2]) as usize;
                    let v = data[off];
                    acc = if r == 0 { v } else { combine(acc, v) };
                }
                if mean {
                    acc /= shape[axis] as f32;
                }
                let out_idx = (o0 * out_shape[1] + o1) * out_shape[2] + o2;
                out[out_idx] = acc;
            }
        }
    }
    out
}

#[test]
fn metal_rank3_axis_reductions_match_reference_across_axes_strides_infinities_and_f16() {
    let base = MetalDevice::try_default().expect("Metal device required");
    let device = MetalDevice::try_acquire_device(
        "hephaestus-metal-axis3-f16",
        DevicePreference::HighPerformance,
        &[DeviceFeature::ShaderF16],
        base.wgpu_device().device_limits(),
    )
    .expect("Metal ShaderF16 device acquisition");
    let ops = MetalAxisReductionOps::default();

    // 1. Contiguous [2, 3, 10] exercises tiled axis=0, tiled axis=1 (inner >= 8), parallel axis=2
    let data: Vec<f32> = (0..60).map(|i| (i as f32 - 20.0) * 0.25).collect();
    let input = device.upload(&data).expect("upload");
    let in_layout = Layout::c_contiguous([2, 3, 10]).expect("layout");
    for axis in 0..3 {
        let mut out_shape = [2, 3, 10];
        out_shape[axis] = 1;
        let out_layout = Layout::c_contiguous(out_shape).expect("out layout");
        let out_len = out_shape[0] * out_shape[1] * out_shape[2];
        let out = device.alloc_zeroed::<f32>(out_len).expect("out alloc");

        ops.reduce_axis3_into::<SumOp>(
            &device,
            StridedView::new(&input, &in_layout),
            axis,
            StridedView::new(&out, &out_layout),
        )
        .expect("sum axis3");
        assert_eq!(
            device.download_owned(&out).expect("dl"),
            cpu_reduce_axis3(&data, &in_layout, axis, |a, b| a + b, false),
            "sum axis {axis}"
        );

        ops.mean_axis3_into(
            &device,
            StridedView::new(&input, &in_layout),
            axis,
            StridedView::new(&out, &out_layout),
        )
        .expect("mean axis3");
        let got_mean = device.download_owned(&out).expect("dl");
        let exp_mean = cpu_reduce_axis3(&data, &in_layout, axis, |a, b| a + b, true);
        for (g, e) in got_mean.iter().zip(exp_mean.iter()) {
            assert!((g - e).abs() <= 1e-5, "mean axis {axis}: {g} vs {e}");
        }

        ops.prod_axis3_into(
            &device,
            StridedView::new(&input, &in_layout),
            axis,
            StridedView::new(&out, &out_layout),
        )
        .expect("prod axis3");
        let got_prod = device.download_owned(&out).expect("dl");
        let exp_prod = cpu_reduce_axis3(&data, &in_layout, axis, |a, b| a * b, false);
        for (g, e) in got_prod.iter().zip(exp_prod.iter()) {
            let tol = 1e-4 * e.abs().max(1.0);
            assert!((g - e).abs() <= tol, "prod axis {axis}: {g} vs {e}");
        }

        ops.min_axis3_into(
            &device,
            StridedView::new(&input, &in_layout),
            axis,
            StridedView::new(&out, &out_layout),
        )
        .expect("min axis3");
        assert_eq!(
            device.download_owned(&out).expect("dl"),
            cpu_reduce_axis3(&data, &in_layout, axis, f32::min, false),
            "min axis {axis}"
        );

        ops.max_axis3_into(
            &device,
            StridedView::new(&input, &in_layout),
            axis,
            StridedView::new(&out, &out_layout),
        )
        .expect("max axis3");
        assert_eq!(
            device.download_owned(&out).expect("dl"),
            cpu_reduce_axis3(&data, &in_layout, axis, f32::max, false),
            "max axis {axis}"
        );
    }

    // 2. Small inner [3, 4, 3] (parallel axis=1) + non-contiguous strides & offset
    let backing: Vec<f32> = (0..100).map(|i| i as f32 * 0.5).collect();
    let backing_buf = device.upload(&backing).expect("upload backing");
    let nc_layout = Layout::try_new([3, 4, 3], [1, 3, 12], 5).expect("non-contiguous layout");
    for axis in 0..3 {
        let mut out_shape = [3, 4, 3];
        out_shape[axis] = 1;
        let out_layout = Layout::c_contiguous(out_shape).expect("out layout");
        let out_len = out_shape[0] * out_shape[1] * out_shape[2];
        let out = device.alloc_zeroed::<f32>(out_len).expect("out alloc");
        ops.reduce_axis3_into::<SumOp>(
            &device,
            StridedView::new(&backing_buf, &nc_layout),
            axis,
            StridedView::new(&out, &out_layout),
        )
        .expect("non-contiguous sum axis3");
        assert_eq!(
            device.download_owned(&out).expect("dl"),
            cpu_reduce_axis3(&backing, &nc_layout, axis, |a, b| a + b, false),
            "non-contiguous sum axis {axis}"
        );
    }

    // 3. All -inf and all +inf slices must be preserved in both rank-2 and rank-3 Min/Max
    let inf_host = [
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
    ];
    let inf_buf = device.upload(&inf_host).expect("upload inf");
    let inf_layout2 = Layout::c_contiguous([2, 3]).expect("inf layout2");
    let inf_out2_layout = Layout::c_contiguous([2, 1]).expect("inf out2 layout");
    let inf_out2 = device.alloc_zeroed::<f32>(2).expect("inf out2");
    ops.reduce_axis_into::<MaxOp>(
        &device,
        StridedView::new(&inf_buf, &inf_layout2),
        1,
        StridedView::new(&inf_out2, &inf_out2_layout),
    )
    .expect("rank-2 max inf");
    assert_eq!(
        device.download_owned(&inf_out2).expect("dl"),
        vec![f32::NEG_INFINITY, f32::INFINITY]
    );
    ops.reduce_axis_into::<MinOp>(
        &device,
        StridedView::new(&inf_buf, &inf_layout2),
        1,
        StridedView::new(&inf_out2, &inf_out2_layout),
    )
    .expect("rank-2 min inf");
    assert_eq!(
        device.download_owned(&inf_out2).expect("dl"),
        vec![f32::NEG_INFINITY, f32::INFINITY]
    );

    let inf_layout3 = Layout::c_contiguous([2, 3, 1]).expect("inf layout3");
    let inf_out3_layout = Layout::c_contiguous([2, 1, 1]).expect("inf out3 layout");
    let inf_out3 = device.alloc_zeroed::<f32>(2).expect("inf out3");
    ops.max_axis3_into(
        &device,
        StridedView::new(&inf_buf, &inf_layout3),
        1,
        StridedView::new(&inf_out3, &inf_out3_layout),
    )
    .expect("rank-3 max inf");
    assert_eq!(
        device.download_owned(&inf_out3).expect("dl"),
        vec![f32::NEG_INFINITY, f32::INFINITY]
    );
    ops.min_axis3_into(
        &device,
        StridedView::new(&inf_buf, &inf_layout3),
        1,
        StridedView::new(&inf_out3, &inf_out3_layout),
    )
    .expect("rank-3 min inf");
    assert_eq!(
        device.download_owned(&inf_out3).expect("dl"),
        vec![f32::NEG_INFINITY, f32::INFINITY]
    );

    // 4. eunomia::F16 rank-3 sum and max with -inf slice
    if !device
        .wgpu_device()
        .supports_device_feature(DeviceFeature::ShaderF16)
    {
        return;
    }
    let f16_host = [
        eunomia::F16::from_bits(0xFC00), // -inf
        eunomia::F16::from_bits(0xFC00), // -inf
        eunomia::F16::from_bits(0x3C00), // 1.0
        eunomia::F16::from_bits(0x4000), // 2.0
    ];
    let f16_buf = device.upload(&f16_host).expect("upload f16");
    let f16_in_layout = Layout::c_contiguous([2, 2, 1]).expect("f16 in");
    let f16_out_layout = Layout::c_contiguous([2, 1, 1]).expect("f16 out");
    let f16_out = device
        .alloc_zeroed::<eunomia::F16>(2)
        .expect("alloc f16 out");
    ops.max_axis3_into(
        &device,
        StridedView::new(&f16_buf, &f16_in_layout),
        1,
        StridedView::new(&f16_out, &f16_out_layout),
    )
    .expect("f16 max_axis3");
    let f16_got: Vec<u16> = device
        .download_owned(&f16_out)
        .expect("dl f16")
        .into_iter()
        .map(eunomia::F16::to_bits)
        .collect();
    assert_eq!(f16_got, vec![0xFC00, 0x4000]);

    ops.reduce_axis3_into::<SumOp>(
        &device,
        StridedView::new(&f16_buf, &f16_in_layout),
        1,
        StridedView::new(&f16_out, &f16_out_layout),
    )
    .expect("f16 sum_axis3");
    let f16_sum: Vec<u16> = device
        .download_owned(&f16_out)
        .expect("dl f16 sum")
        .into_iter()
        .map(eunomia::F16::to_bits)
        .collect();
    assert_eq!(f16_sum, vec![0xFC00, 0x4200]); // -inf, 3.0
}
