//! Live WGPU contracts for `EmbeddingOps::scatter_add_into_unchecked`,
//! `ElementwiseOps::copy_strided_into`, and
//! `ElementwiseOps::binary_update_inplace_into`.

use super::device_features::device_with_optional_features;
use eunomia::F16;
use hephaestus_core::{
    AddOp, ComputeDevice, DeviceFeature, ElementwiseOps, EmbeddingOps, HephaestusError, MulOp,
    StridedView, SubOp,
};
use hephaestus_wgpu::{WgpuDevice, WgpuElementwiseOps, WgpuEmbeddingOps};
use leto::Layout;

fn acquire_f16_capable_device() -> Option<WgpuDevice> {
    device_with_optional_features("hephaestus-rmw-scatter-f16", &[DeviceFeature::ShaderF16])
}

pub(super) fn scatter_add_into_unchecked_parity_padding_oob_and_batch() {
    let Some(device) = acquire_f16_capable_device() else {
        return;
    };
    let ops = WgpuEmbeddingOps;

    // 1. f32 parity vs scatter_add_into_with_padding with duplicate indices & padding_idx
    let init_table = vec![
        10.0_f32, 20.0, 30.0, // row 0
        99.0, 98.0, 97.0, // row 1 (padding_idx = 1)
        0.0, 0.0, 0.0, // row 2
        1.0, 2.0, 3.0, // row 3
    ];
    let indices_host = [2_u32, 0, 2, 1, 0];
    let grad_out_host = [
        1.0_f32, 2.0, 3.0, // pos 0 -> row 2
        4.0, 5.0, 6.0, // pos 1 -> row 0
        7.0, 8.0, 9.0, // pos 2 -> row 2
        100.0, 101.0, 102.0, // pos 3 -> row 1 (ignored)
        10.0, 11.0, 12.0, // pos 4 -> row 0
    ];

    let checked_tbl = device.upload(&init_table).expect("upload checked tbl");
    let unchecked_tbl = device.upload(&init_table).expect("upload unchecked tbl");
    let indices = device.upload(&indices_host).expect("upload indices");
    let grad_out = device.upload(&grad_out_host).expect("upload grad_out");

    ops.scatter_add_into_with_padding(&device, &checked_tbl, 4, 3, &indices, &grad_out, Some(1))
        .expect("checked scatter_add_into_with_padding");
    device
        .with_batch(|dev| {
            ops.scatter_add_into_unchecked(dev, &unchecked_tbl, 4, 3, &indices, &grad_out, Some(1))
        })
        .expect("unchecked scatter_add_into_unchecked in batch");

    let got_checked = device.download_owned(&checked_tbl).expect("dl checked");
    let got_unchecked = device.download_owned(&unchecked_tbl).expect("dl unchecked");
    assert_eq!(got_unchecked, got_checked);
    assert_eq!(
        got_unchecked,
        vec![
            24.0, 36.0, 48.0, // row 0
            99.0, 98.0, 97.0, // row 1 untouched
            8.0, 10.0, 12.0, // row 2
            1.0, 2.0, 3.0, // row 3 untouched
        ]
    );

    // 2. Ascending index-position accumulation order parity (no padding)
    let order_checked = device.alloc_zeroed::<f32>(1).expect("order checked");
    let order_unchecked = device.alloc_zeroed::<f32>(1).expect("order unchecked");
    let order_idx = device.upload(&[0_u32, 0, 0, 0]).expect("order idx");
    let order_grad = device
        .upload(&[1e20_f32, 1.0, -1e20, 1.0])
        .expect("order grad");
    ops.scatter_add_into_with_padding(&device, &order_checked, 1, 1, &order_idx, &order_grad, None)
        .expect("checked order");
    ops.scatter_add_into_unchecked(
        &device,
        &order_unchecked,
        1,
        1,
        &order_idx,
        &order_grad,
        None,
    )
    .expect("unchecked order");
    assert_eq!(
        device.download_owned(&order_unchecked).expect("dl order"),
        device
            .download_owned(&order_checked)
            .expect("dl order checked")
    );
    assert_eq!(
        device.download_owned(&order_unchecked).expect("dl order"),
        vec![1.0_f32]
    );

    // 3. Silent no-op on OOB index (valid indices still accumulate, no panic/error)
    let oob_tbl = device.upload(&[5.0_f32; 12]).expect("upload oob tbl");
    let oob_idx = device.upload(&[0_u32, 99, 2, 4]).expect("upload oob idx");
    let oob_grad = device
        .upload(&[
            1.0_f32, 2.0, 3.0, // row 0
            999.0, 999.0, 999.0, // OOB 99 -> no-op
            4.0, 5.0, 6.0, // row 2
            888.0, 888.0, 888.0, // OOB 4 -> no-op
        ])
        .expect("upload oob grad");
    ops.scatter_add_into_unchecked(&device, &oob_tbl, 4, 3, &oob_idx, &oob_grad, None)
        .expect("OOB index in unchecked scatter_add is a safe no-op");
    assert_eq!(
        device.download_owned(&oob_tbl).expect("dl oob tbl"),
        vec![
            6.0, 7.0, 8.0, // row 0 updated
            5.0, 5.0, 5.0, // row 1 untouched
            9.0, 10.0, 11.0, // row 2 updated
            5.0, 5.0, 5.0, // row 3 untouched
        ]
    );

    // Empty table with non-empty indices also succeeds cleanly as no-op
    let empty_tbl = device.alloc_zeroed::<f32>(0).expect("empty tbl");
    let one_idx = device.upload(&[0_u32]).expect("one idx");
    let one_grad = device.upload(&[1.0_f32, 2.0, 3.0]).expect("one grad");
    ops.scatter_add_into_unchecked(&device, &empty_tbl, 0, 3, &one_idx, &one_grad, None)
        .expect("empty table unchecked scatter_add is no-op");

    // 4. Rejections: OOB padding_idx, aliasing, foreign device
    assert!(matches!(
        ops.scatter_add_into_unchecked(&device, &unchecked_tbl, 4, 3, &indices, &grad_out, Some(4)),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        ops.scatter_add_into_unchecked(
            &device,
            &grad_out,
            indices_host.len(),
            3,
            &indices,
            &grad_out,
            None
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    let other = WgpuDevice::try_default("hephaestus-scatter-unchecked-foreign")
        .expect("acquire foreign device");
    let foreign_idx = other.upload(&indices_host).expect("foreign idx");
    assert!(matches!(
        ops.scatter_add_into_unchecked(
            &device,
            &unchecked_tbl,
            4,
            3,
            &foreign_idx,
            &grad_out,
            None
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));

    // 5. F16 parity (ShaderF16 guarded)
    if device.supports_device_feature(DeviceFeature::ShaderF16) {
        let f16_init: Vec<F16> = init_table.iter().copied().map(F16::from_f32).collect();
        let f16_grad: Vec<F16> = grad_out_host.iter().copied().map(F16::from_f32).collect();
        let f16_checked = device.upload(&f16_init).expect("upload f16 checked");
        let f16_unchecked = device.upload(&f16_init).expect("upload f16 unchecked");
        let f16_grad_buf = device.upload(&f16_grad).expect("upload f16 grad");

        ops.scatter_add_into_with_padding(
            &device,
            &f16_checked,
            4,
            3,
            &indices,
            &f16_grad_buf,
            Some(1),
        )
        .expect("f16 checked scatter_add");
        ops.scatter_add_into_unchecked(
            &device,
            &f16_unchecked,
            4,
            3,
            &indices,
            &f16_grad_buf,
            Some(1),
        )
        .expect("f16 unchecked scatter_add");

        let checked_bits: Vec<u16> = device
            .download_owned(&f16_checked)
            .expect("dl f16 checked")
            .into_iter()
            .map(F16::to_bits)
            .collect();
        let unchecked_bits: Vec<u16> = device
            .download_owned(&f16_unchecked)
            .expect("dl f16 unchecked")
            .into_iter()
            .map(F16::to_bits)
            .collect();
        assert_eq!(unchecked_bits, checked_bits);
    }
}

pub(super) fn copy_strided_into_preserves_outside_and_rejects_aliases() {
    let Some(device) = acquire_f16_capable_device() else {
        return;
    };
    let ops = WgpuElementwiseOps;

    // 1. f32 contiguous slice at offset 0 inside larger buffer
    let src_contig = device
        .upload(&[1.0_f32, 2.0, 3.0, 4.0])
        .expect("src contig");
    let dst_contig = device.upload(&[99.0_f32; 8]).expect("dst contig sentinel");
    let l_2x2 = Layout::c_contiguous([2, 2]).expect("2x2");
    ops.copy_strided_into(
        &device,
        StridedView::new(&src_contig, &l_2x2),
        StridedView::new(&dst_contig, &l_2x2),
    )
    .expect("f32 contig copy_strided_into");
    assert_eq!(
        device.download_owned(&dst_contig).expect("dl contig"),
        vec![1.0, 2.0, 3.0, 4.0, 99.0, 99.0, 99.0, 99.0]
    );

    // 2. f32 strided + non-zero offset + transposed src, preserving outside elements
    // dst buffer is [4, 5] filled with 999.0; write logical [2, 3] at offset 2 with strides [5, 1]
    // physical indices written: {2, 3, 4, 7, 8, 9}
    let sentinel = 999.0_f32;
    let dst_buf = device.upload(&[sentinel; 20]).expect("dst sentinel");
    // src buffer: [3, 2] row-major [[10, 20], [30, 40], [50, 60]] -> transposed [2, 3] is [[10, 30, 50], [20, 40, 60]]
    let src_buf = device
        .upload(&[0.0_f32, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        .expect("src offset");
    let src_layout = Layout::try_new([2, 3], [1, 2], 1).expect("src transposed offset");
    let dst_layout = Layout::try_new([2, 3], [5, 1], 2).expect("dst strided offset");
    device
        .with_batch(|dev| {
            ops.copy_strided_into(
                dev,
                StridedView::new(&src_buf, &src_layout),
                StridedView::new(&dst_buf, &dst_layout),
            )
        })
        .expect("f32 strided copy_strided_into in batch");

    let mut expected = vec![sentinel; 20];
    expected[2] = 10.0;
    expected[3] = 30.0;
    expected[4] = 50.0;
    expected[7] = 20.0;
    expected[8] = 40.0;
    expected[9] = 60.0;
    assert_eq!(
        device.download_owned(&dst_buf).expect("dl strided"),
        expected
    );

    // 3. Integer types (i32 and u32) strided copy with outside preservation
    let i_src = device.upload(&[-5_i32, 17, -42]).expect("i32 src");
    let i_dst = device.upload(&[777_i32; 8]).expect("i32 dst");
    let i_src_l = Layout::try_new([1, 3], [0, 1], 0).expect("i32 src l");
    let i_dst_l = Layout::try_new([1, 3], [4, 2], 1).expect("i32 dst l"); // writes indices 1, 3, 5
    ops.copy_strided_into(
        &device,
        StridedView::new(&i_src, &i_src_l),
        StridedView::new(&i_dst, &i_dst_l),
    )
    .expect("i32 copy_strided_into");
    assert_eq!(
        device.download_owned(&i_dst).expect("dl i32"),
        vec![777, -5, 777, 17, 777, -42, 777, 777]
    );

    let u_src = device.upload(&[11_u32, 22, 33]).expect("u32 src");
    let u_dst = device.upload(&[888_u32; 8]).expect("u32 dst");
    ops.copy_strided_into(
        &device,
        StridedView::new(&u_src, &i_src_l),
        StridedView::new(&u_dst, &i_dst_l),
    )
    .expect("u32 copy_strided_into");
    assert_eq!(
        device.download_owned(&u_dst).expect("dl u32"),
        vec![888, 11, 888, 22, 888, 33, 888, 888]
    );

    // 4. F16 strided + offset copy (ShaderF16 guarded)
    if device.supports_device_feature(DeviceFeature::ShaderF16) {
        let f16_sentinel = F16::from_f32(123.0);
        let h_src = device
            .upload(&[
                F16::from_f32(1.0),
                F16::from_f32(2.0),
                F16::from_f32(3.0),
                F16::from_f32(4.0),
            ])
            .expect("f16 src");
        let h_dst = device.upload(&[f16_sentinel; 10]).expect("f16 dst");
        let h_src_l = Layout::c_contiguous([2, 2]).expect("h_src_l");
        let h_dst_l = Layout::try_new([2, 2], [3, 1], 4).expect("h_dst_l"); // writes 4,5,7,8
        ops.copy_strided_into(
            &device,
            StridedView::new(&h_src, &h_src_l),
            StridedView::new(&h_dst, &h_dst_l),
        )
        .expect("f16 copy_strided_into");
        let got_bits: Vec<u16> = device
            .download_owned(&h_dst)
            .expect("dl f16")
            .into_iter()
            .map(F16::to_bits)
            .collect();
        let mut exp_h = vec![f16_sentinel; 10];
        exp_h[4] = F16::from_f32(1.0);
        exp_h[5] = F16::from_f32(2.0);
        exp_h[7] = F16::from_f32(3.0);
        exp_h[8] = F16::from_f32(4.0);
        let exp_bits: Vec<u16> = exp_h.into_iter().map(F16::to_bits).collect();
        assert_eq!(got_bits, exp_bits);
    }

    // 5. Rejections: aliasing, zero-stride dst, overlapping dst, foreign device, F16 without feature
    let snap_before = device.download_owned(&dst_buf).expect("snap before");
    let alias_err = ops
        .copy_strided_into(
            &device,
            StridedView::new(&dst_buf, &dst_layout),
            StridedView::new(&dst_buf, &dst_layout),
        )
        .expect_err("aliased src/dst must be rejected");
    assert!(matches!(alias_err, HephaestusError::DispatchFailed { .. }));

    let zero_stride_dst = Layout::try_new([2, 3], [0, 1], 0).expect("zero stride dst");
    let zs_err = ops
        .copy_strided_into(
            &device,
            StridedView::new(&src_buf, &src_layout),
            StridedView::new(&dst_buf, &zero_stride_dst),
        )
        .expect_err("zero-stride dst must be rejected");
    assert!(matches!(zs_err, HephaestusError::DispatchFailed { .. }));

    let overlap_dst = Layout::try_new([2, 2], [1, 1], 0).expect("overlap dst");
    let ov_err = ops
        .copy_strided_into(
            &device,
            StridedView::new(&src_contig, &l_2x2),
            StridedView::new(&dst_buf, &overlap_dst),
        )
        .expect_err("overlapping dst must be rejected");
    assert!(matches!(ov_err, HephaestusError::DispatchFailed { .. }));

    assert_eq!(
        device.download_owned(&dst_buf).expect("snap after"),
        snap_before,
        "failed copy_strided_into must not mutate dst"
    );

    let other = WgpuDevice::try_default("hephaestus-copy-strided-foreign").expect("foreign");
    let foreign_src = other.upload(&[1.0_f32; 4]).expect("foreign src");
    assert!(matches!(
        ops.copy_strided_into(
            &device,
            StridedView::new(&foreign_src, &l_2x2),
            StridedView::new(&dst_contig, &l_2x2),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));

    // Device without ShaderF16 rejects F16 copy_strided_into cleanly
    let no_f16_dev = WgpuDevice::try_default("hephaestus-copy-no-f16").expect("no f16 dev");
    if !no_f16_dev.supports_device_feature(DeviceFeature::ShaderF16) {
        let nf_src = no_f16_dev.alloc_zeroed::<F16>(4).expect("nf src");
        let nf_dst = no_f16_dev.alloc_zeroed::<F16>(4).expect("nf dst");
        assert!(matches!(
            ops.copy_strided_into(
                &no_f16_dev,
                StridedView::new(&nf_src, &l_2x2),
                StridedView::new(&nf_dst, &l_2x2),
            ),
            Err(HephaestusError::Unsupported { .. })
        ));
    }
}

pub(super) fn binary_update_inplace_into_rmw_preserves_outside_and_rejects_aliases() {
    let Some(device) = acquire_f16_capable_device() else {
        return;
    };
    let ops = WgpuElementwiseOps;

    // 1. f32 contiguous fast path (AddOp, SubOp, MulOp) preserving tail elements
    let dst_c = device
        .upload(&[10.0_f32, 20.0, 30.0, 40.0, 999.0, 888.0])
        .expect("dst_c");
    let rhs_c = device.upload(&[1.0_f32, 2.0, 3.0, 4.0]).expect("rhs_c");
    let l_4 = Layout::c_contiguous([4]).expect("l_4");
    ops.binary_update_inplace_into::<AddOp, 1>(
        &device,
        StridedView::new(&dst_c, &l_4),
        StridedView::new(&rhs_c, &l_4),
    )
    .expect("contig AddOp");
    assert_eq!(
        device.download_owned(&dst_c).expect("dl contig add"),
        vec![11.0, 22.0, 33.0, 44.0, 999.0, 888.0]
    );
    ops.binary_update_inplace_into::<SubOp, 1>(
        &device,
        StridedView::new(&dst_c, &l_4),
        StridedView::new(&rhs_c, &l_4),
    )
    .expect("contig SubOp");
    assert_eq!(
        device.download_owned(&dst_c).expect("dl contig sub"),
        vec![10.0, 20.0, 30.0, 40.0, 999.0, 888.0]
    );
    ops.binary_update_inplace_into::<MulOp, 1>(
        &device,
        StridedView::new(&dst_c, &l_4),
        StridedView::new(&rhs_c, &l_4),
    )
    .expect("contig MulOp");
    assert_eq!(
        device.download_owned(&dst_c).expect("dl contig mul"),
        vec![10.0, 40.0, 90.0, 160.0, 999.0, 888.0]
    );

    // 2. f32 strided + non-zero offset + broadcast rhs inside `with_batch`, preserving outside
    // dst: [4, 5] filled with 100.0..120.0; update [2, 3] at offset 2 with strides [5, 1] -> {2,3,4,7,8,9}
    let init_dst: Vec<f32> = (0..20).map(|i| 100.0 + i as f32).collect();
    let dst_s = device.upload(&init_dst).expect("dst_s");
    // rhs: [1, 3] at offset 1 -> [2.0, 3.0, 4.0], broadcast across rows
    let rhs_s = device.upload(&[99.0_f32, 2.0, 3.0, 4.0]).expect("rhs_s");
    let dst_l = Layout::try_new([2, 3], [5, 1], 2).expect("dst_l");
    let rhs_l = Layout::try_new([1, 3], [0, 1], 1).expect("rhs_l");
    device
        .with_batch(|dev| {
            ops.binary_update_inplace_into::<AddOp, 2>(
                dev,
                StridedView::new(&dst_s, &dst_l),
                StridedView::new(&rhs_s, &rhs_l),
            )?;
            ops.binary_update_inplace_into::<MulOp, 2>(
                dev,
                StridedView::new(&dst_s, &dst_l),
                StridedView::new(&rhs_s, &rhs_l),
            )
        })
        .expect("batched strided RMW");
    let mut expected_s = init_dst.clone();
    for &(idx, r) in &[(2, 2.0), (3, 3.0), (4, 4.0), (7, 2.0), (8, 3.0), (9, 4.0)] {
        expected_s[idx] = (expected_s[idx] + r) * r;
    }
    assert_eq!(
        device.download_owned(&dst_s).expect("dl strided rmw"),
        expected_s
    );

    // 3. i32 & u32 strided RMW with outside preservation
    let i_dst = device.upload(&[10_i32, 20, 30, 40, 50, 60]).expect("i_dst");
    let i_rhs = device.upload(&[-3_i32, 5]).expect("i_rhs");
    let i_dst_l = Layout::try_new([2], [2], 1).expect("i_dst_l"); // indices 1 and 3
    let i_rhs_l = Layout::c_contiguous([2]).expect("i_rhs_l");
    ops.binary_update_inplace_into::<AddOp, 1>(
        &device,
        StridedView::new(&i_dst, &i_dst_l),
        StridedView::new(&i_rhs, &i_rhs_l),
    )
    .expect("i32 RMW");
    assert_eq!(
        device.download_owned(&i_dst).expect("dl i32 rmw"),
        vec![10, 17, 30, 45, 50, 60]
    );

    let u_dst = device.upload(&[10_u32, 20, 30, 40, 50, 60]).expect("u_dst");
    let u_rhs = device.upload(&[3_u32, 5]).expect("u_rhs");
    ops.binary_update_inplace_into::<MulOp, 1>(
        &device,
        StridedView::new(&u_dst, &i_dst_l),
        StridedView::new(&u_rhs, &i_rhs_l),
    )
    .expect("u32 RMW");
    assert_eq!(
        device.download_owned(&u_dst).expect("dl u32 rmw"),
        vec![10, 60, 30, 200, 50, 60]
    );

    // 4. F16 strided + offset RMW (ShaderF16 guarded)
    if device.supports_device_feature(DeviceFeature::ShaderF16) {
        let h_init: Vec<F16> = (0..10).map(|i| F16::from_f32(10.0 + i as f32)).collect();
        let h_dst = device.upload(&h_init).expect("h_dst");
        let h_rhs = device
            .upload(&[F16::from_f32(1.5), F16::from_f32(2.5)])
            .expect("h_rhs");
        let h_dst_l = Layout::try_new([2, 2], [3, 1], 2).expect("h_dst_l"); // writes 2, 3, 5, 6
        let h_rhs_l = Layout::try_new([1, 2], [0, 1], 0).expect("h_rhs_l");
        ops.binary_update_inplace_into::<AddOp, 2>(
            &device,
            StridedView::new(&h_dst, &h_dst_l),
            StridedView::new(&h_rhs, &h_rhs_l),
        )
        .expect("f16 RMW");
        let mut h_exp = h_init;
        h_exp[2] = F16::from_f32(12.0 + 1.5);
        h_exp[3] = F16::from_f32(13.0 + 2.5);
        h_exp[5] = F16::from_f32(15.0 + 1.5);
        h_exp[6] = F16::from_f32(16.0 + 2.5);
        let got_bits: Vec<u16> = device
            .download_owned(&h_dst)
            .expect("dl h_dst")
            .into_iter()
            .map(F16::to_bits)
            .collect();
        let exp_bits: Vec<u16> = h_exp.into_iter().map(F16::to_bits).collect();
        assert_eq!(got_bits, exp_bits);
    }

    // 5. Rejections: aliasing, zero-stride dst, overlapping dst, foreign device, F16 without feature
    let snap = device.download_owned(&dst_s).expect("snap");
    assert!(matches!(
        ops.binary_update_inplace_into::<AddOp, 2>(
            &device,
            StridedView::new(&dst_s, &dst_l),
            StridedView::new(&dst_s, &dst_l),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    let zero_stride_dst = Layout::try_new([2, 3], [0, 1], 0).expect("zero stride");
    assert!(matches!(
        ops.binary_update_inplace_into::<AddOp, 2>(
            &device,
            StridedView::new(&dst_s, &zero_stride_dst),
            StridedView::new(&rhs_s, &rhs_l),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    let overlap_dst = Layout::try_new([2, 2], [1, 1], 0).expect("overlap");
    let l_2x2 = Layout::c_contiguous([2, 2]).expect("2x2");
    assert!(matches!(
        ops.binary_update_inplace_into::<AddOp, 2>(
            &device,
            StridedView::new(&dst_s, &overlap_dst),
            StridedView::new(&rhs_c, &l_2x2),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    assert_eq!(device.download_owned(&dst_s).expect("snap after"), snap);

    let other = WgpuDevice::try_default("hephaestus-rmw-foreign").expect("foreign");
    let foreign_rhs = other.upload(&[1.0_f32; 4]).expect("foreign rhs");
    assert!(matches!(
        ops.binary_update_inplace_into::<AddOp, 1>(
            &device,
            StridedView::new(&dst_c, &l_4),
            StridedView::new(&foreign_rhs, &l_4),
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));

    let no_f16_dev = WgpuDevice::try_default("hephaestus-rmw-no-f16").expect("no f16 dev");
    if !no_f16_dev.supports_device_feature(DeviceFeature::ShaderF16) {
        let nf_dst = no_f16_dev.alloc_zeroed::<F16>(4).expect("nf dst");
        let nf_rhs = no_f16_dev.alloc_zeroed::<F16>(4).expect("nf rhs");
        assert!(matches!(
            ops.binary_update_inplace_into::<AddOp, 1>(
                &no_f16_dev,
                StridedView::new(&nf_dst, &l_4),
                StridedView::new(&nf_rhs, &l_4),
            ),
            Err(HephaestusError::Unsupported { .. })
        ));
    }
}
