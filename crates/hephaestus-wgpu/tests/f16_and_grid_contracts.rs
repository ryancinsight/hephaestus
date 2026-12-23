//! Live Metal/WGPU `ShaderF16` and 2D-grid (>16.77M elements) contract tests.

use super::device_features::device_with_optional_features;
use eunomia::F16;
use hephaestus_core::{
    AddOp, ArgReduceOps, AxisReductionOps, BlockWidth, CatOps, ComputeDevice, DeviceFeature,
    ElementwiseOps, EmbeddingOps, GeluTanhGradOp, GeluTanhOp, IdentityOp, MulOp, SiluGradOp,
    SiluOp, StridedView, SumOp,
};
use hephaestus_wgpu::{
    StridedOperand, WgpuArgReduceOps, WgpuAxisReductionOps, WgpuCatOps, WgpuDevice,
    WgpuElementwiseOps, WgpuEmbeddingOps, batched_matmul_into, binary_elementwise_into,
    matmul_into, scalar_elementwise_into, scalar_elementwise_strided_into, unary_elementwise_into,
    unary_elementwise_strided_into,
};
use leto::Layout;

fn acquire_f16_device() -> Option<WgpuDevice> {
    let device =
        device_with_optional_features("hephaestus-f16-contracts", &[DeviceFeature::ShaderF16])?;
    if !device.supports_device_feature(DeviceFeature::ShaderF16) {
        return None;
    }
    Some(device)
}

fn bits(values: &[F16]) -> Vec<u16> {
    values.iter().copied().map(F16::to_bits).collect()
}

pub(crate) fn f16_kernels_execute_end_to_end_on_metal() {
    let Some(device) = acquire_f16_device() else {
        return;
    };

    let one = F16::from_bits(0x3C00); // 1.0
    let two = F16::from_bits(0x4000); // 2.0
    let three = F16::from_bits(0x4200); // 3.0
    let four = F16::from_bits(0x4400); // 4.0
    let neg_inf = F16::from_bits(0xFC00); // -inf

    // 1. Strided IdentityOp (contiguous materialization of transposed [2, 2])
    let src_2x2 = device.upload(&[one, two, three, four]).expect("upload");
    let transposed = Layout::try_new([2, 2], [1, 2], 0).expect("transposed");
    let contig = Layout::c_contiguous([2, 2]).expect("contig");
    let dst_2x2 = device.alloc_zeroed::<F16>(4).expect("alloc");
    unary_elementwise_strided_into::<IdentityOp, F16, 2>(
        &device,
        StridedOperand {
            buffer: &src_2x2,
            layout: &transposed,
        },
        StridedOperand {
            buffer: &dst_2x2,
            layout: &contig,
        },
        BlockWidth::DEFAULT,
    )
    .expect("strided f16 IdentityOp");
    assert_eq!(
        bits(&device.download_owned(&dst_2x2).expect("dl")),
        bits(&[one, three, two, four])
    );

    // 2. Strided scalar add (4-byte uniform padding for 2-byte F16)
    let scalar_dst = device.alloc_zeroed::<F16>(4).expect("alloc scalar");
    scalar_elementwise_strided_into::<AddOp, F16, 2>(
        &device,
        StridedOperand {
            buffer: &src_2x2,
            layout: &contig,
        },
        two,
        StridedOperand {
            buffer: &scalar_dst,
            layout: &contig,
        },
        BlockWidth::DEFAULT,
    )
    .expect("strided f16 scalar add");
    assert_eq!(
        bits(&device.download_owned(&scalar_dst).expect("dl")),
        bits(&[
            three,
            four,
            F16::from_bits(0x4500), // 5.0
            F16::from_bits(0x4600), // 6.0
        ])
    );

    // 3. Contiguous elementwise unary / binary / scalar
    let ew_unary = device.alloc_zeroed::<F16>(4).expect("alloc ew unary");
    unary_elementwise_into::<IdentityOp, F16>(&device, &src_2x2, &ew_unary, BlockWidth::DEFAULT)
        .expect("contiguous f16 unary");
    assert_eq!(
        bits(&device.download_owned(&ew_unary).expect("dl")),
        bits(&[one, two, three, four])
    );

    let ew_binary = device.alloc_zeroed::<F16>(4).expect("alloc ew binary");
    binary_elementwise_into::<AddOp, F16>(
        &device,
        &src_2x2,
        &ew_unary,
        &ew_binary,
        BlockWidth::DEFAULT,
    )
    .expect("contiguous f16 binary");
    assert_eq!(
        bits(&device.download_owned(&ew_binary).expect("dl")),
        bits(&[
            two,
            four,
            F16::from_bits(0x4600), // 6.0
            F16::from_bits(0x4800), // 8.0
        ])
    );

    let ew_scalar = device.alloc_zeroed::<F16>(4).expect("alloc ew scalar");
    scalar_elementwise_into::<MulOp, F16>(&device, &src_2x2, two, &ew_scalar, BlockWidth::DEFAULT)
        .expect("contiguous f16 scalar");
    assert_eq!(
        bits(&device.download_owned(&ew_scalar).expect("dl")),
        bits(&[
            two,
            four,
            F16::from_bits(0x4600), // 6.0
            F16::from_bits(0x4800), // 8.0
        ])
    );

    // 4. Prepared elementwise seam unary / binary / scalar
    let ew_ops = WgpuElementwiseOps;
    let seam_out = device.alloc_zeroed::<F16>(4).expect("alloc seam");
    let prep_u = ew_ops
        .prepare_unary_into::<IdentityOp, 2>(
            &device,
            StridedView::new(&src_2x2, &contig),
            StridedView::new(&seam_out, &contig),
        )
        .expect("seam prepare unary");
    <WgpuElementwiseOps as ElementwiseOps<WgpuDevice, F16>>::dispatch_unary::<2>(
        &ew_ops, &device, &prep_u,
    )
    .expect("seam dispatch unary");
    assert_eq!(
        bits(&device.download_owned(&seam_out).expect("dl")),
        bits(&[one, two, three, four])
    );

    let prep_b = ew_ops
        .prepare_binary_into::<AddOp, 2>(
            &device,
            StridedView::new(&src_2x2, &contig),
            StridedView::new(&ew_unary, &contig),
            StridedView::new(&seam_out, &contig),
        )
        .expect("seam prepare binary");
    <WgpuElementwiseOps as ElementwiseOps<WgpuDevice, F16>>::dispatch_binary::<2>(
        &ew_ops, &device, &prep_b,
    )
    .expect("seam dispatch binary");
    assert_eq!(
        bits(&device.download_owned(&seam_out).expect("dl")),
        bits(&[
            two,
            four,
            F16::from_bits(0x4600), // 6.0
            F16::from_bits(0x4800), // 8.0
        ])
    );

    let prep_s = ew_ops
        .prepare_scalar_into::<AddOp, 2>(
            &device,
            StridedView::new(&src_2x2, &contig),
            one,
            StridedView::new(&seam_out, &contig),
        )
        .expect("seam prepare scalar");
    <WgpuElementwiseOps as ElementwiseOps<WgpuDevice, F16>>::dispatch_scalar::<2>(
        &ew_ops, &device, &prep_s,
    )
    .expect("seam dispatch scalar");
    assert_eq!(
        bits(&device.download_owned(&seam_out).expect("dl")),
        bits(&[two, three, four, F16::from_bits(0x4500)])
    );

    // 5. Matmul f16: [[1, 2], [3, 4]] * [[1, 0], [0, 1]] = [[1, 2], [3, 4]]
    let eye = device
        .upload(&[one, F16::ZERO, F16::ZERO, one])
        .expect("upload eye");
    let mm_out = device.alloc_zeroed::<F16>(4).expect("alloc mm");
    matmul_into(
        &device,
        StridedOperand {
            buffer: &src_2x2,
            layout: &contig,
        },
        StridedOperand {
            buffer: &eye,
            layout: &contig,
        },
        StridedOperand {
            buffer: &mm_out,
            layout: &contig,
        },
    )
    .expect("f16 matmul");
    assert_eq!(
        bits(&device.download_owned(&mm_out).expect("dl")),
        bits(&[one, two, three, four])
    );

    // 6. Cat f16 along axis 0
    let cat_out = device.alloc_zeroed::<F16>(8).expect("alloc cat");
    let cat_layout = Layout::c_contiguous([4, 2]).expect("cat layout");
    WgpuCatOps
        .cat_into(
            &device,
            &[
                StridedView::new(&src_2x2, &contig),
                StridedView::new(&eye, &contig),
            ],
            0,
            StridedView::new(&cat_out, &cat_layout),
        )
        .expect("f16 cat");
    assert_eq!(
        bits(&device.download_owned(&cat_out).expect("dl")),
        bits(&[one, two, three, four, one, F16::ZERO, F16::ZERO, one])
    );

    // 7. Embedding gather + scatter_add_into_with_padding f16
    let emb_ops = WgpuEmbeddingOps;
    let emb_idx = device.upload(&[1_u32, 0_u32, 1_u32]).expect("emb idx");
    let emb_out = device.alloc_zeroed::<F16>(6).expect("emb out");
    emb_ops
        .gather_into(&device, &src_2x2, 2, 2, &emb_idx, &emb_out)
        .expect("f16 embedding gather");
    assert_eq!(
        bits(&device.download_owned(&emb_out).expect("dl")),
        bits(&[three, four, one, two, three, four])
    );
    let emb_grad_table = device.upload(&[F16::ZERO; 4]).expect("emb grad table");
    let emb_grad_out = device
        .upload(&[one, two, three, four, two, one])
        .expect("emb grad out");
    emb_ops
        .scatter_add_into_with_padding(
            &device,
            &emb_grad_table,
            2,
            2,
            &emb_idx,
            &emb_grad_out,
            Some(1),
        )
        .expect("f16 embedding scatter_add_into_with_padding");
    assert_eq!(
        bits(&device.download_owned(&emb_grad_table).expect("dl")),
        bits(&[three, four, F16::ZERO, F16::ZERO])
    );

    // 8. Rank-3 reduction f16 (sum + max preserving -inf)
    let r3_in = device.upload(&[neg_inf, neg_inf, one, two]).expect("r3 in");
    let r3_in_layout = Layout::c_contiguous([2, 2, 1]).expect("r3 in layout");
    let r3_out_layout = Layout::c_contiguous([2, 1, 1]).expect("r3 out layout");
    let r3_out = device.alloc_zeroed::<F16>(2).expect("r3 out");
    WgpuAxisReductionOps
        .max_axis3_into(
            &device,
            StridedView::new(&r3_in, &r3_in_layout),
            1,
            StridedView::new(&r3_out, &r3_out_layout),
        )
        .expect("f16 max_axis3");
    assert_eq!(
        bits(&device.download_owned(&r3_out).expect("dl")),
        bits(&[neg_inf, two])
    );
    WgpuAxisReductionOps
        .reduce_axis3_into::<SumOp>(
            &device,
            StridedView::new(&r3_in, &r3_in_layout),
            1,
            StridedView::new(&r3_out, &r3_out_layout),
        )
        .expect("f16 sum_axis3");
    assert_eq!(
        bits(&device.download_owned(&r3_out).expect("dl")),
        bits(&[neg_inf, three])
    );

    // 9. F16 SiluOp / GeluTanhOp / SiluGradOp / GeluTanhGradOp compile and run cleanly
    let act_in = device
        .upload(&[
            neg_inf,
            F16::from_bits(0xC000), // -2.0
            F16::ZERO,
            two,
        ])
        .expect("act in");
    let act_out = device.alloc_zeroed::<F16>(4).expect("act out");
    unary_elementwise_into::<SiluOp, F16>(&device, &act_in, &act_out, BlockWidth::DEFAULT)
        .expect("f16 SiluOp");
    let silu = device.download_owned(&act_out).expect("dl silu");
    assert_eq!(silu[0].to_f32(), 0.0);
    assert!((silu[2].to_f32() - 0.0).abs() < 1e-3);
    assert!((silu[3].to_f32() - (2.0 / (1.0 + (-2.0_f32).exp()))).abs() < 1e-2);

    unary_elementwise_into::<SiluGradOp, F16>(&device, &act_in, &act_out, BlockWidth::DEFAULT)
        .expect("f16 SiluGradOp");
    let silu_g = device.download_owned(&act_out).expect("dl silu_g");
    assert_eq!(silu_g[0].to_f32(), 0.0);
    assert!((silu_g[2].to_f32() - 0.5).abs() < 1e-2);

    unary_elementwise_into::<GeluTanhOp, F16>(&device, &act_in, &act_out, BlockWidth::DEFAULT)
        .expect("f16 GeluTanhOp");
    let gelu = device.download_owned(&act_out).expect("dl gelu");
    assert_eq!(gelu[0].to_f32(), 0.0);
    assert!((gelu[2].to_f32() - 0.0).abs() < 1e-3);
    assert!(gelu[3].to_f32() > 1.9);

    unary_elementwise_into::<GeluTanhGradOp, F16>(&device, &act_in, &act_out, BlockWidth::DEFAULT)
        .expect("f16 GeluTanhGradOp");
    let gelu_g = device.download_owned(&act_out).expect("dl gelu_g");
    assert_eq!(gelu_g[0].to_f32(), 0.0);
    assert!((gelu_g[2].to_f32() - 0.5).abs() < 1e-2);

    // GeluTanhGradOp must not overflow f16 x^2/x^3 to NaN at |x| >= 256.
    let extreme_in = device
        .upload(&[
            F16::from_f32(-512.0),
            F16::from_f32(-256.0),
            F16::from_f32(256.0),
            F16::from_f32(512.0),
        ])
        .expect("extreme in");
    unary_elementwise_into::<GeluTanhGradOp, F16>(
        &device,
        &extreme_in,
        &act_out,
        BlockWidth::DEFAULT,
    )
    .expect("f16 GeluTanhGradOp extreme");
    let gelu_ext = device.download_owned(&act_out).expect("dl gelu_ext");
    assert_eq!(
        gelu_ext.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        vec![0.0, 0.0, 1.0, 1.0]
    );

    // 10. F16 parallel argmax/argmin (axis_len >= 256) with exact lowest-index tie-breaking
    let axis_len = 513_usize;
    let mut arg_host = vec![F16::ZERO; 2 * axis_len];
    // Row 0: tie for max at indices 17 and 400 (value 3.0); tie for min at 5 and 300 (-2.0).
    arg_host[17] = three;
    arg_host[400] = three;
    arg_host[5] = F16::from_bits(0xC000); // -2.0
    arg_host[300] = F16::from_bits(0xC000);
    // Row 1: unique max at 512 (4.0), unique min at 257 (-2.0)
    arg_host[axis_len + 512] = four;
    arg_host[axis_len + 257] = F16::from_bits(0xC000);
    let arg_buf = device.upload(&arg_host).expect("arg upload");
    let arg_in_layout = Layout::c_contiguous([2, axis_len]).expect("arg in layout");
    let arg_out_layout = Layout::c_contiguous([2, 1]).expect("arg out layout");
    let arg_out = device.alloc_zeroed::<u32>(2).expect("arg out");
    WgpuArgReduceOps
        .argmax_axis_into(
            &device,
            StridedView::new(&arg_buf, &arg_in_layout),
            1,
            StridedView::new(&arg_out, &arg_out_layout),
        )
        .expect("f16 parallel argmax");
    assert_eq!(
        device.download_owned(&arg_out).expect("dl argmax"),
        vec![17, 512]
    );
    WgpuArgReduceOps
        .argmin_axis_into(
            &device,
            StridedView::new(&arg_buf, &arg_in_layout),
            1,
            StridedView::new(&arg_out, &arg_out_layout),
        )
        .expect("f16 parallel argmin");
    assert_eq!(
        device.download_owned(&arg_out).expect("dl argmin"),
        vec![5, 257]
    );
}

pub(crate) fn strided_identity_2d_grid_scales_past_16_7m_elements() {
    let Some(device) = acquire_f16_device() else {
        return;
    };
    // 65,535 * 256 = 16,776,960 max elements in a 1D dispatch; +512 forces groups_y = 2.
    let len = 65_535 * 256 + 512;
    let src = device.alloc_zeroed::<F16>(len).expect("alloc large src");
    let dst = device.alloc_zeroed::<F16>(len).expect("alloc large dst");
    let tail_val = F16::from_bits(0x4200); // 3.0
    device
        .write_sub_buffer(&src, len - 2, &[F16::ZERO, tail_val])
        .expect("write tail sentinel");
    let layout = Layout::c_contiguous([len]).expect("large layout");
    unary_elementwise_strided_into::<IdentityOp, F16, 1>(
        &device,
        StridedOperand {
            buffer: &src,
            layout: &layout,
        },
        StridedOperand {
            buffer: &dst,
            layout: &layout,
        },
        BlockWidth::DEFAULT,
    )
    .expect("strided 2D grid >16.77M elements");

    let mut last = [F16::ZERO; 1];
    let got = device.download_owned(&dst).expect("download large dst");
    last[0] = got[len - 1];
    assert_eq!(last[0].to_bits(), tail_val.to_bits());
    assert_eq!(got[0].to_bits(), 0);
}

fn ref_matmul_f32(a: &[f32], a_layout: &Layout<2>, b: &[f32], b_layout: &Layout<2>) -> Vec<f32> {
    let [m, k] = a_layout.shape();
    let [_, n] = b_layout.shape();
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f32;
            for kk in 0..k {
                let a_idx = (a_layout.offset() as isize
                    + r as isize * a_layout.strides()[0]
                    + kk as isize * a_layout.strides()[1]) as usize;
                let b_idx = (b_layout.offset() as isize
                    + kk as isize * b_layout.strides()[0]
                    + c as isize * b_layout.strides()[1]) as usize;
                acc += a[a_idx] * b[b_idx];
            }
            out[r * n + c] = acc;
        }
    }
    out
}

pub(crate) fn gemv_and_batched_matmul_parity_f32_and_f16() {
    let Some(device) = device_with_optional_features(
        "hephaestus-gemv-contracts",
        &[DeviceFeature::ShaderF16, DeviceFeature::Subgroups],
    ) else {
        return;
    };
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);

    // Test M = 1..=4 for both transposed B (vec4-aligned and non-4-aligned fallback) and row-major B.
    for m in 1..=4 {
        for (k, n, offset_a, offset_b) in [(128_usize, 37_usize, 0_usize, 0_usize), (67, 19, 1, 1)]
        {
            let a_len = offset_a + m * k + 3;
            let b_len = offset_b + n * k + 3;
            let a_host: Vec<f32> = (0..a_len)
                .map(|i| ((i * 7 + 3) % 23) as f32 * 0.1 - 1.0)
                .collect();
            let b_host: Vec<f32> = (0..b_len)
                .map(|i| ((i * 11 + 5) % 19) as f32 * 0.1 - 0.9)
                .collect();

            let a_layout = Layout::try_new([m, k], [k as isize, 1], offset_a).expect("a layout");
            // Transposed B: logically [k, n] backed by row-major [n, k]
            let bt_layout = Layout::try_new([k, n], [1, k as isize], offset_b).expect("bt layout");
            // Row-major B: logically [k, n]
            let brm_layout =
                Layout::try_new([k, n], [n as isize, 1], offset_b).expect("brm layout");
            let c_layout = Layout::c_contiguous([m, n]).expect("c layout");

            let a_buf = device.upload(&a_host).expect("a upload");
            let b_buf = device.upload(&b_host).expect("b upload");
            let c_buf = device.alloc_zeroed::<f32>(m * n).expect("c alloc");

            // Transposed B (f32)
            matmul_into(
                &device,
                StridedOperand {
                    buffer: &a_buf,
                    layout: &a_layout,
                },
                StridedOperand {
                    buffer: &b_buf,
                    layout: &bt_layout,
                },
                StridedOperand {
                    buffer: &c_buf,
                    layout: &c_layout,
                },
            )
            .expect("f32 gemv transposed");
            let got = device.download_owned(&c_buf).expect("dl");
            let expected = ref_matmul_f32(&a_host, &a_layout, &b_host, &bt_layout);
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "f32 gemv-t m={m} k={k} off={offset_a} idx={i}: {g} vs {e}"
                );
            }

            // Row-major B (f32)
            matmul_into(
                &device,
                StridedOperand {
                    buffer: &a_buf,
                    layout: &a_layout,
                },
                StridedOperand {
                    buffer: &b_buf,
                    layout: &brm_layout,
                },
                StridedOperand {
                    buffer: &c_buf,
                    layout: &c_layout,
                },
            )
            .expect("f32 gemv row-major");
            let got = device.download_owned(&c_buf).expect("dl");
            let expected = ref_matmul_f32(&a_host, &a_layout, &b_host, &brm_layout);
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "f32 gemv-rm m={m} k={k} off={offset_a} idx={i}: {g} vs {e}"
                );
            }

            if has_f16 {
                let a_f16: Vec<F16> = a_host.iter().copied().map(F16::from_f32).collect();
                let b_f16: Vec<F16> = b_host.iter().copied().map(F16::from_f32).collect();
                let a_f16_f32: Vec<f32> = a_f16.iter().copied().map(F16::to_f32).collect();
                let b_f16_f32: Vec<f32> = b_f16.iter().copied().map(F16::to_f32).collect();
                let a_buf_h = device.upload(&a_f16).expect("a h upload");
                let b_buf_h = device.upload(&b_f16).expect("b h upload");
                let c_buf_h = device.alloc_zeroed::<F16>(m * n).expect("c h alloc");

                matmul_into(
                    &device,
                    StridedOperand {
                        buffer: &a_buf_h,
                        layout: &a_layout,
                    },
                    StridedOperand {
                        buffer: &b_buf_h,
                        layout: &bt_layout,
                    },
                    StridedOperand {
                        buffer: &c_buf_h,
                        layout: &c_layout,
                    },
                )
                .expect("f16 gemv transposed");
                let got_h = device.download_owned(&c_buf_h).expect("dl h");
                let expected_h = ref_matmul_f32(&a_f16_f32, &a_layout, &b_f16_f32, &bt_layout);
                for (i, (g, e)) in got_h.iter().zip(&expected_h).enumerate() {
                    let tol = 0.02 + 0.005 * e.abs();
                    assert!(
                        (g.to_f32() - e).abs() < tol,
                        "f16 gemv-t m={m} k={k} off={offset_a} idx={i}: {} vs {e}",
                        g.to_f32()
                    );
                }

                matmul_into(
                    &device,
                    StridedOperand {
                        buffer: &a_buf_h,
                        layout: &a_layout,
                    },
                    StridedOperand {
                        buffer: &b_buf_h,
                        layout: &brm_layout,
                    },
                    StridedOperand {
                        buffer: &c_buf_h,
                        layout: &c_layout,
                    },
                )
                .expect("f16 gemv row-major");
                let got_h = device.download_owned(&c_buf_h).expect("dl h");
                let expected_h = ref_matmul_f32(&a_f16_f32, &a_layout, &b_f16_f32, &brm_layout);
                for (i, (g, e)) in got_h.iter().zip(&expected_h).enumerate() {
                    let tol = 0.02 + 0.005 * e.abs();
                    assert!(
                        (g.to_f32() - e).abs() < tol,
                        "f16 gemv-rm m={m} k={k} off={offset_a} idx={i}: {} vs {e}",
                        g.to_f32()
                    );
                }
            }
        }
    }

    // F16 tiled GEMM with f32 accumulation: first half sums to +640_000 (>> f16::MAX 65_504)
    // before the second half cancels back to 0.0; f16 accumulation would produce NaN.
    if has_f16 {
        let (m, k, n) = (16_usize, 128_usize, 16_usize);
        let a_h: Vec<F16> = (0..m * k)
            .map(|i| F16::from_f32(if (i % k) < k / 2 { 100.0 } else { -100.0 }))
            .collect();
        let b_h = vec![F16::from_f32(100.0); k * n];
        let a_buf = device.upload(&a_h).expect("a overflow test");
        let b_buf = device.upload(&b_h).expect("b overflow test");
        let c_buf = device.alloc_zeroed::<F16>(m * n).expect("c overflow test");
        let a_l = Layout::c_contiguous([m, k]).expect("a l");
        let b_l = Layout::c_contiguous([k, n]).expect("b l");
        let c_l = Layout::c_contiguous([m, n]).expect("c l");
        matmul_into(
            &device,
            StridedOperand {
                buffer: &a_buf,
                layout: &a_l,
            },
            StridedOperand {
                buffer: &b_buf,
                layout: &b_l,
            },
            StridedOperand {
                buffer: &c_buf,
                layout: &c_l,
            },
        )
        .expect("f16 tiled matmul f32 accum");
        for v in device.download_owned(&c_buf).expect("dl overflow test") {
            assert_eq!(v.to_f32(), 0.0);
        }
    }

    // 3D batched matmul (regular + lhs broadcast + rhs broadcast)
    let (batch, m, k, n) = (3_usize, 5_usize, 19_usize, 7_usize);
    let a_full: Vec<f32> = (0..batch * m * k)
        .map(|i| (i % 13) as f32 * 0.25 - 1.5)
        .collect();
    let b_full: Vec<f32> = (0..batch * k * n)
        .map(|i| (i % 17) as f32 * 0.2 - 1.2)
        .collect();
    let a_buf = device.upload(&a_full).expect("a bmm");
    let b_buf = device.upload(&b_full).expect("b bmm");
    let c_buf = device.alloc_zeroed::<f32>(batch * m * n).expect("c bmm");
    let c_layout = Layout::c_contiguous([batch, m, n]).expect("c bmm layout");

    for (ab, bb) in [(batch, batch), (1, batch), (batch, 1)] {
        let a_l = Layout::c_contiguous([ab, m, k]).expect("a l");
        let b_l = Layout::c_contiguous([bb, k, n]).expect("b l");
        batched_matmul_into(
            &device,
            StridedOperand {
                buffer: &a_buf,
                layout: &a_l,
            },
            StridedOperand {
                buffer: &b_buf,
                layout: &b_l,
            },
            StridedOperand {
                buffer: &c_buf,
                layout: &c_layout,
            },
        )
        .expect("3d batched matmul");
        let got = device.download_owned(&c_buf).expect("dl bmm");
        for bi in 0..batch {
            let a_off = if ab == 1 { 0 } else { bi * m * k };
            let b_off = if bb == 1 { 0 } else { bi * k * n };
            let al2 = Layout::try_new([m, k], [k as isize, 1], a_off).expect("al2");
            let bl2 = Layout::try_new([k, n], [n as isize, 1], b_off).expect("bl2");
            let expected = ref_matmul_f32(&a_full, &al2, &b_full, &bl2);
            let slice = &got[bi * m * n..(bi + 1) * m * n];
            for (i, (g, e)) in slice.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "bmm ab={ab} bb={bb} b={bi} i={i}: {g} vs {e}"
                );
            }
        }
    }
}
