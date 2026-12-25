//! Contract tests for 2D-tiled `f32`/`F16` matmul/batched_matmul and
//! `BatchUniformArena` + `BindGroupCache` reuse in `stateful_update` & `strided`.

use super::device_features::device_with_optional_features;
use eunomia::F16;
use hephaestus_core::{
    Adam, AdamParameters, AdamW, AdamWParameters, BlockWidth, ComputeDevice, DeviceFeature,
    HephaestusError, Sgd, SgdParameters, StatefulUpdateOperands, StatefulUpdateOps, StridedView,
};
use hephaestus_wgpu::{
    AddOp, MulOp, NegOp, StridedOperand, WgpuDevice, WgpuStatefulUpdateOps, batched_matmul_into,
    binary_elementwise_strided_into, matmul_into, scalar_elementwise_strided_into,
    unary_elementwise_strided_into,
};
use leto::Layout;

fn acquire_f16_device() -> Option<WgpuDevice> {
    let device =
        device_with_optional_features("hephaestus-tiled-gemm-f16", &[DeviceFeature::ShaderF16])?;
    if !device.supports_device_feature(DeviceFeature::ShaderF16) {
        return None;
    }
    Some(device)
}

fn cpu_matmul_2d(
    a: &[f32],
    a_layout: &Layout<2>,
    b: &[f32],
    b_layout: &Layout<2>,
    out_layout: &Layout<2>,
    out_len: usize,
) -> Vec<f32> {
    let [m, k] = a_layout.shape();
    let [_, n] = b_layout.shape();
    let mut out = vec![0.0_f32; out_len];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0_f32;
            for kk in 0..k {
                let ao = a_layout.offset_of([r, kk]).expect("a off");
                let bo = b_layout.offset_of([kk, c]).expect("b off");
                sum += a[ao] * b[bo];
            }
            let co = out_layout.offset_of([r, c]).expect("c off");
            out[co] = sum;
        }
    }
    out
}

fn cpu_batched_matmul_3d(
    a: &[f32],
    a_layout: &Layout<3>,
    b: &[f32],
    b_layout: &Layout<3>,
    out_layout: &Layout<3>,
    out_len: usize,
) -> Vec<f32> {
    let [batch, m, n] = out_layout.shape();
    let k = a_layout.shape()[2];
    let a_b1 = a_layout.shape()[0] == 1;
    let b_b1 = b_layout.shape()[0] == 1;
    let mut out = vec![0.0_f32; out_len];
    for bi in 0..batch {
        let abi = if a_b1 { 0 } else { bi };
        let bbi = if b_b1 { 0 } else { bi };
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0_f32;
                for kk in 0..k {
                    let ao = a_layout.offset_of([abi, r, kk]).expect("a off");
                    let bo = b_layout.offset_of([bbi, kk, c]).expect("b off");
                    sum += a[ao] * b[bo];
                }
                let co = out_layout.offset_of([bi, r, c]).expect("c off");
                out[co] = sum;
            }
        }
    }
    out
}

#[expect(clippy::too_many_arguments, reason = "concise 2D matmul test helper")]
fn run_2d_f32_case(
    device: &WgpuDevice,
    a_host: &[f32],
    a_layout: &Layout<2>,
    b_host: &[f32],
    b_layout: &Layout<2>,
    out_layout: &Layout<2>,
    out_alloc_len: usize,
    tol: f32,
    tag: &str,
) {
    let a_dev = device.upload(a_host).expect("upload a");
    let b_dev = device.upload(b_host).expect("upload b");
    let c_dev = device.alloc_zeroed::<f32>(out_alloc_len).expect("alloc c");
    matmul_into(
        device,
        StridedOperand {
            buffer: &a_dev,
            layout: a_layout,
        },
        StridedOperand {
            buffer: &b_dev,
            layout: b_layout,
        },
        StridedOperand {
            buffer: &c_dev,
            layout: out_layout,
        },
    )
    .unwrap_or_else(|e| panic!("f32 matmul {tag} failed: {e}"));
    let got = device.download_owned(&c_dev).expect("download c");
    let expected = cpu_matmul_2d(
        a_host,
        a_layout,
        b_host,
        b_layout,
        out_layout,
        out_alloc_len,
    );
    let [m, n] = out_layout.shape();
    for r in 0..m {
        for c in 0..n {
            let co = out_layout.offset_of([r, c]).expect("c off");
            let diff = (got[co] - expected[co]).abs();
            assert!(
                diff <= tol,
                "{tag} f32 mismatch at [{r},{c}]: got {}, expected {}, diff {diff} > tol {tol}",
                got[co],
                expected[co]
            );
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "concise 2D matmul test helper")]
fn run_2d_f16_case(
    device: &WgpuDevice,
    a_host_f32: &[f32],
    a_layout: &Layout<2>,
    b_host_f32: &[f32],
    b_layout: &Layout<2>,
    out_layout: &Layout<2>,
    out_alloc_len: usize,
    tol: f32,
    tag: &str,
) {
    let a_f16: Vec<F16> = a_host_f32.iter().copied().map(F16::from_f32).collect();
    let b_f16: Vec<F16> = b_host_f32.iter().copied().map(F16::from_f32).collect();
    let a_q: Vec<f32> = a_f16.iter().copied().map(F16::to_f32).collect();
    let b_q: Vec<f32> = b_f16.iter().copied().map(F16::to_f32).collect();

    let a_dev = device.upload(&a_f16).expect("upload a f16");
    let b_dev = device.upload(&b_f16).expect("upload b f16");
    let c_dev = device
        .alloc_zeroed::<F16>(out_alloc_len)
        .expect("alloc c f16");
    matmul_into(
        device,
        StridedOperand {
            buffer: &a_dev,
            layout: a_layout,
        },
        StridedOperand {
            buffer: &b_dev,
            layout: b_layout,
        },
        StridedOperand {
            buffer: &c_dev,
            layout: out_layout,
        },
    )
    .unwrap_or_else(|e| panic!("F16 matmul {tag} failed: {e}"));
    let got = device.download_owned(&c_dev).expect("download c f16");
    let expected = cpu_matmul_2d(&a_q, a_layout, &b_q, b_layout, out_layout, out_alloc_len);
    let [m, n] = out_layout.shape();
    for r in 0..m {
        for c in 0..n {
            let co = out_layout.offset_of([r, c]).expect("c off");
            let exp_f16 = F16::from_f32(expected[co]).to_f32();
            let got_f = got[co].to_f32();
            let diff = (got_f - exp_f16).abs();
            assert!(
                diff <= tol,
                "{tag} F16 mismatch at [{r},{c}]: got {got_f}, expected {exp_f16}, diff {diff} > tol {tol}"
            );
        }
    }
}

fn fill_pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31) % 29) as f32 - 14.0) * 0.0625)
        .collect()
}

pub(super) fn tiled_matmul_sizes_strides_offsets_f32_and_f16() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let f16_device = acquire_f16_device();

    // Matrix of shapes covering GEMV boundary (1, 4), 32x32 tile (5, 15, 16, 17),
    // 64x64 tile edges (63, 64, 65), and larger shapes (384, 1024).
    let shapes: &[(usize, usize, usize)] = &[
        (1, 1, 1),
        (1, 64, 7),
        (4, 128, 63),
        (5, 7, 16),
        (15, 63, 17),
        (16, 16, 16),
        (16, 128, 64),
        (17, 64, 128),
        (63, 65, 63),
        (64, 64, 64),
        (65, 128, 65),
        (384, 128, 64),
        (1024, 16, 64),
        (17, 1024, 64),
        (17, 64, 1024),
    ];

    for &(m, k, n) in shapes {
        let a_l = Layout::c_contiguous([m, k]).expect("a");
        let b_l = Layout::c_contiguous([k, n]).expect("b");
        let c_l = Layout::c_contiguous([m, n]).expect("c");
        let a_h = fill_pattern(m * k, 1);
        let b_h = fill_pattern(k * n, 2);
        let tol_f32 = 1e-4 * (k as f32).sqrt().max(1.0);
        run_2d_f32_case(
            &device,
            &a_h,
            &a_l,
            &b_h,
            &b_l,
            &c_l,
            m * n,
            tol_f32,
            &format!("contig_{m}x{k}x{n}"),
        );
        if let Some(ref f16_dev) = f16_device {
            let tol_f16 = 0.05 * ((k as f32) / 64.0).max(1.0);
            run_2d_f16_case(
                f16_dev,
                &a_h,
                &a_l,
                &b_h,
                &b_l,
                &c_l,
                m * n,
                tol_f16,
                &format!("contig_{m}x{k}x{n}"),
            );
        }

        // Also test transposed B (`strides = [1, K]`) on a representative subset
        // including unaligned K and % 4 == 0 K (`Vec4Transposed` vs `Scalar`).
        if (5..=384).contains(&m) && n <= 128 && k <= 128 {
            let b_t_l = Layout::try_new([k, n], [1, k as isize], 0).expect("b_t");
            run_2d_f32_case(
                &device,
                &a_h,
                &a_l,
                &b_h,
                &b_t_l,
                &c_l,
                m * n,
                tol_f32,
                &format!("rhs_T_{m}x{k}x{n}"),
            );
            if let Some(ref f16_dev) = f16_device {
                let tol_f16 = 0.05 * ((k as f32) / 64.0).max(1.0);
                run_2d_f16_case(
                    f16_dev,
                    &a_h,
                    &a_l,
                    &b_h,
                    &b_t_l,
                    &c_l,
                    m * n,
                    tol_f16,
                    &format!("rhs_T_{m}x{k}x{n}"),
                );
            }
        }
    }

    // Non-unit strides + non-zero offsets + unaligned extra trailing buffer element.
    {
        let (m, k, n) = (65, 68, 67);
        let a_row_stride = k + 5;
        let b_row_stride = n + 3;
        let c_row_stride = n + 2;
        let a_off = 3;
        let b_off = 5;
        let c_off = 7;
        let a_len = a_off + m * a_row_stride + 1; // +1 unaligns physical byte size
        let b_len = b_off + k * b_row_stride + 1;
        let c_len = c_off + m * c_row_stride + 1;
        let a_l = Layout::try_new([m, k], [a_row_stride as isize, 1], a_off).expect("a");
        let b_l = Layout::try_new([k, n], [b_row_stride as isize, 1], b_off).expect("b");
        let c_l = Layout::try_new([m, n], [c_row_stride as isize, 1], c_off).expect("c");
        let a_h = fill_pattern(a_len, 3);
        let b_h = fill_pattern(b_len, 4);
        run_2d_f32_case(
            &device,
            &a_h,
            &a_l,
            &b_h,
            &b_l,
            &c_l,
            c_len,
            1e-3,
            "strided_offsets_unaligned",
        );
        if let Some(ref f16_dev) = f16_device {
            run_2d_f16_case(
                f16_dev,
                &a_h,
                &a_l,
                &b_h,
                &b_l,
                &c_l,
                c_len,
                0.08,
                "strided_offsets_unaligned",
            );
        }
    }

    // Negative stride fallback (row-reversed lhs).
    {
        let (m, k, n) = (17, 20, 19);
        let a_h = fill_pattern(m * k + 10, 5);
        let b_h = fill_pattern(k * n, 6);
        let a_l = Layout::try_new([m, k], [-(k as isize), 1], 5 + (m - 1) * k).expect("neg a");
        let b_l = Layout::c_contiguous([k, n]).expect("b");
        let c_l = Layout::c_contiguous([m, n]).expect("c");
        run_2d_f32_case(
            &device,
            &a_h,
            &a_l,
            &b_h,
            &b_l,
            &c_l,
            m * n,
            1e-4,
            "neg_stride_fallback",
        );
        if let Some(ref f16_dev) = f16_device {
            run_2d_f16_case(
                f16_dev,
                &a_h,
                &a_l,
                &b_h,
                &b_l,
                &c_l,
                m * n,
                0.05,
                "neg_stride_fallback",
            );
        }
    }
}

pub(super) fn tiled_batched_matmul_broadcast_offsets_and_f16() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let f16_device = acquire_f16_device();

    // Cases: (lhs_b, rhs_b, m, k, n, lhs_off, rhs_off, rhs_transposed)
    let cases = [
        (1, 3, 17, 64, 19, 0, 0, false), // 32x32 tile + lhs broadcast
        (3, 1, 65, 68, 67, 4, 8, true),  // 64x64 tile + rhs broadcast + Vec4Transposed + offsets
        (2, 2, 64, 64, 64, 0, 0, false), // aligned Vec4RowMajor both
    ];

    for &(ab, bb, m, k, n, ao, bo, rhs_t) in &cases {
        let batch = ab.max(bb);
        let a_l = Layout::try_new([ab, m, k], [(m * k) as isize, k as isize, 1], ao).expect("a 3d");
        let b_l = if rhs_t {
            Layout::try_new([bb, k, n], [(k * n) as isize, 1, k as isize], bo).expect("b 3d t")
        } else {
            Layout::try_new([bb, k, n], [(k * n) as isize, n as isize, 1], bo).expect("b 3d")
        };
        let c_l = Layout::c_contiguous([batch, m, n]).expect("c 3d");
        let a_h = fill_pattern(ao + ab * m * k + 1, 7);
        let b_h = fill_pattern(bo + bb * k * n + 1, 8);
        let c_len = batch * m * n;

        let a_dev = device.upload(&a_h).expect("up a");
        let b_dev = device.upload(&b_h).expect("up b");
        let c_dev = device.alloc_zeroed::<f32>(c_len).expect("alloc c");
        batched_matmul_into(
            &device,
            StridedOperand {
                buffer: &a_dev,
                layout: &a_l,
            },
            StridedOperand {
                buffer: &b_dev,
                layout: &b_l,
            },
            StridedOperand {
                buffer: &c_dev,
                layout: &c_l,
            },
        )
        .expect("batched f32");
        let got = device.download_owned(&c_dev).expect("dl c");
        let exp = cpu_batched_matmul_3d(&a_h, &a_l, &b_h, &b_l, &c_l, c_len);
        for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
            assert!(
                (g - e).abs() <= 1e-3,
                "batched f32 mismatch at {i}: got {g}, exp {e}"
            );
        }

        if let Some(ref f16_dev) = f16_device {
            let a_f16: Vec<F16> = a_h.iter().copied().map(F16::from_f32).collect();
            let b_f16: Vec<F16> = b_h.iter().copied().map(F16::from_f32).collect();
            let a_q: Vec<f32> = a_f16.iter().copied().map(F16::to_f32).collect();
            let b_q: Vec<f32> = b_f16.iter().copied().map(F16::to_f32).collect();
            let a_dev16 = f16_dev.upload(&a_f16).expect("up a16");
            let b_dev16 = f16_dev.upload(&b_f16).expect("up b16");
            let c_dev16 = f16_dev.alloc_zeroed::<F16>(c_len).expect("alloc c16");
            batched_matmul_into(
                f16_dev,
                StridedOperand {
                    buffer: &a_dev16,
                    layout: &a_l,
                },
                StridedOperand {
                    buffer: &b_dev16,
                    layout: &b_l,
                },
                StridedOperand {
                    buffer: &c_dev16,
                    layout: &c_l,
                },
            )
            .expect("batched f16");
            let got16 = f16_dev.download_owned(&c_dev16).expect("dl c16");
            let exp16 = cpu_batched_matmul_3d(&a_q, &a_l, &b_q, &b_l, &c_l, c_len);
            for (i, (&g, &e)) in got16.iter().zip(&exp16).enumerate() {
                let gf = g.to_f32();
                let ef = F16::from_f32(e).to_f32();
                assert!(
                    (gf - ef).abs() <= 0.08,
                    "batched f16 mismatch at {i}: got {gf}, exp {ef}"
                );
            }
        }
    }

    // Negative batch stride fallback in batched_matmul_into.
    {
        let (batch, m, k, n) = (2, 16, 16, 16);
        let a_l = Layout::try_new([batch, m, k], [-((m * k) as isize), k as isize, 1], m * k)
            .expect("neg batch");
        let b_l = Layout::c_contiguous([batch, k, n]).expect("b");
        let c_l = Layout::c_contiguous([batch, m, n]).expect("c");
        let a_h = fill_pattern(batch * m * k, 9);
        let b_h = fill_pattern(batch * k * n, 10);
        let a_dev = device.upload(&a_h).expect("up a");
        let b_dev = device.upload(&b_h).expect("up b");
        let c_dev = device.alloc_zeroed::<f32>(batch * m * n).expect("alloc c");
        batched_matmul_into(
            &device,
            StridedOperand {
                buffer: &a_dev,
                layout: &a_l,
            },
            StridedOperand {
                buffer: &b_dev,
                layout: &b_l,
            },
            StridedOperand {
                buffer: &c_dev,
                layout: &c_l,
            },
        )
        .expect("neg batch f32");
        let got = device.download_owned(&c_dev).expect("dl");
        let exp = cpu_batched_matmul_3d(&a_h, &a_l, &b_h, &b_l, &c_l, batch * m * n);
        for (i, (&g, &e)) in got.iter().zip(&exp).enumerate() {
            assert!(
                (g - e).abs() <= 1e-4,
                "neg batch mismatch at {i}: {g} vs {e}"
            );
        }
    }
}

pub(super) fn matmul_rejects_missing_f16_and_grid_limits() {
    // 1. Default device without ShaderF16 requested -> Unsupported for F16 matmul & batched_matmul.
    let Ok(no_f16) = WgpuDevice::try_default("hephaestus-no-f16-matmul") else {
        return;
    };
    if !no_f16.supports_device_feature(DeviceFeature::ShaderF16) {
        let a = no_f16.upload(&[F16::ONE; 64]).expect("a");
        let b = no_f16.upload(&[F16::ONE; 64]).expect("b");
        let c = no_f16.alloc_zeroed::<F16>(64).expect("c");
        let l2 = Layout::c_contiguous([8, 8]).expect("l2");
        let err = matmul_into(
            &no_f16,
            StridedOperand {
                buffer: &a,
                layout: &l2,
            },
            StridedOperand {
                buffer: &b,
                layout: &l2,
            },
            StridedOperand {
                buffer: &c,
                layout: &l2,
            },
        )
        .expect_err("F16 matmul without ShaderF16 must reject");
        assert!(
            matches!(err, HephaestusError::Unsupported { .. }),
            "{err:?}"
        );

        let l3 = Layout::c_contiguous([2, 4, 8]).expect("l3");
        let r3 = Layout::c_contiguous([2, 8, 4]).expect("r3");
        let o3 = Layout::c_contiguous([2, 4, 4]).expect("o3");
        let err3 = batched_matmul_into(
            &no_f16,
            StridedOperand {
                buffer: &a,
                layout: &l3,
            },
            StridedOperand {
                buffer: &b,
                layout: &r3,
            },
            StridedOperand {
                buffer: &c,
                layout: &o3,
            },
        )
        .expect_err("F16 batched matmul without ShaderF16 must reject");
        assert!(
            matches!(err3, HephaestusError::Unsupported { .. }),
            "{err3:?}"
        );
    }

    // 2. Grid limits in matmul_into (groups_y = 65536 > 65535) and batched_matmul_into (batch = 65536 > 65535).
    let rows = 65_535_usize * 64 + 1;
    let lhs_tiny = no_f16.upload(&[1.0_f32]).expect("lhs");
    let rhs_tiny = no_f16.upload(&[1.0_f32]).expect("rhs");
    let out_rows = no_f16.alloc_zeroed::<f32>(rows).expect("out");
    let lhs_l = Layout::try_new([rows, 1], [0, 1], 0).expect("lhs_l");
    let rhs_l = Layout::c_contiguous([1, 1]).expect("rhs_l");
    let out_l = Layout::c_contiguous([rows, 1]).expect("out_l");
    let grid_err = matmul_into(
        &no_f16,
        StridedOperand {
            buffer: &lhs_tiny,
            layout: &lhs_l,
        },
        StridedOperand {
            buffer: &rhs_tiny,
            layout: &rhs_l,
        },
        StridedOperand {
            buffer: &out_rows,
            layout: &out_l,
        },
    )
    .expect_err("matmul grid > 65535 must reject");
    assert!(
        matches!(grid_err, HephaestusError::DispatchFailed { .. }),
        "{grid_err:?}"
    );

    let batch_over = 65_536_usize;
    let out_batch = no_f16.alloc_zeroed::<f32>(batch_over).expect("out_batch");
    let lhs_3 = Layout::try_new([batch_over, 1, 1], [0, 1, 1], 0).expect("lhs3");
    let rhs_3 = Layout::try_new([batch_over, 1, 1], [0, 1, 1], 0).expect("rhs3");
    let out_3 = Layout::c_contiguous([batch_over, 1, 1]).expect("out3");
    let batch_err = batched_matmul_into(
        &no_f16,
        StridedOperand {
            buffer: &lhs_tiny,
            layout: &lhs_3,
        },
        StridedOperand {
            buffer: &rhs_tiny,
            layout: &rhs_3,
        },
        StridedOperand {
            buffer: &out_batch,
            layout: &out_3,
        },
    )
    .expect_err("batched matmul batch > 65535 must reject");
    assert!(
        matches!(batch_err, HephaestusError::DispatchFailed { .. }),
        "{batch_err:?}"
    );
}

pub(super) fn stateful_update_and_strided_bind_group_cache_hits() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    device.clear_transient_pools();
    device.drain_storage_pool();
    assert_eq!(device.bind_group_cache_stats().entries, 0);

    let n = 32_usize;
    let full_layout = Layout::c_contiguous([n]).expect("full");
    let sub_layout_a = Layout::try_new([16], [1], 0).expect("sub a");
    let sub_layout_b = Layout::try_new([16], [1], 8).expect("sub b");

    let param_sgd = device.upload(&vec![2.0_f32; n]).expect("param sgd");
    let grad_sgd = device.upload(&vec![0.5_f32; n]).expect("grad sgd");
    let vel_sgd = device.upload(&vec![1.0_f32; n]).expect("vel sgd");

    let param_adam = device.upload(&vec![3.0_f32; n]).expect("param adam");
    let grad_adam = device.upload(&vec![0.25_f32; n]).expect("grad adam");
    let m_adam = device.upload(&vec![0.0_f32; n]).expect("m adam");
    let v_adam = device.upload(&vec![0.0_f32; n]).expect("v adam");

    let s_a = device
        .upload(&(0..n).map(|i| i as f32).collect::<Vec<_>>())
        .expect("s_a");
    let s_b = device
        .upload(&(0..n).map(|i| 10.0 + i as f32).collect::<Vec<_>>())
        .expect("s_b");
    let s_out = device.alloc_zeroed::<f32>(n).expect("s_out");

    let mut hits_after_first = 0_u64;
    let mut hits_after_second = 0_u64;

    device
        .with_batch(|_| {
            // 1. StatefulUpdate1 (SGD: 5-binding dynamic bind group)
            let sgd_states = [StridedView::new(&vel_sgd, &full_layout)];
            WgpuStatefulUpdateOps.stateful_update::<Sgd, f32, 1>(
                &device,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&param_sgd, &full_layout),
                    gradient: StridedView::new(&grad_sgd, &full_layout),
                    states: &sgd_states,
                },
                SgdParameters::new(0.1, 0.9)?,
            )?;

            // 2. StatefulUpdate2 (Adam & AdamW: 6-binding dynamic bind group)
            let adam_states = [
                StridedView::new(&m_adam, &full_layout),
                StridedView::new(&v_adam, &full_layout),
            ];
            WgpuStatefulUpdateOps.stateful_update::<Adam, f32, 1>(
                &device,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&param_adam, &full_layout),
                    gradient: StridedView::new(&grad_adam, &full_layout),
                    states: &adam_states,
                },
                AdamParameters::new(0.01, 0.9, 0.999, 1e-8, 1)?,
            )?;

            // 3. Strided binary, unary, scalar
            binary_elementwise_strided_into::<AddOp, f32, 1>(
                &device,
                StridedOperand {
                    buffer: &s_a,
                    layout: &sub_layout_a,
                },
                StridedOperand {
                    buffer: &s_b,
                    layout: &sub_layout_a,
                },
                StridedOperand {
                    buffer: &s_out,
                    layout: &sub_layout_a,
                },
                BlockWidth::DEFAULT,
            )?;
            unary_elementwise_strided_into::<NegOp, f32, 1>(
                &device,
                StridedOperand {
                    buffer: &s_a,
                    layout: &sub_layout_a,
                },
                StridedOperand {
                    buffer: &s_out,
                    layout: &sub_layout_a,
                },
                BlockWidth::DEFAULT,
            )?;
            scalar_elementwise_strided_into::<MulOp, f32, 1>(
                &device,
                StridedOperand {
                    buffer: &s_a,
                    layout: &sub_layout_a,
                },
                3.0,
                StridedOperand {
                    buffer: &s_out,
                    layout: &sub_layout_a,
                },
                BlockWidth::DEFAULT,
            )?;

            hits_after_first = device.bind_group_cache_stats().hits;

            // Second wave over SAME buffers but DIFFERENT layouts/parameters -> MUST hit cache!
            let sgd_states2 = [StridedView::new(&vel_sgd, &sub_layout_b)];
            WgpuStatefulUpdateOps.stateful_update::<Sgd, f32, 1>(
                &device,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&param_sgd, &sub_layout_b),
                    gradient: StridedView::new(&grad_sgd, &sub_layout_b),
                    states: &sgd_states2,
                },
                SgdParameters::new(0.2, 0.5)?,
            )?;

            let adam_states2 = [
                StridedView::new(&m_adam, &sub_layout_b),
                StridedView::new(&v_adam, &sub_layout_b),
            ];
            WgpuStatefulUpdateOps.stateful_update::<AdamW, f32, 1>(
                &device,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&param_adam, &sub_layout_b),
                    gradient: StridedView::new(&grad_adam, &sub_layout_b),
                    states: &adam_states2,
                },
                AdamWParameters::new(0.01, 0.9, 0.999, 1e-8, 0.01, 2)?,
            )?;

            binary_elementwise_strided_into::<AddOp, f32, 1>(
                &device,
                StridedOperand {
                    buffer: &s_a,
                    layout: &sub_layout_b,
                },
                StridedOperand {
                    buffer: &s_b,
                    layout: &sub_layout_b,
                },
                StridedOperand {
                    buffer: &s_out,
                    layout: &sub_layout_b,
                },
                BlockWidth::DEFAULT,
            )?;
            unary_elementwise_strided_into::<NegOp, f32, 1>(
                &device,
                StridedOperand {
                    buffer: &s_a,
                    layout: &sub_layout_b,
                },
                StridedOperand {
                    buffer: &s_out,
                    layout: &sub_layout_b,
                },
                BlockWidth::DEFAULT,
            )?;
            scalar_elementwise_strided_into::<MulOp, f32, 1>(
                &device,
                StridedOperand {
                    buffer: &s_a,
                    layout: &sub_layout_b,
                },
                5.0,
                StridedOperand {
                    buffer: &s_out,
                    layout: &sub_layout_b,
                },
                BlockWidth::DEFAULT,
            )?;

            hits_after_second = device.bind_group_cache_stats().hits;
            Ok(())
        })
        .expect("batched stateful_update + strided");

    // All 5 second-wave dispatches (Sgd, AdamW reusing StatefulUpdate2 layout on same buffers,
    // strided binary, strided unary, strided scalar) must produce >= 5 cache hits.
    assert!(
        hits_after_second >= hits_after_first + 5,
        "expected >= 5 dynamic BindGroupCache hits across stateful_update + strided, got before={hits_after_first} after={hits_after_second}"
    );

    let out_host = device.download_owned(&s_out).expect("dl out");
    for (i, &val) in out_host.iter().enumerate().take(8) {
        assert_eq!(val, (i as f32) * 3.0);
    }
    for (i, &val) in out_host.iter().enumerate().take(24).skip(8) {
        assert_eq!(val, (i as f32) * 5.0);
    }
}
