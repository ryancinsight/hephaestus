//! Cycle 11 adversarial challenger regression tests for:
//! 1. 2D-tiled `matmul` & `batched_matmul` boundary, alignment, negative-stride,
//!    `lhs_batch = 1` broadcast, `f64` reference parity, and out-of-bounds poison sentinels.
//! 2. `scatter_add_into_unchecked`, `copy_strided_into`, and `binary_update_inplace_into`
//!    bit-exact poison preservation, transposed/negative strides, aliasing rejections,
//!    and combined duplicate + `padding_idx` + `[num_embeddings, u32::MAX]` OOB safety.
//! 3. Interleaved `PreparedElementwise`, `stateful_update` (`Sgd`, `Adam`, `AdamW`),
//!    `strided` (`binary`, `unary`, `scalar`), `copy_strided_into`, and
//!    `binary_update_inplace_into` lifecycle across `with_batch`, `flush_batch`, and
//!    `clear_bind_group_cache()`.

use super::device_features::device_with_optional_features;
use eunomia::F16;
use hephaestus_core::{
    Adam, AdamParameters, AdamW, AdamWParameters, AddOp, BlockWidth, ComputeDevice, DeviceFeature,
    ElementwiseOps, EmbeddingOps, HephaestusError, MulOp, NegOp, Sgd, SgdParameters,
    StatefulUpdateOperands, StatefulUpdateOps, StridedView, SubOp,
};
use hephaestus_wgpu::{
    PreparedElementwise, StridedOperand, WgpuDevice, WgpuElementwiseOps, WgpuEmbeddingOps,
    WgpuStatefulUpdateOps, batched_matmul_into, binary_elementwise_strided_into, matmul_into,
    scalar_elementwise_strided_into, unary_elementwise_strided_into,
};
use leto::Layout;

fn acquire_f16_device() -> Option<WgpuDevice> {
    let device =
        device_with_optional_features("hephaestus-challenger-f16", &[DeviceFeature::ShaderF16])?;
    if !device.supports_device_feature(DeviceFeature::ShaderF16) {
        return None;
    }
    Some(device)
}

fn fill_pattern(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 19 + seed * 37) % 31) as f32 - 15.0) * 0.0625)
        .collect()
}

fn poison_f32_vec(len: usize) -> Vec<f32> {
    let sentinels = [f32::from_bits(0xDEAD_BEEF), f32::NAN, -999.0_f32];
    (0..len).map(|i| sentinels[i % sentinels.len()]).collect()
}

fn poison_f16_vec(len: usize) -> Vec<F16> {
    let sentinels = [
        F16::from_bits(0x7E01), // signaling/payload NaN
        F16::from_bits(0xDEAD), // distinct negative NaN payload
        F16::from_f32(-999.0),
    ];
    (0..len).map(|i| sentinels[i % sentinels.len()]).collect()
}

fn cpu_matmul_2d_f64(
    a: &[f32],
    a_layout: &Layout<2>,
    b: &[f32],
    b_layout: &Layout<2>,
    out_layout: &Layout<2>,
) -> Vec<(usize, f64)> {
    let [m, k] = a_layout.shape();
    let [_, n] = b_layout.shape();
    let mut expected = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0_f64;
            for kk in 0..k {
                let ao = a_layout.offset_of([r, kk]).expect("a off");
                let bo = b_layout.offset_of([kk, c]).expect("b off");
                sum += f64::from(a[ao]) * f64::from(b[bo]);
            }
            let co = out_layout.offset_of([r, c]).expect("c off");
            expected.push((co, sum));
        }
    }
    expected
}

fn cpu_batched_matmul_3d_f64(
    a: &[f32],
    a_layout: &Layout<3>,
    b: &[f32],
    b_layout: &Layout<3>,
    out_layout: &Layout<3>,
) -> Vec<(usize, f64)> {
    let [batch, m, n] = out_layout.shape();
    let k = a_layout.shape()[2];
    let a_b1 = a_layout.shape()[0] == 1;
    let b_b1 = b_layout.shape()[0] == 1;
    let mut expected = Vec::with_capacity(batch * m * n);
    for bi in 0..batch {
        let abi = if a_b1 { 0 } else { bi };
        let bbi = if b_b1 { 0 } else { bi };
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0_f64;
                for kk in 0..k {
                    let ao = a_layout.offset_of([abi, r, kk]).expect("a off");
                    let bo = b_layout.offset_of([bbi, kk, c]).expect("b off");
                    sum += f64::from(a[ao]) * f64::from(b[bo]);
                }
                let co = out_layout.offset_of([bi, r, c]).expect("c off");
                expected.push((co, sum));
            }
        }
    }
    expected
}

#[expect(
    clippy::too_many_arguments,
    reason = "concise 2D matmul poison test helper"
)]
fn assert_2d_matmul_poisoned_f32(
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
    let poison = poison_f32_vec(out_alloc_len);
    let a_dev = device.upload(a_host).expect("upload a");
    let b_dev = device.upload(b_host).expect("upload b");
    let c_dev = device.upload(&poison).expect("upload poisoned c");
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

    let got = device.download_owned(&c_dev).expect("dl c");
    let expected = cpu_matmul_2d_f64(a_host, a_layout, b_host, b_layout, out_layout);
    let mut touched = vec![false; out_alloc_len];
    for (co, exp) in expected {
        touched[co] = true;
        let diff = (got[co] - exp as f32).abs();
        assert!(
            diff <= tol,
            "{tag} f32 mismatch at phys {co}: got {}, exp {}, diff {diff} > tol {tol}",
            got[co],
            exp
        );
    }
    for (idx, (&got_v, &poison_v)) in got.iter().zip(&poison).enumerate() {
        if !touched[idx] {
            assert_eq!(
                got_v.to_bits(),
                poison_v.to_bits(),
                "{tag} f32 poison corrupted outside target layout at index {idx}"
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "concise 2D F16 matmul poison test helper"
)]
fn assert_2d_matmul_poisoned_f16(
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
    let poison = poison_f16_vec(out_alloc_len);

    let a_dev = device.upload(&a_f16).expect("upload a f16");
    let b_dev = device.upload(&b_f16).expect("upload b f16");
    let c_dev = device.upload(&poison).expect("upload poisoned c f16");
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

    let got = device.download_owned(&c_dev).expect("dl c f16");
    let expected = cpu_matmul_2d_f64(&a_q, a_layout, &b_q, b_layout, out_layout);
    let mut touched = vec![false; out_alloc_len];
    for (co, exp) in expected {
        touched[co] = true;
        let exp_f16 = F16::from_f32(exp as f32).to_f32();
        let got_f = got[co].to_f32();
        let diff = (got_f - exp_f16).abs();
        assert!(
            diff <= tol,
            "{tag} F16 mismatch at phys {co}: got {got_f}, exp {exp_f16}, diff {diff} > tol {tol}"
        );
    }
    for (idx, (&got_v, &poison_v)) in got.iter().zip(&poison).enumerate() {
        if !touched[idx] {
            assert_eq!(
                got_v.to_bits(),
                poison_v.to_bits(),
                "{tag} F16 poison corrupted outside target layout at index {idx}"
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "concise 3D batched matmul poison test helper"
)]
fn assert_3d_batched_matmul_poisoned(
    f32_dev: &WgpuDevice,
    f16_dev: Option<&WgpuDevice>,
    a_host: &[f32],
    a_layout: &Layout<3>,
    b_host: &[f32],
    b_layout: &Layout<3>,
    out_layout: &Layout<3>,
    out_alloc_len: usize,
    tag: &str,
) {
    let poison32 = poison_f32_vec(out_alloc_len);
    let a_dev = f32_dev.upload(a_host).expect("upload a 3d");
    let b_dev = f32_dev.upload(b_host).expect("upload b 3d");
    let c_dev = f32_dev.upload(&poison32).expect("upload poison c 3d");
    batched_matmul_into(
        f32_dev,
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
    .unwrap_or_else(|e| panic!("f32 batched_matmul {tag} failed: {e}"));

    let got32 = f32_dev.download_owned(&c_dev).expect("dl c 3d");
    let exp32 = cpu_batched_matmul_3d_f64(a_host, a_layout, b_host, b_layout, out_layout);
    let mut touched = vec![false; out_alloc_len];
    for (co, exp) in exp32 {
        touched[co] = true;
        let diff = (got32[co] - exp as f32).abs();
        assert!(
            diff <= 1e-3,
            "{tag} f32 batched mismatch at phys {co}: got {}, exp {}, diff {diff}",
            got32[co],
            exp
        );
    }
    for (idx, (&gv, &pv)) in got32.iter().zip(&poison32).enumerate() {
        if !touched[idx] {
            assert_eq!(
                gv.to_bits(),
                pv.to_bits(),
                "{tag} f32 batched poison corrupted at {idx}"
            );
        }
    }

    if let Some(dev16) = f16_dev {
        let a_f16: Vec<F16> = a_host.iter().copied().map(F16::from_f32).collect();
        let b_f16: Vec<F16> = b_host.iter().copied().map(F16::from_f32).collect();
        let a_q: Vec<f32> = a_f16.iter().copied().map(F16::to_f32).collect();
        let b_q: Vec<f32> = b_f16.iter().copied().map(F16::to_f32).collect();
        let poison16 = poison_f16_vec(out_alloc_len);
        let a_dev16 = dev16.upload(&a_f16).expect("upload a16 3d");
        let b_dev16 = dev16.upload(&b_f16).expect("upload b16 3d");
        let c_dev16 = dev16.upload(&poison16).expect("upload poison c16 3d");
        batched_matmul_into(
            dev16,
            StridedOperand {
                buffer: &a_dev16,
                layout: a_layout,
            },
            StridedOperand {
                buffer: &b_dev16,
                layout: b_layout,
            },
            StridedOperand {
                buffer: &c_dev16,
                layout: out_layout,
            },
        )
        .unwrap_or_else(|e| panic!("F16 batched_matmul {tag} failed: {e}"));

        let got16 = dev16.download_owned(&c_dev16).expect("dl c16 3d");
        let exp16 = cpu_batched_matmul_3d_f64(&a_q, a_layout, &b_q, b_layout, out_layout);
        let mut touched16 = vec![false; out_alloc_len];
        for (co, exp) in exp16 {
            touched16[co] = true;
            let ef = F16::from_f32(exp as f32).to_f32();
            let gf = got16[co].to_f32();
            let diff = (gf - ef).abs();
            assert!(
                diff <= 0.08,
                "{tag} F16 batched mismatch at phys {co}: got {gf}, exp {ef}, diff {diff}"
            );
        }
        for (idx, (&gv, &pv)) in got16.iter().zip(&poison16).enumerate() {
            if !touched16[idx] {
                assert_eq!(
                    gv.to_bits(),
                    pv.to_bits(),
                    "{tag} F16 batched poison corrupted at {idx}"
                );
            }
        }
    }
}

pub(super) fn challenger_tiled_matmul_and_batched_boundary_poison() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let f16_device = acquire_f16_device();

    // 1. Prime/odd shapes crossing 32x32 and 64x64 tile boundaries:
    //    (5, 17, 13), (17, 65, 33), (33, 19, 65), (65, 64, 65)
    let odd_shapes: &[(usize, usize, usize)] =
        &[(5, 17, 13), (17, 65, 33), (33, 19, 65), (65, 64, 65)];
    for &(m, k, n) in odd_shapes {
        let a_row_stride = k + 4; // aligned when k % 4 == 0
        let b_row_stride = n + 3;
        let c_row_stride = n + 5;

        // Aligned +4 offsets vs unaligned +1 and +3 offsets with poisoned sub-buffers.
        for &(a_off, b_off, c_off, tag_suffix) in
            &[(4, 4, 4, "aligned4"), (1, 3, 1, "unaligned1_3")]
        {
            let a_len = a_off + m * a_row_stride + 2;
            let b_len = b_off + k * b_row_stride + 3;
            let c_len = c_off + m * c_row_stride + 7;
            let a_l =
                Layout::try_new([m, k], [a_row_stride as isize, 1], a_off).expect("a strided");
            let b_l =
                Layout::try_new([k, n], [b_row_stride as isize, 1], b_off).expect("b strided");
            let c_l =
                Layout::try_new([m, n], [c_row_stride as isize, 1], c_off).expect("c strided");
            let a_h = fill_pattern(a_len, m + a_off);
            let b_h = fill_pattern(b_len, n + b_off);
            let tag = format!("rm_{m}x{k}x{n}_{tag_suffix}");
            assert_2d_matmul_poisoned_f32(&device, &a_h, &a_l, &b_h, &b_l, &c_l, c_len, 1e-3, &tag);
            if let Some(ref f16_dev) = f16_device {
                assert_2d_matmul_poisoned_f16(
                    f16_dev, &a_h, &a_l, &b_h, &b_l, &c_l, c_len, 0.08, &tag,
                );
            }

            // Transposed B (`[1, k + pad]`), keeping aligned+4 when k % 4 == 0 (`Vec4Transposed`)
            let b_col_stride = k + if tag_suffix == "aligned4" { 4 } else { 3 };
            let b_t_len = b_off + n * b_col_stride + 1;
            let b_t_l =
                Layout::try_new([k, n], [1, b_col_stride as isize], b_off).expect("b_t strided");
            let b_t_h = fill_pattern(b_t_len, k + b_off + 11);
            let tag_t = format!("rhsT_{m}x{k}x{n}_{tag_suffix}");
            assert_2d_matmul_poisoned_f32(
                &device, &a_h, &a_l, &b_t_h, &b_t_l, &c_l, c_len, 1e-3, &tag_t,
            );
            if let Some(ref f16_dev) = f16_device {
                assert_2d_matmul_poisoned_f16(
                    f16_dev, &a_h, &a_l, &b_t_h, &b_t_l, &c_l, c_len, 0.08, &tag_t,
                );
            }
        }

        // Negative strides on rhs and out (plus non-zero offset & poison bounds)
        let a_h = fill_pattern(m * k + 5, m + 1);
        let b_row_pad = n + 2;
        let b_h = fill_pattern(k * b_row_pad + 6, n + 2);
        let c_row_pad = n + 3;
        let c_len = 4 + m * c_row_pad + 5;
        let a_l = Layout::try_new([m, k], [k as isize, 1], 2).expect("a neg test");
        let b_l = Layout::try_new([k, n], [-(b_row_pad as isize), 1], 3 + (k - 1) * b_row_pad)
            .expect("b neg row");
        let c_l = Layout::try_new([m, n], [-(c_row_pad as isize), 1], 4 + (m - 1) * c_row_pad)
            .expect("c neg row");
        let tag_neg = format!("neg_rhs_out_{m}x{k}x{n}");
        assert_2d_matmul_poisoned_f32(&device, &a_h, &a_l, &b_h, &b_l, &c_l, c_len, 1e-3, &tag_neg);
        if let Some(ref f16_dev) = f16_device {
            assert_2d_matmul_poisoned_f16(
                f16_dev, &a_h, &a_l, &b_h, &b_l, &c_l, c_len, 0.08, &tag_neg,
            );
        }
    }

    // 2. Exact buffer-size alignment boundary for (65, 64, 65) `Vec4RowMajor`/`Vec4Transposed`:
    //    exact multiple of 16 bytes vs +1 trailing element (unaligns byte size -> Scalar fallback).
    {
        let (m, k, n) = (65, 64, 65);
        let a_l = Layout::try_new([m, k], [k as isize, 1], 4).expect("a exact4");
        let b_l = Layout::try_new([k, n], [1, k as isize], 4).expect("b exact4");
        let c_l = Layout::try_new([m, n], [(n + 3) as isize, 1], 4).expect("c exact4");
        let a_h_aligned = fill_pattern(4 + m * k, 41); // (4 + 65*64) % 4 == 0
        let b_h_aligned = fill_pattern(4 + n * k, 42); // (4 + 65*64) % 4 == 0
        let c_len = 4 + m * (n + 3) + 5;
        assert_2d_matmul_poisoned_f32(
            &device,
            &a_h_aligned,
            &a_l,
            &b_h_aligned,
            &b_l,
            &c_l,
            c_len,
            1e-3,
            "exact_vec4_aligned",
        );
        if let Some(ref f16_dev) = f16_device {
            assert_2d_matmul_poisoned_f16(
                f16_dev,
                &a_h_aligned,
                &a_l,
                &b_h_aligned,
                &b_l,
                &c_l,
                c_len,
                0.08,
                "exact_vec4_aligned",
            );
        }

        let a_h_unaligned = fill_pattern(4 + m * k + 1, 43);
        let b_h_unaligned = fill_pattern(4 + n * k + 1, 44);
        assert_2d_matmul_poisoned_f32(
            &device,
            &a_h_unaligned,
            &a_l,
            &b_h_unaligned,
            &b_l,
            &c_l,
            c_len,
            1e-3,
            "tail_unaligned_scalar_fallback",
        );
        if let Some(ref f16_dev) = f16_device {
            assert_2d_matmul_poisoned_f16(
                f16_dev,
                &a_h_unaligned,
                &a_l,
                &b_h_unaligned,
                &b_l,
                &c_l,
                c_len,
                0.08,
                "tail_unaligned_scalar_fallback",
            );
        }
    }

    // 3. `batched_matmul_into`: batch = 3 with lhs_batch = 1 broadcast (`lhs_batch_stride = 0`),
    //    aligned +4 vs unaligned +3 offsets, padded strides, transposed rhs, negative rhs_batch_stride,
    //    and poisoned gaps in `out`.
    for &(m, k, n) in odd_shapes {
        for &(a_off, b_off, c_off, rhs_t, tag_s) in &[
            (4, 4, 4, true, "bcast_aligned4_rhsT"),
            (1, 3, 3, false, "bcast_unaligned_rm"),
        ] {
            let batch = 3_usize;
            let a_row_stride = k + if a_off == 4 { 4 } else { 3 };
            let a_l =
                Layout::try_new([1, m, k], [0, a_row_stride as isize, 1], a_off).expect("a bcast");
            let b_mat_stride = if rhs_t {
                let col_s = k + if b_off == 4 { 4 } else { 3 };
                n * col_s + 4
            } else {
                let row_s = n + if b_off == 4 { 4 } else { 3 };
                k * row_s + 4
            };
            let b_l = if rhs_t {
                let col_s = k + if b_off == 4 { 4 } else { 3 };
                Layout::try_new(
                    [batch, k, n],
                    [b_mat_stride as isize, 1, col_s as isize],
                    b_off,
                )
                .expect("b 3d t")
            } else {
                let row_s = n + if b_off == 4 { 4 } else { 3 };
                Layout::try_new(
                    [batch, k, n],
                    [b_mat_stride as isize, row_s as isize, 1],
                    b_off,
                )
                .expect("b 3d rm")
            };
            let c_row_stride = n + 3;
            let c_batch_stride = m * c_row_stride + 5;
            let c_len = c_off + batch * c_batch_stride + 7;
            let c_l = Layout::try_new(
                [batch, m, n],
                [c_batch_stride as isize, c_row_stride as isize, 1],
                c_off,
            )
            .expect("c 3d");

            let a_h = fill_pattern(a_off + m * a_row_stride + 4, 71 + m);
            let b_h = fill_pattern(b_off + batch * b_mat_stride + 4, 79 + n);
            let tag = format!("batch3_lhs1_{m}x{k}x{n}_{tag_s}");
            assert_3d_batched_matmul_poisoned(
                &device,
                f16_device.as_ref(),
                &a_h,
                &a_l,
                &b_h,
                &b_l,
                &c_l,
                c_len,
                &tag,
            );
        }

        // Negative rhs_batch_stride with lhs_batch = 1 broadcast
        let batch = 3_usize;
        let a_l = Layout::try_new([1, m, k], [0, k as isize, 1], 1).expect("a bcast neg");
        let b_mat_stride = k * n + 2;
        let b_l = Layout::try_new(
            [batch, k, n],
            [-(b_mat_stride as isize), n as isize, 1],
            3 + (batch - 1) * b_mat_stride,
        )
        .expect("b neg batch");
        let c_row_stride = n + 2;
        let c_batch_stride = m * c_row_stride + 3;
        let c_len = 2 + batch * c_batch_stride + 4;
        let c_l = Layout::try_new(
            [batch, m, n],
            [c_batch_stride as isize, c_row_stride as isize, 1],
            2,
        )
        .expect("c 3d neg");
        let a_h = fill_pattern(1 + m * k + 1, 91 + m);
        let b_h = fill_pattern(3 + batch * b_mat_stride + 1, 97 + n);
        let tag = format!("batch3_lhs1_neg_rhs_bstride_{m}x{k}x{n}");
        assert_3d_batched_matmul_poisoned(
            &device,
            f16_device.as_ref(),
            &a_h,
            &a_l,
            &b_h,
            &b_l,
            &c_l,
            c_len,
            &tag,
        );
    }
}

pub(super) fn challenger_rmw_copy_strided_and_scatter_unchecked_poison() {
    let Some(device) = acquire_f16_device() else {
        return;
    };
    let ew_ops = WgpuElementwiseOps;
    let emb_ops = WgpuEmbeddingOps;
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);

    // 1. copy_strided_into: contiguous fast path with trailing poison (`0xDEAD_BEEF`, `NaN`, `-999.0`)
    {
        let poison = poison_f32_vec(12);
        let dst = device.upload(&poison).expect("dst poison");
        let src = device
            .upload(&[1.25_f32, -2.5, 3.75, -4.0, 5.5, 6.25])
            .expect("src");
        let l = Layout::c_contiguous([2, 3]).expect("2x3");
        ew_ops
            .copy_strided_into(
                &device,
                StridedView::new(&src, &l),
                StridedView::new(&dst, &l),
            )
            .expect("f32 fast_contig copy_strided_into");
        let got = device.download_owned(&dst).expect("dl");
        assert_eq!(&got[..6], &[1.25, -2.5, 3.75, -4.0, 5.5, 6.25]);
        for i in 6..12 {
            assert_eq!(got[i].to_bits(), poison[i].to_bits(), "tail poison {i}");
        }

        if has_f16 {
            let poison16 = poison_f16_vec(12);
            let dst16 = device.upload(&poison16).expect("dst16 poison");
            let src16_vals: Vec<F16> = [1.25_f32, -2.5, 3.75, -4.0, 5.5, 6.25]
                .into_iter()
                .map(F16::from_f32)
                .collect();
            let src16 = device.upload(&src16_vals).expect("src16");
            ew_ops
                .copy_strided_into(
                    &device,
                    StridedView::new(&src16, &l),
                    StridedView::new(&dst16, &l),
                )
                .expect("f16 fast_contig copy_strided_into");
            let got16 = device.download_owned(&dst16).expect("dl16");
            for i in 0..6 {
                assert_eq!(got16[i].to_bits(), src16_vals[i].to_bits());
            }
            for i in 6..12 {
                assert_eq!(
                    got16[i].to_bits(),
                    poison16[i].to_bits(),
                    "f16 tail poison {i}"
                );
            }
        }
    }

    // 2. copy_strided_into & binary_update_inplace_into: transposed dst + transposed src/rhs +
    //    non-zero unaligned offsets + bit-exact poison outside dst.layout (f32 and F16).
    {
        let src_vals: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.5).collect();
        // Transposed [3, 2] at offset 3 with strides [1, 4]
        let src_l = Layout::try_new([3, 2], [1, 4], 3).expect("src transposed");
        // Transposed [3, 2] in dst at offset 1 with strides [1, 5] (writes 1,2,3 and 6,7,8)
        let dst_l = Layout::try_new([3, 2], [1, 5], 1).expect("dst transposed");
        let poison32 = poison_f32_vec(18);
        let src_buf = device.upload(&src_vals).expect("src_buf");
        let dst_buf = device.upload(&poison32).expect("dst_buf");

        ew_ops
            .copy_strided_into(
                &device,
                StridedView::new(&src_buf, &src_l),
                StridedView::new(&dst_buf, &dst_l),
            )
            .expect("f32 transposed copy_strided_into");

        let mut expected32 = poison32.clone();
        for r in 0..3 {
            for c in 0..2 {
                let so = src_l.offset_of([r, c]).expect("so");
                let doff = dst_l.offset_of([r, c]).expect("doff");
                expected32[doff] = src_vals[so];
            }
        }
        let got_copy = device.download_owned(&dst_buf).expect("dl copy");
        for (i, (&g, &e)) in got_copy.iter().zip(&expected32).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "f32 transposed copy mismatch/poison at {i}"
            );
        }

        // Now binary_update_inplace_into (MulOp, SubOp) on the SAME transposed dst_buf
        // with transposed + broadcast rhs `[1, 2]` at offset 2 with stride `[0, 3]`
        let rhs_vals = [99.0_f32, 99.0, 2.0, 0.0, 0.0, 4.0];
        let rhs_buf = device.upload(&rhs_vals).expect("rhs_buf");
        let rhs_l = Layout::try_new([1, 2], [0, 3], 2).expect("rhs broadcast strided");
        ew_ops
            .binary_update_inplace_into::<MulOp, 2>(
                &device,
                StridedView::new(&dst_buf, &dst_l),
                StridedView::new(&rhs_buf, &rhs_l),
            )
            .expect("f32 transposed binary_update_inplace_into MulOp");
        ew_ops
            .binary_update_inplace_into::<SubOp, 2>(
                &device,
                StridedView::new(&dst_buf, &dst_l),
                StridedView::new(&rhs_buf, &rhs_l),
            )
            .expect("f32 transposed binary_update_inplace_into SubOp");

        let rhs_bcast = rhs_l.broadcast([3, 2]).expect("bcast");
        for r in 0..3 {
            for c in 0..2 {
                let ro = rhs_bcast.offset_of([r, c]).expect("ro");
                let doff = dst_l.offset_of([r, c]).expect("doff");
                expected32[doff] = expected32[doff] * rhs_vals[ro] - rhs_vals[ro];
            }
        }
        let got_rmw = device.download_owned(&dst_buf).expect("dl rmw");
        for (i, (&g, &e)) in got_rmw.iter().zip(&expected32).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "f32 transposed rmw mismatch/poison at {i}"
            );
        }

        // Rejection of dst.aliases(src) and zero-stride dst leaves poisoned dst bit-exact untouched
        assert!(matches!(
            ew_ops.copy_strided_into(
                &device,
                StridedView::new(&dst_buf, &dst_l),
                StridedView::new(&dst_buf, &dst_l),
            ),
            Err(HephaestusError::DispatchFailed { .. })
        ));
        let zs = Layout::try_new([2, 3], [0, 1], 0).expect("zs");
        assert!(matches!(
            ew_ops.binary_update_inplace_into::<AddOp, 2>(
                &device,
                StridedView::new(&dst_buf, &zs),
                StridedView::new(&rhs_buf, &Layout::c_contiguous([2, 3]).expect("2x3")),
            ),
            Err(HephaestusError::DispatchFailed { .. })
        ));
        let after_err = device.download_owned(&dst_buf).expect("dl after err");
        for (i, (&g, &e)) in after_err.iter().zip(&expected32).enumerate() {
            assert_eq!(g.to_bits(), e.to_bits(), "mutated on rejected call at {i}");
        }

        // F16 transposed + offset + negative stride + poison preservation
        if has_f16 {
            let src16_vals: Vec<F16> = src_vals.iter().copied().map(F16::from_f32).collect();
            let poison16 = poison_f16_vec(18);
            let src16 = device.upload(&src16_vals).expect("src16");
            let dst16 = device.upload(&poison16).expect("dst16");
            // Negative stride on src: flipped rows
            let src_neg_l = Layout::try_new([3, 2], [-2, 1], 7).expect("src neg");
            ew_ops
                .copy_strided_into(
                    &device,
                    StridedView::new(&src16, &src_neg_l),
                    StridedView::new(&dst16, &dst_l),
                )
                .expect("f16 neg+transposed copy_strided_into");

            let rhs16_vals: Vec<F16> = rhs_vals.iter().copied().map(F16::from_f32).collect();
            let rhs16 = device.upload(&rhs16_vals).expect("rhs16");
            ew_ops
                .binary_update_inplace_into::<AddOp, 2>(
                    &device,
                    StridedView::new(&dst16, &dst_l),
                    StridedView::new(&rhs16, &rhs_l),
                )
                .expect("f16 transposed binary_update_inplace_into");

            let mut expected16 = poison16;
            for r in 0..3 {
                for c in 0..2 {
                    let so = src_neg_l.offset_of([r, c]).expect("so");
                    let ro = rhs_bcast.offset_of([r, c]).expect("ro");
                    let doff = dst_l.offset_of([r, c]).expect("doff");
                    let sum = F16::from_f32(src16_vals[so].to_f32() + rhs16_vals[ro].to_f32());
                    expected16[doff] = sum;
                }
            }
            let got16 = device.download_owned(&dst16).expect("dl16 rmw");
            for (i, (&g, &e)) in got16.iter().zip(&expected16).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "f16 transposed rmw mismatch/poison at {i}"
                );
            }
        }
    }

    // 3. scatter_add_into_unchecked: duplicate indices + padding_idx + [num_embeddings, u32::MAX]
    //    ALL in the same call, with poisoned untouched/padding rows (`f32` and `F16`).
    {
        let num_embeddings = 5_usize;
        let dim = 3_usize;
        let padding_idx = Some(1_usize);
        let init_table = vec![
            1.0_f32,
            2.0,
            3.0, // row 0 (updated)
            f32::from_bits(0xDEAD_BEEF),
            f32::NAN,
            -999.0, // row 1 (padding_idx = 1 -> must stay bit-exact poisoned!)
            0.5,
            1.5,
            2.5, // row 2 (updated)
            f32::NAN,
            f32::from_bits(0xDEAD_BEEF),
            -999.0, // row 3 (unreferenced -> must stay bit-exact poisoned!)
            10.0,
            20.0,
            30.0, // row 4 (updated)
        ];
        // Combined: duplicates (0, 2, 0, 2, 0), padding (1), and OOB [num_embeddings, u32::MAX]
        let indices_host = [
            0_u32,
            num_embeddings as u32,
            2,
            1,
            u32::MAX,
            0,
            4,
            2,
            1,
            0,
            u32::MAX,
        ];
        let grad_out_host: Vec<f32> = (0..indices_host.len() * dim)
            .map(|i| (i as f32 + 1.0) * 0.25)
            .collect();

        let tbl_dev = device.upload(&init_table).expect("upload tbl");
        let idx_dev = device.upload(&indices_host).expect("upload idx");
        let go_dev = device.upload(&grad_out_host).expect("upload go");

        device
            .with_batch(|dev| {
                emb_ops.scatter_add_into_unchecked(
                    dev,
                    &tbl_dev,
                    num_embeddings,
                    dim,
                    &idx_dev,
                    &go_dev,
                    padding_idx,
                )
            })
            .expect("scatter_add_into_unchecked combined duplicate + padding + u32::MAX OOB");

        let mut expected = init_table.clone();
        for (pos, &idx) in indices_host.iter().enumerate() {
            let iu = idx as usize;
            if iu < num_embeddings && Some(iu) != padding_idx {
                for d in 0..dim {
                    expected[iu * dim + d] += grad_out_host[pos * dim + d];
                }
            }
        }
        let got = device.download_owned(&tbl_dev).expect("dl tbl");
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "f32 combined scatter_add_into_unchecked mismatch/poison at {i}"
            );
        }

        if has_f16 {
            let init_f16: Vec<F16> = vec![
                F16::from_f32(1.0),
                F16::from_f32(2.0),
                F16::from_f32(3.0),
                F16::from_bits(0x7E01),
                F16::from_bits(0xDEAD),
                F16::from_f32(-999.0),
                F16::from_f32(0.5),
                F16::from_f32(1.5),
                F16::from_f32(2.5),
                F16::from_bits(0xDEAD),
                F16::from_bits(0x7E01),
                F16::from_f32(-999.0),
                F16::from_f32(10.0),
                F16::from_f32(20.0),
                F16::from_f32(30.0),
            ];
            let go_f16: Vec<F16> = grad_out_host.iter().copied().map(F16::from_f32).collect();
            let tbl16 = device.upload(&init_f16).expect("upload tbl16");
            let go16 = device.upload(&go_f16).expect("upload go16");

            emb_ops
                .scatter_add_into_unchecked(
                    &device,
                    &tbl16,
                    num_embeddings,
                    dim,
                    &idx_dev,
                    &go16,
                    padding_idx,
                )
                .expect("F16 scatter_add_into_unchecked combined");

            let mut exp16 = init_f16;
            for (pos, &idx) in indices_host.iter().enumerate() {
                let iu = idx as usize;
                if iu < num_embeddings && Some(iu) != padding_idx {
                    for d in 0..dim {
                        let slot = iu * dim + d;
                        exp16[slot] =
                            F16::from_f32(exp16[slot].to_f32() + go_f16[pos * dim + d].to_f32());
                    }
                }
            }
            let got16 = device.download_owned(&tbl16).expect("dl tbl16");
            for (i, (&g, &e)) in got16.iter().zip(&exp16).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "F16 combined scatter_add_into_unchecked mismatch/poison at {i}"
                );
            }
        }
    }
}

pub(super) fn challenger_cache_arena_bind_group_lifecycle_stress() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    device.clear_transient_pools();
    device.drain_storage_pool();
    assert_eq!(device.bind_group_cache_stats().entries, 0);

    let ew_ops = WgpuElementwiseOps;
    type Ew = WgpuElementwiseOps;
    type Dev = WgpuDevice;
    fn dispatch_b(dev: &Dev, p: &PreparedElementwise) -> hephaestus_core::Result<()> {
        <Ew as ElementwiseOps<Dev, f32>>::dispatch_binary::<2>(&WgpuElementwiseOps, dev, p)
    }
    fn dispatch_u(dev: &Dev, p: &PreparedElementwise) -> hephaestus_core::Result<()> {
        <Ew as ElementwiseOps<Dev, f32>>::dispatch_unary::<2>(&WgpuElementwiseOps, dev, p)
    }

    let l_2x4 = Layout::c_contiguous([2, 4]).expect("2x4");
    let l_4x2 = Layout::c_contiguous([4, 2]).expect("4x2");
    let l_sub_src = Layout::try_new([2, 2], [2, 1], 0).expect("sub src");
    let l_sub_dst = Layout::try_new([2, 2], [4, 1], 2).expect("sub dst"); // writes 2,3,6,7

    let a_vals = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let b_vals = [0.5_f32, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5];
    let a = device.upload(&a_vals).expect("a");
    let b = device.upload(&b_vals).expect("b");

    let prep_bin_out = device.alloc_zeroed::<f32>(8).expect("prep_bin_out");
    let prep_un_out = device.alloc_zeroed::<f32>(8).expect("prep_un_out");
    let strided_bin_out = device.alloc_zeroed::<f32>(8).expect("strided_bin_out");
    let strided_un_out = device.alloc_zeroed::<f32>(8).expect("strided_un_out");
    let strided_sc_out = device.alloc_zeroed::<f32>(8).expect("strided_sc_out");

    let poison_dst = poison_f32_vec(10);
    let copy_dst = device.upload(&poison_dst).expect("copy_dst");
    let rmw_dst = device.upload(&[10.0_f32; 10]).expect("rmw_dst");

    let sgd_p = device.upload(&[2.0_f32; 8]).expect("sgd_p");
    let sgd_g = device.upload(&[0.5_f32; 8]).expect("sgd_g");
    let sgd_v = device.upload(&[1.0_f32; 8]).expect("sgd_v");

    let adam_p = device.upload(&[3.0_f32; 8]).expect("adam_p");
    let adam_g = device.upload(&[0.25_f32; 8]).expect("adam_g");
    let adam_m = device.upload(&[0.0_f32; 8]).expect("adam_m");
    let adam_v = device.upload(&[0.0_f32; 8]).expect("adam_v");

    let adamw_p = device.upload(&[4.0_f32; 8]).expect("adamw_p");
    let adamw_g = device.upload(&[0.5_f32; 8]).expect("adamw_g");
    let adamw_m = device.upload(&[0.0_f32; 8]).expect("adamw_m");
    let adamw_v = device.upload(&[0.0_f32; 8]).expect("adamw_v");

    // Persistent PreparedElementwise surviving across with_batch, flush_batch, and BindGroupCache::clear()
    let persistent_prep_bin = ew_ops
        .prepare_binary_into::<AddOp, 2>(
            &device,
            StridedView::new(&a, &l_2x4),
            StridedView::new(&b, &l_2x4),
            StridedView::new(&prep_bin_out, &l_2x4),
        )
        .expect("persistent_prep_bin");
    let persistent_prep_un = ew_ops
        .prepare_unary_into::<NegOp, 2>(
            &device,
            StridedView::new(&a, &l_4x2),
            StridedView::new(&prep_un_out, &l_4x2),
        )
        .expect("persistent_prep_un");

    // CPU reference state for stateful updates
    let mut ref_sgd_p = [2.0_f32; 8];
    let mut ref_sgd_v = [1.0_f32; 8];
    let mut ref_adam_p = [3.0_f32; 8];
    let mut ref_adam_m = [0.0_f32; 8];
    let mut ref_adam_v = [0.0_f32; 8];
    let mut ref_adamw_p = [4.0_f32; 8];
    let mut ref_adamw_m = [0.0_f32; 8];
    let mut ref_adamw_v = [0.0_f32; 8];

    // Phase 1: Interleave inside `with_batch`, including early-dropped PreparedElementwise and
    // a mid-batch `flush_batch()`.
    device
        .with_batch(|dev| {
            for iter in 0..3 {
                dispatch_b(dev, &persistent_prep_bin)?;
                dispatch_u(dev, &persistent_prep_un)?;

                // Transient PreparedElementwise dropped immediately after dispatch inside batch
                let tmp_out = dev.alloc_zeroed::<f32>(8)?;
                let transient = ew_ops.prepare_binary_into::<MulOp, 2>(
                    dev,
                    StridedView::new(&a, &l_2x4),
                    StridedView::new(&b, &l_2x4),
                    StridedView::new(&tmp_out, &l_2x4),
                )?;
                dispatch_b(dev, &transient)?;
                drop(transient);

                let sgd_states = [StridedView::new(&sgd_v, &l_2x4)];
                WgpuStatefulUpdateOps.stateful_update::<Sgd, f32, 2>(
                    dev,
                    StatefulUpdateOperands {
                        parameter: StridedView::new(&sgd_p, &l_2x4),
                        gradient: StridedView::new(&sgd_g, &l_2x4),
                        states: &sgd_states,
                    },
                    SgdParameters::new(0.1, 0.9)?,
                )?;

                let adam_states = [
                    StridedView::new(&adam_m, &l_2x4),
                    StridedView::new(&adam_v, &l_2x4),
                ];
                WgpuStatefulUpdateOps.stateful_update::<Adam, f32, 2>(
                    dev,
                    StatefulUpdateOperands {
                        parameter: StridedView::new(&adam_p, &l_2x4),
                        gradient: StridedView::new(&adam_g, &l_2x4),
                        states: &adam_states,
                    },
                    AdamParameters::new(0.01, 0.9, 0.999, 1e-8, iter + 1)?,
                )?;

                let adamw_states = [
                    StridedView::new(&adamw_m, &l_2x4),
                    StridedView::new(&adamw_v, &l_2x4),
                ];
                WgpuStatefulUpdateOps.stateful_update::<AdamW, f32, 2>(
                    dev,
                    StatefulUpdateOperands {
                        parameter: StridedView::new(&adamw_p, &l_2x4),
                        gradient: StridedView::new(&adamw_g, &l_2x4),
                        states: &adamw_states,
                    },
                    AdamWParameters::new(0.01, 0.9, 0.999, 1e-8, 0.02, iter + 1)?,
                )?;

                binary_elementwise_strided_into::<AddOp, f32, 2>(
                    dev,
                    StridedOperand {
                        buffer: &a,
                        layout: &l_2x4,
                    },
                    StridedOperand {
                        buffer: &b,
                        layout: &l_2x4,
                    },
                    StridedOperand {
                        buffer: &strided_bin_out,
                        layout: &l_2x4,
                    },
                    BlockWidth::DEFAULT,
                )?;
                unary_elementwise_strided_into::<NegOp, f32, 2>(
                    dev,
                    StridedOperand {
                        buffer: &a,
                        layout: &l_4x2,
                    },
                    StridedOperand {
                        buffer: &strided_un_out,
                        layout: &l_4x2,
                    },
                    BlockWidth::DEFAULT,
                )?;
                scalar_elementwise_strided_into::<MulOp, f32, 2>(
                    dev,
                    StridedOperand {
                        buffer: &a,
                        layout: &l_2x4,
                    },
                    (iter + 2) as f32,
                    StridedOperand {
                        buffer: &strided_sc_out,
                        layout: &l_2x4,
                    },
                    BlockWidth::DEFAULT,
                )?;

                ew_ops.copy_strided_into(
                    dev,
                    StridedView::new(&a, &l_sub_src),
                    StridedView::new(&copy_dst, &l_sub_dst),
                )?;
                ew_ops.binary_update_inplace_into::<AddOp, 2>(
                    dev,
                    StridedView::new(&rmw_dst, &l_sub_dst),
                    StridedView::new(&b, &l_sub_src),
                )?;

                if iter == 1 {
                    dev.flush_batch()?;
                }
            }
            Ok(())
        })
        .expect("phase 1 interleaved batch");

    let stats_p1 = device.bind_group_cache_stats();
    assert!(
        stats_p1.hits > 0 && stats_p1.entries > 0,
        "expected BindGroupCache activity in Phase 1: {stats_p1:?}"
    );

    // Clear BindGroupCache between Phase 1 and Phase 2; persistent PreparedElementwise and
    // subsequent dynamic dispatches must both stay valid and uncorrupted.
    device.clear_bind_group_cache();
    assert_eq!(device.bind_group_cache_stats().entries, 0);

    // Phase 2: Re-run across `flush_batch` + `with_batch` with different shapes/scalars/steps
    device
        .with_batch(|dev| {
            dispatch_b(dev, &persistent_prep_bin)?;
            dispatch_u(dev, &persistent_prep_un)?;

            let sgd_states = [StridedView::new(&sgd_v, &l_4x2)];
            WgpuStatefulUpdateOps.stateful_update::<Sgd, f32, 2>(
                dev,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&sgd_p, &l_4x2),
                    gradient: StridedView::new(&sgd_g, &l_4x2),
                    states: &sgd_states,
                },
                SgdParameters::new(0.2, 0.5)?,
            )?;

            let adam_states = [
                StridedView::new(&adam_m, &l_4x2),
                StridedView::new(&adam_v, &l_4x2),
            ];
            WgpuStatefulUpdateOps.stateful_update::<Adam, f32, 2>(
                dev,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&adam_p, &l_4x2),
                    gradient: StridedView::new(&adam_g, &l_4x2),
                    states: &adam_states,
                },
                AdamParameters::new(0.02, 0.9, 0.999, 1e-8, 4)?,
            )?;

            let adamw_states = [
                StridedView::new(&adamw_m, &l_4x2),
                StridedView::new(&adamw_v, &l_4x2),
            ];
            WgpuStatefulUpdateOps.stateful_update::<AdamW, f32, 2>(
                dev,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&adamw_p, &l_4x2),
                    gradient: StridedView::new(&adamw_g, &l_4x2),
                    states: &adamw_states,
                },
                AdamWParameters::new(0.02, 0.9, 0.999, 1e-8, 0.05, 4)?,
            )?;

            dev.flush_batch()?;

            // Post-flush wave inside same with_batch -> must rebuild and hit BindGroupCache cleanly
            for wave in 0..2 {
                scalar_elementwise_strided_into::<MulOp, f32, 2>(
                    dev,
                    StridedOperand {
                        buffer: &a,
                        layout: &l_4x2,
                    },
                    if wave == 0 { 7.0 } else { 11.0 },
                    StridedOperand {
                        buffer: &strided_sc_out,
                        layout: &l_4x2,
                    },
                    BlockWidth::DEFAULT,
                )?;
                ew_ops.copy_strided_into(
                    dev,
                    StridedView::new(&b, &l_sub_src),
                    StridedView::new(&copy_dst, &l_sub_dst),
                )?;
                ew_ops.binary_update_inplace_into::<MulOp, 2>(
                    dev,
                    StridedView::new(&rmw_dst, &l_sub_dst),
                    StridedView::new(&a, &l_sub_src),
                )?;
            }
            Ok(())
        })
        .expect("phase 2 post-clear batch");

    let stats_p2 = device.bind_group_cache_stats();
    assert!(
        stats_p2.entries > 0 && stats_p2.hits > stats_p1.hits,
        "expected cache rebuild + hits after clear_bind_group_cache: p1={stats_p1:?} p2={stats_p2:?}"
    );

    // Compute exact CPU reference for SGD, Adam, AdamW across Phase 1 (3 steps) + Phase 2 (1 step)
    for step in 0..4_usize {
        let (lr, mom) = if step < 3 {
            (0.1_f32, 0.9_f32)
        } else {
            (0.2_f32, 0.5_f32)
        };
        for i in 0..8 {
            ref_sgd_v[i] = mom * ref_sgd_v[i] + 0.5_f32;
            ref_sgd_p[i] -= lr * ref_sgd_v[i];
        }
        let adam_lr = if step < 3 { 0.01_f32 } else { 0.02_f32 };
        let t = (step + 1) as i32;
        let bc1 = 1.0_f32 - 0.9_f32.powi(t);
        let bc2 = 1.0_f32 - 0.999_f32.powi(t);
        for i in 0..8 {
            ref_adam_m[i] = 0.9 * ref_adam_m[i] + 0.1 * 0.25;
            ref_adam_v[i] = 0.999 * ref_adam_v[i] + 0.001 * 0.25 * 0.25;
            let m_hat = ref_adam_m[i] / bc1;
            let v_hat = ref_adam_v[i] / bc2;
            ref_adam_p[i] -= adam_lr * m_hat / (v_hat.sqrt() + 1e-8);
        }
        let wd = if step < 3 { 0.02_f32 } else { 0.05_f32 };
        for i in 0..8 {
            ref_adamw_m[i] = 0.9 * ref_adamw_m[i] + 0.1 * 0.5;
            ref_adamw_v[i] = 0.999 * ref_adamw_v[i] + 0.001 * 0.5 * 0.5;
            let m_hat = ref_adamw_m[i] / bc1;
            let v_hat = ref_adamw_v[i] / bc2;
            ref_adamw_p[i] =
                ref_adamw_p[i] * (1.0 - adam_lr * wd) - adam_lr * m_hat / (v_hat.sqrt() + 1e-8);
        }
    }

    let got_prep_bin = device.download_owned(&prep_bin_out).expect("dl prep_bin");
    let got_prep_un = device.download_owned(&prep_un_out).expect("dl prep_un");
    let got_strided_bin = device
        .download_owned(&strided_bin_out)
        .expect("dl strided_bin");
    let got_strided_un = device
        .download_owned(&strided_un_out)
        .expect("dl strided_un");
    let got_strided_sc = device
        .download_owned(&strided_sc_out)
        .expect("dl strided_sc");
    for i in 0..8 {
        assert_eq!(got_prep_bin[i], a_vals[i] + b_vals[i]);
        assert_eq!(got_prep_un[i], -a_vals[i]);
        assert_eq!(got_strided_bin[i], a_vals[i] + b_vals[i]);
        assert_eq!(got_strided_un[i], -a_vals[i]);
        assert_eq!(got_strided_sc[i], a_vals[i] * 11.0);
    }

    let got_sgd_p = device.download_owned(&sgd_p).expect("dl sgd_p");
    let got_adam_p = device.download_owned(&adam_p).expect("dl adam_p");
    let got_adamw_p = device.download_owned(&adamw_p).expect("dl adamw_p");
    for i in 0..8 {
        assert!((got_sgd_p[i] - ref_sgd_p[i]).abs() <= 1e-5, "sgd_p[{i}]");
        assert!((got_adam_p[i] - ref_adam_p[i]).abs() <= 1e-5, "adam_p[{i}]");
        assert!(
            (got_adamw_p[i] - ref_adamw_p[i]).abs() <= 1e-5,
            "adamw_p[{i}]"
        );
    }

    // Verify copy_dst outside [2, 3, 6, 7] kept bit-exact poison & inside matches final wave (`b`)
    let got_copy_dst = device.download_owned(&copy_dst).expect("dl copy_dst");
    let mut exp_copy_dst = poison_dst;
    for r in 0..2 {
        for c in 0..2 {
            let so = l_sub_src.offset_of([r, c]).expect("so");
            let doff = l_sub_dst.offset_of([r, c]).expect("doff");
            exp_copy_dst[doff] = b_vals[so];
        }
    }
    for (i, (&g, &e)) in got_copy_dst.iter().zip(&exp_copy_dst).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "copy_dst[{i}]");
    }

    // Verify rmw_dst: 3 additions of b_vals[so] then 2 multiplications by a_vals[so],
    // while indices outside {2, 3, 6, 7} remain 10.0
    let got_rmw_dst = device.download_owned(&rmw_dst).expect("dl rmw_dst");
    let mut exp_rmw_dst = vec![10.0_f32; 10];
    for r in 0..2 {
        for c in 0..2 {
            let so = l_sub_src.offset_of([r, c]).expect("so");
            let doff = l_sub_dst.offset_of([r, c]).expect("doff");
            exp_rmw_dst[doff] = (10.0 + 3.0 * b_vals[so]) * a_vals[so] * a_vals[so];
        }
    }
    assert_eq!(got_rmw_dst, exp_rmw_dst);
}
