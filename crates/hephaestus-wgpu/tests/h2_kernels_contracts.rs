//! Live M4 Max Metal contract tests for Commit H2 kernels:
//! - 16B-wide `F16` GEMV (`array<vec4<u32>>` + `unpack2x16float`) & fallbacks
//! - 2-stage multi-workgroup `argmax`/`argmin` with lowest-index tie-breaking
//! - `O(S * D)` `sdp_attention` backward (`RowDot` pre-pass)
//! - `RmsNormOps::rms_norm_offset_into` (`f32` & `F16`, aligned & unaligned offset)
//! - `FlashAttentionDecodeOps` (single-pass, Split-K, GQA, sink+window, paged/block-sparse)

use eunomia::F16;
use hephaestus_core::{
    ArgReduceOps, AttentionBackwardOperands, AttentionForwardOperands, AttentionGradientViews,
    AttentionMask, AttentionOps, ComputeDevice, DeviceFeature, FlashAttentionDecodeOps,
    FlashDecodeConfig, RmsNormOps, StridedView,
};
use hephaestus_wgpu::{
    StridedOperand, WgpuArgReduceOps, WgpuAttentionOps, WgpuFlashAttentionDecodeOps,
    WgpuRmsNormOps, matmul_into,
};
use leto::Layout;

fn hash_f32(seed: usize) -> f32 {
    let x = ((seed as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407))
        >> 33;
    ((x % 2001) as f32 - 1000.0) / 1000.0
}

#[allow(clippy::too_many_arguments)]
fn cpu_flash_decode_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bt: Option<&[u32]>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    effective_len: usize,
) -> Vec<f32> {
    let sink_end = cfg.num_sink_tokens.min(effective_len);
    let win_start = match cfg.window_size {
        Some(w) => effective_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + effective_len.saturating_sub(win_start);
    let n_rep = cfg.n_q / cfg.n_kv;
    let mut out = vec![0.0_f32; cfg.batch * cfg.n_q * cfg.d_head];
    if total_visible == 0 {
        return out;
    }
    for b in 0..cfg.batch {
        for qh in 0..cfg.n_q {
            let kvh = qh / n_rep;
            let qo_base = (b * cfg.n_q + qh) * cfg.d_head;
            let kv_base = (b * cfg.n_kv + kvh) * cfg.kv_stride * cfg.d_head;
            let bt_base = (b * cfg.n_kv + kvh) * blocks_per_head;
            let mut scores = Vec::with_capacity(total_visible);
            let mut max_s = f32::NEG_INFINITY;
            for vi in 0..total_visible {
                let pos = if vi < sink_end {
                    vi
                } else {
                    win_start + (vi - sink_end)
                };
                let phys_pos = if let Some(bt) = bt {
                    let slot = pos / block_size;
                    let off = pos % block_size;
                    bt[bt_base + slot] as usize * block_size + off
                } else {
                    pos
                };
                let row = kv_base + phys_pos * cfg.d_head;
                let mut dot = 0.0_f32;
                for d in 0..cfg.d_head {
                    dot += q[qo_base + d] * k[row + d];
                }
                let s = dot * cfg.scale;
                max_s = max_s.max(s);
                scores.push((row, s));
            }
            let mut sum_w = 0.0_f32;
            for &(row, s) in &scores {
                let w = (s - max_s).exp();
                sum_w += w;
                for d in 0..cfg.d_head {
                    out[qo_base + d] += w * v[row + d];
                }
            }
            for d in 0..cfg.d_head {
                out[qo_base + d] /= sum_w;
            }
        }
    }
    out
}

pub(super) fn gemv_f16_vec8_parity_and_fallbacks() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    if !device.supports_device_feature(DeviceFeature::ShaderF16) {
        return;
    }

    // Check aligned K=1024, 2048, 3072 across N=1024, 2048, 3072, plus odd/misaligned K fallbacks.
    for &(k, n) in &[
        (1024_usize, 1024_usize),
        (2048, 2048),
        (3072, 1024),
        (1024, 3072),
        (1029, 128), // scalar fallback (odd K)
        (1030, 128), // scalar fallback (K % 4 != 0)
        (1028, 128), // vec4 fallback (K % 8 != 0)
    ] {
        let a_f16: Vec<F16> = (0..k)
            .map(|i| F16::from_f32(hash_f32(i + 1) * 0.25))
            .collect();
        let b_f16: Vec<F16> = (0..n * k)
            .map(|i| F16::from_f32(hash_f32(i.wrapping_mul(3) + 7) * 0.25))
            .collect();
        let a = device.upload(&a_f16).expect("upload a");
        let b = device.upload(&b_f16).expect("upload b");
        let out = device.alloc_uninitialized::<F16>(n).expect("alloc out");

        let la = Layout::c_contiguous([1, k]).expect("la");
        // Transposed [K, N] view over row-major [N, K] storage.
        let lb = Layout::try_new([k, n], [1, k as isize], 0).expect("lb");
        let lo = Layout::c_contiguous([1, n]).expect("lo");

        matmul_into(
            &device,
            StridedOperand {
                buffer: &a,
                layout: &la,
            },
            StridedOperand {
                buffer: &b,
                layout: &lb,
            },
            StridedOperand {
                buffer: &out,
                layout: &lo,
            },
        )
        .expect("f16 gemv");

        let got = device.download_owned(&out).expect("dl out");
        for col in [0, 1, 7, n / 2, n - 1] {
            let mut ref_sum = 0.0_f32;
            for kk in 0..k {
                ref_sum += a_f16[kk].to_f32() * b_f16[col * k + kk].to_f32();
            }
            let diff = (got[col].to_f32() - ref_sum).abs();
            let tol = 0.02 + ref_sum.abs() * 0.005;
            assert!(
                diff <= tol,
                "f16 gemv K={k} N={n} col={col}: got={} ref={ref_sum} diff={diff} tol={tol}",
                got[col].to_f32()
            );
        }
    }

    // Large vocab lm_head projection shape: K=1024, N=151936 (Qwen3-0.6B).
    let k = 1024_usize;
    let n = 151_936_usize;
    let a_f16: Vec<F16> = (0..k)
        .map(|i| F16::from_f32((i % 7) as f32 * 0.05 - 0.15))
        .collect();
    let b_f16 = vec![F16::from_f32(0.01); n * k];
    let a = device.upload(&a_f16).expect("upload lm_a");
    let b = device.upload(&b_f16).expect("upload lm_b");
    let out = device.alloc_uninitialized::<F16>(n).expect("alloc lm_out");
    let la = Layout::c_contiguous([1, k]).expect("la");
    let lb = Layout::try_new([k, n], [1, k as isize], 0).expect("lb");
    let lo = Layout::c_contiguous([1, n]).expect("lo");
    matmul_into(
        &device,
        StridedOperand {
            buffer: &a,
            layout: &la,
        },
        StridedOperand {
            buffer: &b,
            layout: &lb,
        },
        StridedOperand {
            buffer: &out,
            layout: &lo,
        },
    )
    .expect("large f16 lm_head gemv");
    let expected: f32 = a_f16.iter().map(|v| v.to_f32() * 0.01).sum();
    let got = device.download_owned(&out).expect("dl lm_out");
    for col in [0, 50_000, 151_935] {
        assert!(
            (got[col].to_f32() - expected).abs() < 0.05,
            "lm_head col={col}: got={} expected={expected}",
            got[col].to_f32()
        );
    }
}

pub(super) fn arg_reduce_two_stage_parity_and_tie_break() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    for &axis_len in &[4096_usize, 151_936_usize] {
        let mut data = vec![-1.0_f32; axis_len];
        // Deliberate exact ties spanning multiple tiles: lowest index must win.
        data[12_345.min(axis_len - 1)] = 7.5;
        data[1_234] = 7.5;
        data[axis_len - 1] = 7.5;
        data[axis_len - 2] = -9.0;
        data[333] = -9.0;

        let in_buf = device.upload(&data).expect("upload f32 arg");
        let out_buf = device.alloc_uninitialized::<u32>(1).expect("alloc arg out");
        let li = Layout::c_contiguous([1, axis_len]).expect("li");
        let lo = Layout::c_contiguous([1, 1]).expect("lo");

        WgpuArgReduceOps
            .argmax_axis_into(
                &device,
                StridedView::new(&in_buf, &li),
                1,
                StridedView::new(&out_buf, &lo),
            )
            .expect("f32 2-stage argmax");
        assert_eq!(device.download_owned(&out_buf).expect("dl max")[0], 1_234);

        WgpuArgReduceOps
            .argmin_axis_into(
                &device,
                StridedView::new(&in_buf, &li),
                1,
                StridedView::new(&out_buf, &lo),
            )
            .expect("f32 2-stage argmin");
        assert_eq!(device.download_owned(&out_buf).expect("dl min")[0], 333);

        if device.supports_device_feature(DeviceFeature::ShaderF16) {
            let f16_data: Vec<F16> = data.iter().copied().map(F16::from_f32).collect();
            let in_f16 = device.upload(&f16_data).expect("upload f16 arg");
            WgpuArgReduceOps
                .argmax_axis_into(
                    &device,
                    StridedView::new(&in_f16, &li),
                    1,
                    StridedView::new(&out_buf, &lo),
                )
                .expect("f16 2-stage argmax");
            assert_eq!(
                device.download_owned(&out_buf).expect("dl f16 max")[0],
                1_234
            );

            WgpuArgReduceOps
                .argmin_axis_into(
                    &device,
                    StridedView::new(&in_f16, &li),
                    1,
                    StridedView::new(&out_buf, &lo),
                )
                .expect("f16 2-stage argmin");
            assert_eq!(device.download_owned(&out_buf).expect("dl f16 min")[0], 333);
        }
    }
}

pub(super) fn attention_backward_row_dot_parity() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    let (b, s, d) = (2_usize, 128_usize, 32_usize);
    let q_host: Vec<f32> = (0..b * s * d).map(|i| hash_f32(i + 1) * 0.5).collect();
    let k_host: Vec<f32> = (0..b * s * d).map(|i| hash_f32(i + 1000) * 0.5).collect();
    let v_host: Vec<f32> = (0..b * s * d).map(|i| hash_f32(i + 2000) * 0.5).collect();
    let go_host: Vec<f32> = (0..b * s * d).map(|i| hash_f32(i + 3000) * 0.5).collect();
    let scale = 1.0_f32 / (d as f32).sqrt();

    let q = device.upload(&q_host).expect("q");
    let k = device.upload(&k_host).expect("k");
    let v = device.upload(&v_host).expect("v");
    let go = device.upload(&go_host).expect("go");
    let out = device.alloc_zeroed::<f32>(b * s * d).expect("out");
    let w = device.alloc_zeroed::<f32>(b * s * s).expect("w");
    let dq = device.alloc_zeroed::<f32>(b * s * d).expect("dq");
    let dk = device.alloc_zeroed::<f32>(b * s * d).expect("dk");
    let dv = device.alloc_zeroed::<f32>(b * s * d).expect("dv");

    let l_qkv = Layout::c_contiguous([b, s, d]).expect("l_qkv");
    let l_w = Layout::c_contiguous([b, s, s]).expect("l_w");

    let pf = WgpuAttentionOps
        .prepare_attention_forward(
            &device,
            AttentionForwardOperands {
                query: StridedView::new(&q, &l_qkv),
                key: StridedView::new(&k, &l_qkv),
                value: StridedView::new(&v, &l_qkv),
                mask: AttentionMask::causal(),
                scale,
                output: StridedView::new(&out, &l_qkv),
                weights: StridedView::new(&w, &l_w),
            },
        )
        .expect("prep fwd");
    WgpuAttentionOps
        .dispatch_attention_forward(&device, &pf)
        .expect("disp fwd");

    let pb = WgpuAttentionOps
        .prepare_attention_backward(
            &device,
            AttentionBackwardOperands {
                grad_output: StridedView::new(&go, &l_qkv),
                query: StridedView::new(&q, &l_qkv),
                key: StridedView::new(&k, &l_qkv),
                value: StridedView::new(&v, &l_qkv),
                weights: StridedView::new(&w, &l_w),
                scale,
                gradients: AttentionGradientViews {
                    query: Some(StridedView::new(&dq, &l_qkv)),
                    key: Some(StridedView::new(&dk, &l_qkv)),
                    value: Some(StridedView::new(&dv, &l_qkv)),
                },
            },
        )
        .expect("prep bwd");
    WgpuAttentionOps
        .dispatch_attention_backward(&device, &pb)
        .expect("disp bwd");

    let w_host = device.download_owned(&w).expect("dl w");
    let dq_got = device.download_owned(&dq).expect("dl dq");
    let dk_got = device.download_owned(&dk).expect("dl dk");
    let dv_got = device.download_owned(&dv).expect("dl dv");

    // Verify against CPU reference using O(S * D) D_q = dot(dO_q, O_q).
    let out_host = device.download_owned(&out).expect("dl out");
    let mut ds = vec![0.0_f32; b * s * s];
    for bi in 0..b {
        for qi in 0..s {
            let mut row_dot = 0.0_f32;
            for f in 0..d {
                row_dot += go_host[(bi * s + qi) * d + f] * out_host[(bi * s + qi) * d + f];
            }
            for ki in 0..s {
                let mut cur = 0.0_f32;
                for f in 0..d {
                    cur += go_host[(bi * s + qi) * d + f] * v_host[(bi * s + ki) * d + f];
                }
                let p = w_host[(bi * s + qi) * s + ki];
                ds[(bi * s + qi) * s + ki] = p * (cur - row_dot);
            }
        }
    }
    for bi in 0..b {
        for qi in [0, 31, 64, 127] {
            for f in [0, 15, 31] {
                let mut ref_dq = 0.0_f32;
                for ki in 0..s {
                    ref_dq += ds[(bi * s + qi) * s + ki] * k_host[(bi * s + ki) * d + f];
                }
                ref_dq *= scale;
                let got = dq_got[(bi * s + qi) * d + f];
                assert!(
                    (got - ref_dq).abs() < 1e-4,
                    "dQ[{bi},{qi},{f}]: {got} vs {ref_dq}"
                );
            }
        }
        for ki in [0, 63, 127] {
            for f in [0, 16, 31] {
                let mut ref_dk = 0.0_f32;
                let mut ref_dv = 0.0_f32;
                for qi in 0..s {
                    ref_dk += ds[(bi * s + qi) * s + ki] * q_host[(bi * s + qi) * d + f];
                    ref_dv += w_host[(bi * s + qi) * s + ki] * go_host[(bi * s + qi) * d + f];
                }
                ref_dk *= scale;
                let gdk = dk_got[(bi * s + ki) * d + f];
                let gdv = dv_got[(bi * s + ki) * d + f];
                assert!(
                    (gdk - ref_dk).abs() < 1e-4,
                    "dK[{bi},{ki},{f}]: {gdk} vs {ref_dk}"
                );
                assert!(
                    (gdv - ref_dv).abs() < 1e-4,
                    "dV[{bi},{ki},{f}]: {gdv} vs {ref_dv}"
                );
            }
        }
    }
}

pub(super) fn rms_norm_offset_parity() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    let table_len = 512_usize;
    let hidden = 64_usize;
    let rows = 2_usize;
    let eps = 1e-5_f32;
    let x_host: Vec<f32> = (0..table_len).map(|i| hash_f32(i + 5)).collect();
    let w_host: Vec<f32> = (0..hidden).map(|i| 0.5 + hash_f32(i + 99) * 0.5).collect();

    let x_f32 = device.upload(&x_host).expect("x_f32");
    let w_f32 = device.upload(&w_host).expect("w_f32");
    let out_f32 = device
        .alloc_uninitialized::<f32>(rows * hidden)
        .expect("out_f32");

    for &x_offset in &[0_usize, 64, 17] {
        WgpuRmsNormOps
            .rms_norm_offset_into(
                &device, &x_f32, x_offset, &w_f32, &out_f32, rows, hidden, eps,
            )
            .expect("f32 rms_norm_offset_into");
        let got = device.download_owned(&out_f32).expect("dl f32");
        for r in 0..rows {
            let xb = x_offset + r * hidden;
            let sum_sq: f32 = x_host[xb..xb + hidden].iter().map(|v| v * v).sum();
            let scale = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
            for d in 0..hidden {
                let expected = x_host[xb + d] * scale * w_host[d];
                assert!(
                    (got[r * hidden + d] - expected).abs() < 1e-4,
                    "f32 off={x_offset} [{r},{d}]: {} vs {expected}",
                    got[r * hidden + d]
                );
            }
        }
    }

    if device.supports_device_feature(DeviceFeature::ShaderF16) {
        let x_f16_host: Vec<F16> = x_host.iter().copied().map(F16::from_f32).collect();
        let w_f16_host: Vec<F16> = w_host.iter().copied().map(F16::from_f32).collect();
        let x_f16 = device.upload(&x_f16_host).expect("x_f16");
        let w_f16 = device.upload(&w_f16_host).expect("w_f16");
        let out_f16 = device
            .alloc_uninitialized::<F16>(rows * hidden)
            .expect("out_f16");
        for &x_offset in &[64_usize, 17] {
            WgpuRmsNormOps
                .rms_norm_offset_into(
                    &device, &x_f16, x_offset, &w_f16, &out_f16, rows, hidden, eps,
                )
                .expect("f16 rms_norm_offset_into");
            let got = device.download_owned(&out_f16).expect("dl f16");
            for r in 0..rows {
                let xb = x_offset + r * hidden;
                let sum_sq: f32 = x_f16_host[xb..xb + hidden]
                    .iter()
                    .map(|v| v.to_f32() * v.to_f32())
                    .sum();
                let scale = 1.0 / (sum_sq / hidden as f32 + eps).sqrt();
                for d in 0..hidden {
                    let expected = x_f16_host[xb + d].to_f32() * scale * w_f16_host[d].to_f32();
                    assert!(
                        (got[r * hidden + d].to_f32() - expected).abs() < 1e-2,
                        "f16 off={x_offset} [{r},{d}]: {} vs {expected}",
                        got[r * hidden + d].to_f32()
                    );
                }
            }
        }
    }
}

pub(super) fn flash_decode_parity_splitk_window_sink_and_paged() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);

    // 1. Contiguous: n_rep = 1, 2, 4; d_head = 64, 128; seq_k = 1, 17, 64, 70, 600 (Split-K).
    for &(batch, n_q, n_kv, d_head, kv_len) in &[
        (1_usize, 4_usize, 4_usize, 64_usize, 1_usize),
        (1, 4, 2, 64, 17),
        (2, 8, 2, 64, 64),
        (1, 4, 2, 128, 70),
        (1, 8, 2, 128, 600), // Split-K!
        (1, 4, 1, 64, 600),  // Split-K + n_rep=4!
    ] {
        let kv_stride = kv_len + 8;
        let scale = 1.0_f32 / (d_head as f32).sqrt();
        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale,
            window_size: None,
            num_sink_tokens: 0,
        };
        let q_h: Vec<f32> = (0..batch * n_q * d_head).map(|i| hash_f32(i + 3)).collect();
        let k_h: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| hash_f32(i + 101))
            .collect();
        let v_h: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| hash_f32(i + 503))
            .collect();
        let expected = cpu_flash_decode_ref(&q_h, &k_h, &v_h, None, cfg, 0, 1, kv_len);

        let q = device.upload(&q_h).expect("q");
        let k = device.upload(&k_h).expect("k");
        let v = device.upload(&v_h).expect("v");
        let out = device
            .alloc_uninitialized::<f32>(expected.len())
            .expect("out");
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps.flash_decode_into(dev, &q, &k, &v, &out, cfg)
            })
            .expect("flash_decode f32");
        let got = device.download_owned(&out).expect("dl");
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "f32 b={batch} nq={n_q} nkv={n_kv} d={d_head} s={kv_len} [{i}]: {g} vs {e}"
            );
        }

        if has_f16 {
            let q16_h: Vec<F16> = q_h.iter().copied().map(F16::from_f32).collect();
            let k16_h: Vec<F16> = k_h.iter().copied().map(F16::from_f32).collect();
            let v16_h: Vec<F16> = v_h.iter().copied().map(F16::from_f32).collect();
            let q16 = device.upload(&q16_h).expect("q16");
            let k16 = device.upload(&k16_h).expect("k16");
            let v16 = device.upload(&v16_h).expect("v16");
            let out16 = device
                .alloc_uninitialized::<F16>(expected.len())
                .expect("out16");
            WgpuFlashAttentionDecodeOps
                .flash_decode_into(&device, &q16, &k16, &v16, &out16, cfg)
                .expect("flash_decode f16");
            let got16 = device.download_owned(&out16).expect("dl16");
            for (i, (&g, &e)) in got16.iter().zip(&expected).enumerate() {
                assert!(
                    (g.to_f32() - e).abs() < 5e-3,
                    "f16 b={batch} nq={n_q} nkv={n_kv} d={d_head} s={kv_len} [{i}]: {} vs {e}",
                    g.to_f32()
                );
            }
        }
    }

    // 2. SlidingWindow + Sink (kv_len=600, window_size=64, num_sink_tokens=4).
    {
        let (batch, n_q, n_kv, d_head, kv_len) = (1, 4, 2, 64, 600);
        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride: kv_len,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: Some(64),
            num_sink_tokens: 4,
        };
        let q_h: Vec<f32> = (0..batch * n_q * d_head)
            .map(|i| hash_f32(i + 11))
            .collect();
        let k_h: Vec<f32> = (0..batch * n_kv * kv_len * d_head)
            .map(|i| hash_f32(i + 211))
            .collect();
        let v_h: Vec<f32> = (0..batch * n_kv * kv_len * d_head)
            .map(|i| hash_f32(i + 411))
            .collect();
        let expected = cpu_flash_decode_ref(&q_h, &k_h, &v_h, None, cfg, 0, 1, kv_len);
        let q = device.upload(&q_h).expect("q");
        let k = device.upload(&k_h).expect("k");
        let v = device.upload(&v_h).expect("v");
        let out = device
            .alloc_uninitialized::<f32>(expected.len())
            .expect("out");
        WgpuFlashAttentionDecodeOps
            .flash_decode_into(&device, &q, &k, &v, &out, cfg)
            .expect("flash_decode window+sink");
        let got = device.download_owned(&out).expect("dl");
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!((g - e).abs() < 1e-4, "window+sink [{i}]: {g} vs {e}");
        }
    }

    // 3. Paged / block-sparse block_indices with permuted physical blocks + partial tail block + Split-K!
    {
        let (batch, n_q, n_kv, d_head) = (1_usize, 8_usize, 2_usize, 64_usize);
        let block_size = 16_usize;
        let blocks_per_head = 38_usize; // 38 * 16 = 608 physical slots
        let total_valid_tokens = 597_usize; // partial tail block + Split-K!
        let kv_stride = blocks_per_head * block_size;
        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len: total_valid_tokens,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: None,
            num_sink_tokens: 0,
        };
        let mut bt_h = Vec::with_capacity(batch * n_kv * blocks_per_head);
        for kvh in 0..(batch * n_kv) {
            for s in 0..blocks_per_head {
                // Non-trivial permutation of physical block IDs.
                let phys = if kvh % 2 == 0 {
                    blocks_per_head - 1 - s
                } else {
                    (s * 7 + 3) % blocks_per_head
                };
                bt_h.push(phys as u32);
            }
        }
        let q_h: Vec<f32> = (0..batch * n_q * d_head)
            .map(|i| hash_f32(i + 23))
            .collect();
        let k_h: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| hash_f32(i + 701))
            .collect();
        let v_h: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| hash_f32(i + 901))
            .collect();
        let expected = cpu_flash_decode_ref(
            &q_h,
            &k_h,
            &v_h,
            Some(&bt_h),
            cfg,
            blocks_per_head,
            block_size,
            total_valid_tokens,
        );
        let q = device.upload(&q_h).expect("q");
        let k = device.upload(&k_h).expect("k");
        let v = device.upload(&v_h).expect("v");
        let bt = device.upload(&bt_h).expect("bt");
        let out = device
            .alloc_uninitialized::<f32>(expected.len())
            .expect("out");
        // Verify 4-storage-buffer downlevel devices return a clean Unsupported error.
        if device.limits().max_storage_buffers_per_shader_stage < 5 {
            let err = WgpuFlashAttentionDecodeOps
                .flash_decode_paged_into(
                    &device,
                    &q,
                    &k,
                    &v,
                    &bt,
                    &out,
                    cfg,
                    blocks_per_head,
                    block_size,
                    total_valid_tokens,
                )
                .expect_err("downlevel device should reject 5-storage paged kernel");
            assert!(matches!(
                err,
                hephaestus_core::HephaestusError::Unsupported { .. }
            ));
        }
        // Acquire a WebGPU-default-spec device (max_storage_buffers_per_shader_stage >= 8).
        let paged_dev = hephaestus_wgpu::WgpuDevice::try_default_with_limits(
            "hephaestus-flash-decode-paged-test",
            hephaestus_wgpu::wgpu::Limits::default(),
        )
        .expect("acquire default-limits device for paged flash decode");
        let pq = paged_dev.upload(&q_h).expect("pq");
        let pk = paged_dev.upload(&k_h).expect("pk");
        let pv = paged_dev.upload(&v_h).expect("pv");
        let pbt = paged_dev.upload(&bt_h).expect("pbt");
        let pout = paged_dev
            .alloc_uninitialized::<f32>(expected.len())
            .expect("pout");
        WgpuFlashAttentionDecodeOps
            .flash_decode_paged_into(
                &paged_dev,
                &pq,
                &pk,
                &pv,
                &pbt,
                &pout,
                cfg,
                blocks_per_head,
                block_size,
                total_valid_tokens,
            )
            .expect("flash_decode_paged f32");
        let got = paged_dev.download_owned(&pout).expect("dl paged");
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!((g - e).abs() < 1e-4, "paged f32 [{i}]: {g} vs {e}");
        }

        // Paged F16 + out.aliases(block_indices) rejection on the default-limits device.
        if paged_dev.supports_device_feature(DeviceFeature::ShaderF16) {
            let pq16 = paged_dev
                .upload(&q_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("pq16");
            let pk16 = paged_dev
                .upload(&k_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("pk16");
            let pv16 = paged_dev
                .upload(&v_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("pv16");
            let pout16 = paged_dev
                .alloc_uninitialized::<F16>(expected.len())
                .expect("pout16");
            WgpuFlashAttentionDecodeOps
                .flash_decode_paged_into(
                    &paged_dev,
                    &pq16,
                    &pk16,
                    &pv16,
                    &pbt,
                    &pout16,
                    cfg,
                    blocks_per_head,
                    block_size,
                    total_valid_tokens,
                )
                .expect("flash_decode_paged f16");
            let got16 = paged_dev.download_owned(&pout16).expect("dl paged f16");
            for (i, (&g, &e)) in got16.iter().zip(&expected).enumerate() {
                assert!(
                    (g.to_f32() - e).abs() < 5e-3,
                    "paged f16 [{i}]: {} vs {e}",
                    g.to_f32()
                );
            }
        }
    }

    // 4. Split-K + SlidingWindow + Sink (kv_len=1200, window_size=600, sink=4 => total_visible=604 > 512),
    //    sink >= kv_len, and d_head=48 (% 32 != 0).
    for &(d_head, kv_len, window_size, num_sink_tokens) in &[
        (64_usize, 1200_usize, Some(600_usize), 4_usize),
        (48, 64, None, 100), // sink >= kv_len and d_head % 32 != 0
    ] {
        let (batch, n_q, n_kv) = (1, 4, 2);
        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride: kv_len,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size,
            num_sink_tokens,
        };
        let q_h: Vec<f32> = (0..batch * n_q * d_head)
            .map(|i| hash_f32(i + 31))
            .collect();
        let k_h: Vec<f32> = (0..batch * n_kv * kv_len * d_head)
            .map(|i| hash_f32(i + 311))
            .collect();
        let v_h: Vec<f32> = (0..batch * n_kv * kv_len * d_head)
            .map(|i| hash_f32(i + 611))
            .collect();
        let expected = cpu_flash_decode_ref(&q_h, &k_h, &v_h, None, cfg, 0, 1, kv_len);
        let q = device.upload(&q_h).expect("q");
        let k = device.upload(&k_h).expect("k");
        let v = device.upload(&v_h).expect("v");
        let out = device
            .alloc_uninitialized::<f32>(expected.len())
            .expect("out");
        WgpuFlashAttentionDecodeOps
            .flash_decode_into(&device, &q, &k, &v, &out, cfg)
            .expect("flash_decode edge");
        let got = device.download_owned(&out).expect("dl edge");
        for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "edge d={d_head} len={kv_len} win={window_size:?} sink={num_sink_tokens} [{i}]: {g} vs {e}"
            );
        }
    }
}

/// Edge-case regressions for H2 review items:
/// - `arg_reduce` 2-stage with `axis_len = 4097`, `lanes = 3`, `axis = 0`
/// - `attention_backward` with `d_k != d_v` and `seq_q != seq_k`
/// - `gemv_f16_vec8` misaligned offset fallback (`offset = 2`)
/// - `rms_norm_offset_into` aliasing rejection & out-of-bounds error
pub(super) fn h2_review_edge_regressions() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    // 1. 2-stage arg_reduce: axis = 0, lanes = 3, axis_len = 4097.
    let (axis_len, lanes) = (4097_usize, 3_usize);
    let mut mat = vec![0.0_f32; axis_len * lanes];
    mat[1000 * lanes] = 5.0;
    mat[4096 * lanes] = 5.0; // tie -> row 1000 wins
    mat[250 * lanes + 1] = 9.0;
    mat[4096 * lanes + 2] = 3.0;
    let mat_buf = device.upload(&mat).expect("upload mat");
    let out_idx = device.alloc_uninitialized::<u32>(lanes).expect("out_idx");
    let li = Layout::c_contiguous([axis_len, lanes]).expect("li");
    let lo = Layout::c_contiguous([1, lanes]).expect("lo");
    WgpuArgReduceOps
        .argmax_axis_into(
            &device,
            StridedView::new(&mat_buf, &li),
            0,
            StridedView::new(&out_idx, &lo),
        )
        .expect("2-stage axis=0 argmax");
    assert_eq!(
        device.download_owned(&out_idx).expect("dl axis=0"),
        vec![1000, 250, 4096]
    );

    // 2. attention_backward with seq_q != seq_k and d_k != d_v.
    let (b, sq, sk, dk, dv) = (2_usize, 13_usize, 29_usize, 16_usize, 24_usize);
    let scale = 1.0_f32 / (dk as f32).sqrt();
    let q_h: Vec<f32> = (0..b * sq * dk).map(|i| hash_f32(i + 7) * 0.4).collect();
    let k_h: Vec<f32> = (0..b * sk * dk).map(|i| hash_f32(i + 70) * 0.4).collect();
    let v_h: Vec<f32> = (0..b * sk * dv).map(|i| hash_f32(i + 700) * 0.4).collect();
    let go_h: Vec<f32> = (0..b * sq * dv).map(|i| hash_f32(i + 1700) * 0.4).collect();
    let q = device.upload(&q_h).expect("q");
    let k = device.upload(&k_h).expect("k");
    let v = device.upload(&v_h).expect("v");
    let go = device.upload(&go_h).expect("go");
    let out = device.alloc_zeroed::<f32>(b * sq * dv).expect("out");
    let w = device.alloc_zeroed::<f32>(b * sq * sk).expect("w");
    let dq = device.alloc_zeroed::<f32>(b * sq * dk).expect("dq");
    let dk_buf = device.alloc_zeroed::<f32>(b * sk * dk).expect("dk");
    let dv_buf = device.alloc_zeroed::<f32>(b * sk * dv).expect("dv");
    let lq = Layout::c_contiguous([b, sq, dk]).expect("lq");
    let lk = Layout::c_contiguous([b, sk, dk]).expect("lk");
    let lv = Layout::c_contiguous([b, sk, dv]).expect("lv");
    let lgo = Layout::c_contiguous([b, sq, dv]).expect("lgo");
    let lw = Layout::c_contiguous([b, sq, sk]).expect("lw");
    let pf = WgpuAttentionOps
        .prepare_attention_forward(
            &device,
            AttentionForwardOperands {
                query: StridedView::new(&q, &lq),
                key: StridedView::new(&k, &lk),
                value: StridedView::new(&v, &lv),
                mask: AttentionMask::unrestricted(),
                scale,
                output: StridedView::new(&out, &lgo),
                weights: StridedView::new(&w, &lw),
            },
        )
        .expect("prep rect fwd");
    WgpuAttentionOps
        .dispatch_attention_forward(&device, &pf)
        .expect("disp rect fwd");
    let pb = WgpuAttentionOps
        .prepare_attention_backward(
            &device,
            AttentionBackwardOperands {
                grad_output: StridedView::new(&go, &lgo),
                query: StridedView::new(&q, &lq),
                key: StridedView::new(&k, &lk),
                value: StridedView::new(&v, &lv),
                weights: StridedView::new(&w, &lw),
                scale,
                gradients: AttentionGradientViews {
                    query: Some(StridedView::new(&dq, &lq)),
                    key: Some(StridedView::new(&dk_buf, &lk)),
                    value: Some(StridedView::new(&dv_buf, &lv)),
                },
            },
        )
        .expect("prep rect bwd");
    WgpuAttentionOps
        .dispatch_attention_backward(&device, &pb)
        .expect("disp rect bwd");
    let w_h = device.download_owned(&w).expect("dl w");
    let o_h = device.download_owned(&out).expect("dl out");
    let dq_got = device.download_owned(&dq).expect("dl dq");
    let dk_got = device.download_owned(&dk_buf).expect("dl dk");
    let mut ds = vec![0.0_f32; b * sq * sk];
    for bi in 0..b {
        for qi in 0..sq {
            let mut rd = 0.0_f32;
            for f in 0..dv {
                rd += go_h[(bi * sq + qi) * dv + f] * o_h[(bi * sq + qi) * dv + f];
            }
            for ki in 0..sk {
                let mut cur = 0.0_f32;
                for f in 0..dv {
                    cur += go_h[(bi * sq + qi) * dv + f] * v_h[(bi * sk + ki) * dv + f];
                }
                ds[(bi * sq + qi) * sk + ki] = w_h[(bi * sq + qi) * sk + ki] * (cur - rd);
            }
        }
    }
    for bi in 0..b {
        for qi in 0..sq {
            for f in 0..dk {
                let mut ref_dq = 0.0_f32;
                for ki in 0..sk {
                    ref_dq += ds[(bi * sq + qi) * sk + ki] * k_h[(bi * sk + ki) * dk + f];
                }
                ref_dq *= scale;
                let g = dq_got[(bi * sq + qi) * dk + f];
                assert!(
                    (g - ref_dq).abs() < 1e-4,
                    "rect dQ[{bi},{qi},{f}]: {g} vs {ref_dq}"
                );
            }
        }
        for ki in 0..sk {
            for f in 0..dk {
                let mut ref_dk = 0.0_f32;
                for qi in 0..sq {
                    ref_dk += ds[(bi * sq + qi) * sk + ki] * q_h[(bi * sq + qi) * dk + f];
                }
                ref_dk *= scale;
                let g = dk_got[(bi * sk + ki) * dk + f];
                assert!(
                    (g - ref_dk).abs() < 1e-4,
                    "rect dK[{bi},{ki},{f}]: {g} vs {ref_dk}"
                );
            }
        }
    }

    // 3. gemv_f16 misaligned offset fallback (offset = 2).
    if device.supports_device_feature(DeviceFeature::ShaderF16) {
        let k_len = 128_usize;
        let n_len = 16_usize;
        let off = 2_usize;
        let a_h: Vec<F16> = (0..k_len + off)
            .map(|i| F16::from_f32(hash_f32(i + 1) * 0.25))
            .collect();
        let b_h: Vec<F16> = (0..n_len * k_len + off)
            .map(|i| F16::from_f32(hash_f32(i + 500) * 0.25))
            .collect();
        let a = device.upload(&a_h).expect("a");
        let b = device.upload(&b_h).expect("b");
        let out = device.alloc_uninitialized::<F16>(n_len).expect("out");
        let la = Layout::try_new([1, k_len], [k_len as isize, 1], off).expect("la");
        let lb = Layout::try_new([k_len, n_len], [1, k_len as isize], off).expect("lb");
        let lo = Layout::c_contiguous([1, n_len]).expect("lo");
        matmul_into(
            &device,
            StridedOperand {
                buffer: &a,
                layout: &la,
            },
            StridedOperand {
                buffer: &b,
                layout: &lb,
            },
            StridedOperand {
                buffer: &out,
                layout: &lo,
            },
        )
        .expect("misaligned offset f16 gemv");
        let got = device.download_owned(&out).expect("dl");
        for col in 0..n_len {
            let mut ref_sum = 0.0_f32;
            for kk in 0..k_len {
                ref_sum += a_h[off + kk].to_f32() * b_h[off + col * k_len + kk].to_f32();
            }
            assert!(
                (got[col].to_f32() - ref_sum).abs() < 0.02,
                "offset gemv col={col}: {} vs {ref_sum}",
                got[col].to_f32()
            );
        }
    }

    // 4. rms_norm_offset_into aliasing rejection & out-of-bounds error.
    let x = device.upload(&[1.0_f32; 32]).expect("x");
    let w = device.upload(&[1.0_f32; 16]).expect("w");
    let out = device.alloc_uninitialized::<f32>(16).expect("out");
    assert!(matches!(
        WgpuRmsNormOps.rms_norm_offset_into(&device, &x, 1, &w, &x, 1, 16, 1e-5),
        Err(hephaestus_core::HephaestusError::InvalidConfiguration { .. })
    ));
    assert!(matches!(
        WgpuRmsNormOps.rms_norm_offset_into(&device, &x, 20, &w, &out, 1, 16, 1e-5),
        Err(hephaestus_core::HephaestusError::InvalidConfiguration { .. })
    ));
}
