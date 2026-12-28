//! Contract tests for GPU `SparseRouterOps`, head-masked SparseMoH Flash-Decode,
//! indexed Q4/Q8 sparse MoE kernels, and head-masked Q4/Q8 matmul kernels.

use eunomia::F16;
use hephaestus_core::{
    ComputeDevice, DeviceFeature, FlashAttentionDecodeOps, FlashDecodeConfig,
    HeadMaskedFlashDecodeConfig, HephaestusError, MohHeadExpandConfig, QuantizedMatmulOps,
    SparseRouterConfig, SparseRouterOps, SparseRouterScoreKind, dequantize_q4_group64_f32,
    dequantize_q8_group64_f32, quantize_q4_group64_f32, quantize_q8_group64_f32,
};
use hephaestus_host::{HostDevice, HostFlashAttentionDecodeOps};
use hephaestus_wgpu::{
    WgpuDevice, WgpuFlashAttentionDecodeOps, WgpuQuantizedMatmulOps, WgpuSparseRouterOps,
};

fn gpu_device() -> Option<WgpuDevice> {
    WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
        "hephaestus-sparse-routing-test",
        hephaestus_core::DevicePreference::HighPerformance,
        &[DeviceFeature::Subgroups, DeviceFeature::ShaderF16],
        WgpuDevice::default_device_limits(),
    )
    .ok()
}

fn assert_close(got: &[f32], exp: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got={g} exp={e} diff={} tol={tol}",
            (g - e).abs()
        );
    }
}

fn f16_vec(src: &[f32]) -> Vec<F16> {
    src.iter().copied().map(F16::from_f32).collect()
}

fn f32_from_f16(src: &[F16]) -> Vec<f32> {
    src.iter().map(|v| v.to_f32()).collect()
}

fn pack_slab(parts: &[Vec<u32>]) -> Vec<u32> {
    let mut out = Vec::new();
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

fn ref_router(
    x: &[f32],
    pre_norm: &[f32],
    gate_w: &[f32],
    lb_bias: &[f32],
    cfg: SparseRouterConfig,
) -> (Vec<u32>, Vec<f32>) {
    let mut out_idx = vec![0_u32; cfg.rows * cfg.top_k];
    let mut out_w = vec![0.0_f32; cfg.rows * cfg.top_k];
    for row in 0..cfg.rows {
        let mut normed = vec![0.0_f64; cfg.hidden];
        if cfg.has_pre_norm {
            let mut sq = 0.0_f64;
            for c in 0..cfg.hidden {
                let v = f64::from(x[row * cfg.hidden + c]);
                sq += v * v;
            }
            let inv = 1.0 / (sq / cfg.hidden as f64 + f64::from(cfg.norm_eps)).sqrt();
            for c in 0..cfg.hidden {
                normed[c] = f64::from(x[row * cfg.hidden + c]) * inv * f64::from(pre_norm[c]);
            }
        } else {
            for c in 0..cfg.hidden {
                normed[c] = f64::from(x[row * cfg.hidden + c]);
            }
        }
        let mut logits = vec![0.0_f64; cfg.num_slots];
        let mut max_l = f64::NEG_INFINITY;
        for s in 0..cfg.num_slots {
            let mut acc = 0.0_f64;
            for c in 0..cfg.hidden {
                acc += normed[c] * f64::from(gate_w[s * cfg.hidden + c]);
            }
            if let Some(cap) = cfg.logit_softcap {
                let c64 = f64::from(cap);
                acc = c64 * (acc / c64).tanh();
            }
            logits[s] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }
        let probs: Vec<f64> = match cfg.score_kind {
            SparseRouterScoreKind::Softmax => {
                let ex: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                let sum: f64 = ex.iter().sum();
                ex.into_iter().map(|e| e / sum).collect()
            }
            SparseRouterScoreKind::Sigmoid => {
                logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect()
            }
        };
        let mut picked = vec![false; cfg.num_slots];
        let mut sum_sel = 0.0_f64;
        for ki in 0..cfg.top_k {
            let mut best_s = 0usize;
            let mut best_sc = f64::NEG_INFINITY;
            let mut found = false;
            for s in 0..cfg.num_slots {
                if picked[s] {
                    continue;
                }
                let sc = probs[s] + f64::from(lb_bias[s]);
                if !found || sc > best_sc {
                    best_sc = sc;
                    best_s = s;
                    found = true;
                }
            }
            picked[best_s] = true;
            out_idx[row * cfg.top_k + ki] = best_s as u32;
            out_w[row * cfg.top_k + ki] = probs[best_s] as f32;
            sum_sel += probs[best_s];
        }
        let inv = if cfg.norm_topk_prob && sum_sel > 0.0 {
            1.0 / sum_sel
        } else {
            1.0
        };
        for ki in 0..cfg.top_k {
            out_w[row * cfg.top_k + ki] =
                (f64::from(out_w[row * cfg.top_k + ki]) * inv * f64::from(cfg.routed_scale)) as f32;
        }
    }
    (out_idx, out_w)
}

fn ref_moh_expand(
    idx: &[u32],
    wt: &[f32],
    cfg: SparseRouterConfig,
    moh: MohHeadExpandConfig,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; cfg.rows * moh.n_heads];
    let n_rep = moh.n_heads / moh.n_kv_heads;
    for row in 0..cfg.rows {
        let base = row * moh.n_heads;
        if moh.route_by_kv_group {
            for g in 0..moh.num_shared_heads {
                for r in 0..n_rep {
                    out[base + g * n_rep + r] = moh.shared_weight_scale;
                }
            }
            for ki in 0..cfg.top_k {
                let g = moh.num_shared_heads + idx[row * cfg.top_k + ki] as usize;
                for r in 0..n_rep {
                    out[base + g * n_rep + r] = wt[row * cfg.top_k + ki];
                }
            }
        } else {
            for h in 0..moh.num_shared_heads {
                out[base + h] = moh.shared_weight_scale;
            }
            for ki in 0..cfg.top_k {
                let h = moh.num_shared_heads + idx[row * cfg.top_k + ki] as usize;
                out[base + h] = wt[row * cfg.top_k + ki];
            }
        }
    }
    out
}

fn ref_flash_decode_hm(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    hw: &[f32],
    cfg: HeadMaskedFlashDecodeConfig,
    seq_q: usize,
    is_mq: bool,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; q.len()];
    let n_rep = cfg.base.n_q / cfg.base.n_kv;
    let d_h = cfg.base.d_head;
    for b in 0..cfg.base.batch {
        for qh in 0..cfg.base.n_q {
            let kvh = qh / n_rep;
            let is_shared = kvh < cfg.num_shared_kv_heads;
            let (win, sink) = if !is_shared && cfg.routed_window_size.is_some() {
                (cfg.routed_window_size, cfg.routed_sink_tokens)
            } else {
                (cfg.base.window_size, cfg.base.num_sink_tokens)
            };
            let kv_base = (b * cfg.base.n_kv + kvh) * cfg.base.kv_stride * d_h;
            for qi in 0..seq_q {
                let hw_idx = if is_mq {
                    (b * seq_q + qi) * cfg.base.n_q + qh
                } else {
                    b * cfg.base.n_q + qh
                };
                let w = hw[hw_idx];
                if w == 0.0 {
                    continue;
                }
                let end_pos = if is_mq {
                    cfg.base.kv_len - seq_q + 1 + qi
                } else {
                    cfg.base.kv_len
                };
                let sink_end = sink.min(end_pos);
                let win_start = match win {
                    Some(ws) => end_pos.saturating_sub(ws).max(sink_end),
                    None => sink_end,
                };
                let vis = sink_end + end_pos.saturating_sub(win_start);
                let qo = ((b * cfg.base.n_q + qh) * seq_q + qi) * d_h;
                let mut scores = Vec::with_capacity(vis);
                let mut max_s = f64::NEG_INFINITY;
                for vi in 0..vis {
                    let pos = if vi < sink_end {
                        vi
                    } else {
                        win_start + (vi - sink_end)
                    };
                    let kr = kv_base + pos * d_h;
                    let mut dot = 0.0_f64;
                    for d in 0..d_h {
                        dot += f64::from(q[qo + d]) * f64::from(k[kr + d]);
                    }
                    let s = dot * f64::from(cfg.base.scale);
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((kr, s));
                }
                let mut acc = vec![0.0_f64; d_h];
                let mut sum_e = 0.0_f64;
                for (kr, s) in scores {
                    let e = (s - max_s).exp();
                    sum_e += e;
                    for d in 0..d_h {
                        acc[d] += e * f64::from(v[kr + d]);
                    }
                }
                let mul = f64::from(w) / sum_e;
                for d in 0..d_h {
                    out[qo + d] = (acc[d] * mul) as f32;
                }
            }
        }
    }
    out
}

#[test]
fn sparse_router_topk_and_moh_match_ref_f32_and_f16() {
    let Some(gpu) = gpu_device() else { return };
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    for score_kind in [
        SparseRouterScoreKind::Softmax,
        SparseRouterScoreKind::Sigmoid,
    ] {
        for has_pre_norm in [false, true] {
            for logit_softcap in [None, Some(2.0)] {
                let rows = 4usize;
                let hidden = 64usize;
                let num_slots = 6usize;
                let top_k = 2usize;
                let x: Vec<f32> = (0..rows * hidden)
                    .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.15)
                    .collect();
                let pre_norm: Vec<f32> = (0..hidden).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
                let mut gate_w: Vec<f32> = (0..num_slots * hidden)
                    .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.08)
                    .collect();
                for c in 0..hidden {
                    gate_w[3 * hidden + c] = gate_w[hidden + c];
                }
                let lb_bias = vec![0.0_f32, 0.25, -0.1, 0.25, 0.05, -0.2];
                let cfg = SparseRouterConfig {
                    rows,
                    hidden,
                    num_slots,
                    top_k,
                    score_kind,
                    norm_eps: 1e-5,
                    has_pre_norm,
                    logit_softcap,
                    norm_topk_prob: true,
                    routed_scale: 0.75,
                };
                let (exp_idx, exp_w) = ref_router(&x, &pre_norm, &gate_w, &lb_bias, cfg);

                let gx = gpu.upload(&x).expect("gx");
                let gn = gpu.upload(&pre_norm).expect("gn");
                let gg = gpu.upload(&gate_w).expect("gg");
                let gb = gpu.upload(&lb_bias).expect("gb");
                let g_idx = gpu.alloc_zeroed::<u32>(rows * top_k).expect("g_idx");
                let g_w = gpu.alloc_zeroed::<f32>(rows * top_k).expect("g_w");
                WgpuSparseRouterOps
                    .sparse_router_topk_into(&gpu, &gx, &gn, &gg, &gb, &g_idx, &g_w, cfg)
                    .expect("gpu router");
                assert_eq!(gpu.download_owned(&g_idx).expect("dl idx"), exp_idx);
                assert_close(
                    &gpu.download_owned(&g_w).expect("dl w"),
                    &exp_w,
                    1e-4,
                    "router_w",
                );

                if has_f16 {
                    let x16 = f16_vec(&x);
                    let n16 = f16_vec(&pre_norm);
                    let (idx16, w16) = ref_router(
                        &f32_from_f16(&x16),
                        &f32_from_f16(&n16),
                        &gate_w,
                        &lb_bias,
                        cfg,
                    );
                    for route_by_kv_group in [true, false] {
                        let (n_heads, n_kv_heads, num_shared_heads) = if route_by_kv_group {
                            (16usize, 8usize, 2usize)
                        } else {
                            (8usize, 4usize, 2usize)
                        };
                        let moh = MohHeadExpandConfig {
                            n_heads,
                            n_kv_heads,
                            num_shared_heads,
                            shared_weight_scale: 1.0,
                            route_by_kv_group,
                        };
                        let gx16 = gpu.upload(&x16).expect("gx16");
                        let gn16 = gpu.upload(&n16).expect("gn16");
                        let g_hw = gpu.alloc_zeroed::<F16>(rows * n_heads).expect("g_hw");
                        WgpuSparseRouterOps
                            .moh_router_weights_into(&gpu, &gx16, &gn16, &gg, &gb, &g_hw, cfg, moh)
                            .expect("gpu moh f16");
                        let exp_hw = ref_moh_expand(&idx16, &w16, cfg, moh);
                        assert_close(
                            &f32_from_f16(&gpu.download_owned(&g_hw).expect("dl")),
                            &exp_hw,
                            1e-2,
                            "moh_hw_f16",
                        );
                    }
                }
            }
        }
    }

    // Extreme softcap must never produce NaN from WGSL tanh.
    let cfg = SparseRouterConfig {
        rows: 1,
        hidden: 64,
        num_slots: 4,
        top_k: 2,
        score_kind: SparseRouterScoreKind::Softmax,
        norm_eps: 1e-5,
        has_pre_norm: false,
        logit_softcap: Some(30.0),
        norm_topk_prob: true,
        routed_scale: 1.0,
    };
    let gx = gpu.upload(&vec![1e4_f32; 64]).expect("big_x");
    let gn = gpu.upload(&vec![1.0_f32; 64]).expect("big_n");
    let gg = gpu.upload(&vec![1.0_f32; 4 * 64]).expect("big_g");
    let gb = gpu.upload(&[0.0_f32; 4]).expect("big_b");
    let gi = gpu.alloc_zeroed::<u32>(2).expect("gi");
    let gw = gpu.alloc_zeroed::<f32>(2).expect("gw");
    WgpuSparseRouterOps
        .sparse_router_topk_into(&gpu, &gx, &gn, &gg, &gb, &gi, &gw, cfg)
        .expect("softcap");
    assert!(
        gpu.download_owned(&gw)
            .expect("w")
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn flash_decode_head_masked_short_splitk_and_multi_query_match_ref() {
    let Some(gpu) = gpu_device() else { return };
    if !gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        return;
    }

    for (batch, kv_len, label) in [(2usize, 32usize, "short"), (1, 512, "splitk")] {
        let n_q = 8usize;
        let n_kv = 4usize;
        let d_head = 64usize;
        let q16 = f16_vec(
            &(0..batch * n_q * d_head)
                .map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.1)
                .collect::<Vec<_>>(),
        );
        let k16 = f16_vec(
            &(0..batch * n_kv * kv_len * d_head)
                .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.08)
                .collect::<Vec<_>>(),
        );
        let v16 = f16_vec(
            &(0..batch * n_kv * kv_len * d_head)
                .map(|i| (((i * 5) % 17) as f32 - 8.0) * 0.07)
                .collect::<Vec<_>>(),
        );
        let mut hw = vec![0.0_f32; batch * n_q];
        for b in 0..batch {
            hw[b * n_q] = 1.0;
            hw[b * n_q + 1] = 1.0;
            hw[b * n_q + 4] = 0.65;
            hw[b * n_q + 7] = 0.35;
        }
        let hw16 = f16_vec(&hw);
        let cfg = HeadMaskedFlashDecodeConfig {
            base: FlashDecodeConfig {
                batch,
                n_q,
                n_kv,
                d_head,
                kv_stride: kv_len,
                kv_len,
                scale: 1.0 / (d_head as f32).sqrt(),
                window_size: None,
                num_sink_tokens: 0,
            },
            num_shared_kv_heads: 1,
            routed_window_size: Some(16),
            routed_sink_tokens: 4,
        };
        let gq = gpu.upload(&q16).expect("gq");
        let gk = gpu.upload(&k16).expect("gk");
        let gv = gpu.upload(&v16).expect("gv");
        let ghw = gpu.upload(&hw16).expect("ghw");
        let go = gpu.alloc_zeroed::<F16>(q16.len()).expect("go");
        WgpuFlashAttentionDecodeOps
            .flash_decode_head_masked_into(&gpu, &gq, &gk, &gv, &ghw, &go, cfg)
            .expect("moh fd");
        let got = f32_from_f16(&gpu.download_owned(&go).expect("dl"));
        let exp = ref_flash_decode_hm(
            &f32_from_f16(&q16),
            &f32_from_f16(&k16),
            &f32_from_f16(&v16),
            &f32_from_f16(&hw16),
            cfg,
            1,
            false,
        );
        assert_close(&got, &exp, 5e-3, label);
        for b in 0..batch {
            for h in [2usize, 3, 5, 6] {
                let s = (b * n_q + h) * d_head;
                assert!(
                    got[s..s + d_head].iter().all(|&x| x == 0.0),
                    "{label} head {h} nonzero"
                );
            }
        }
    }

    // Multi-query head-masked (`seq_q = 4, batch = 2`)
    let (batch, seq_q, n_q, n_kv, d_head, kv_len) =
        (2usize, 4usize, 4usize, 2usize, 64usize, 24usize);
    let q16 = f16_vec(
        &(0..batch * n_q * seq_q * d_head)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.05)
            .collect::<Vec<_>>(),
    );
    let k16 = f16_vec(
        &(0..batch * n_kv * kv_len * d_head)
            .map(|i| (((i * 3) % 19) as f32 - 9.0) * 0.06)
            .collect::<Vec<_>>(),
    );
    let v16 = f16_vec(
        &(0..batch * n_kv * kv_len * d_head)
            .map(|i| (((i * 9) % 23) as f32 - 11.0) * 0.05)
            .collect::<Vec<_>>(),
    );
    let hw16 = f16_vec(&[
        1.0, 0.0, 0.4, 0.6, 1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.25, 0.75, 1.0, 0.0,
        0.5, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.5,
    ]);
    let cfg = HeadMaskedFlashDecodeConfig {
        base: FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride: kv_len,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: None,
            num_sink_tokens: 0,
        },
        num_shared_kv_heads: 1,
        routed_window_size: Some(8),
        routed_sink_tokens: 2,
    };
    let gq = gpu.upload(&q16).expect("gq");
    let gk = gpu.upload(&k16).expect("gk");
    let gv = gpu.upload(&v16).expect("gv");
    let ghw = gpu.upload(&hw16).expect("ghw");
    let go = gpu.alloc_zeroed::<F16>(q16.len()).expect("go");
    WgpuFlashAttentionDecodeOps
        .flash_decode_multi_query_head_masked_into(&gpu, &gq, &gk, &gv, &ghw, &go, cfg, seq_q)
        .expect("mq");
    let got = f32_from_f16(&gpu.download_owned(&go).expect("dl"));
    let exp = ref_flash_decode_hm(
        &f32_from_f16(&q16),
        &f32_from_f16(&k16),
        &f32_from_f16(&v16),
        &f32_from_f16(&hw16),
        cfg,
        seq_q,
        true,
    );
    assert_close(&got, &exp, 5e-3, "mq_head_masked");
}

#[test]
fn flash_decode_mq_head_masked_bidirectional_matches_host_and_zeroes_masked_heads() {
    let Some(gpu) = gpu_device() else { return };
    if !gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        return;
    }
    let host = HostDevice::new();
    type Case = (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<usize>,
        usize,
    );
    let cases: &[Case] = &[
        (2, 4, 2, 64, 6, 18, 22, Some(8), 2),
        (1, 2, 1, 160, 4, 4, 8, None, 0),
    ];
    for &(batch, n_q, n_kv, d_head, seq_q, kv_len, kv_stride, routed_win, routed_sink) in cases {
        let q: Vec<f32> = (0..batch * n_q * seq_q * d_head)
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();
        let k: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| ((i as f32) * 0.19).cos() * 0.4)
            .collect();
        let v: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| ((i as f32) * 0.27).sin() * 0.6)
            .collect();
        let mut hw = vec![0.75_f32; batch * seq_q * n_q];
        for b in 0..batch {
            for qi in 0..seq_q {
                hw[(b * seq_q + qi) * n_q + 1] = 0.0;
            }
        }
        let cfg = HeadMaskedFlashDecodeConfig {
            base: FlashDecodeConfig {
                batch,
                n_q,
                n_kv,
                d_head,
                kv_stride,
                kv_len,
                scale: 1.0 / (d_head as f32).sqrt(),
                window_size: None,
                num_sink_tokens: 0,
            },
            num_shared_kv_heads: 1,
            routed_window_size: routed_win,
            routed_sink_tokens: routed_sink,
        };

        // F32 check (exercises scalar shader path & non-zero sentinel buffer for masked heads).
        let hqf = host.upload(&q).expect("hqf");
        let hkf = host.upload(&k).expect("hkf");
        let hvf = host.upload(&v).expect("hvf");
        let hhwf = host.upload(&hw).expect("hhwf");
        let hof_bi = host.alloc_zeroed::<f32>(q.len()).expect("hof_bi");
        let hof_ca = host.alloc_zeroed::<f32>(q.len()).expect("hof_ca");
        HostFlashAttentionDecodeOps
            .flash_decode_multi_query_head_masked_bidirectional_into(
                &host, &hqf, &hkf, &hvf, &hhwf, &hof_bi, cfg, seq_q,
            )
            .expect("host mq bi f32");
        HostFlashAttentionDecodeOps
            .flash_decode_multi_query_head_masked_into(
                &host, &hqf, &hkf, &hvf, &hhwf, &hof_ca, cfg, seq_q,
            )
            .expect("host mq ca f32");
        let exp_bi_f = host.download_owned(&hof_bi).expect("dl exp_bi_f");
        let exp_ca_f = host.download_owned(&hof_ca).expect("dl exp_ca_f");
        let diff: f32 = exp_bi_f[..d_head]
            .iter()
            .zip(exp_ca_f[..d_head].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            diff > 1e-3,
            "head-masked bi qi=0 must differ from causal: {diff}"
        );

        let gqf = gpu.upload(&q).expect("gqf");
        let gkf = gpu.upload(&k).expect("gkf");
        let gvf = gpu.upload(&v).expect("gvf");
        let ghwf = gpu.upload(&hw).expect("ghwf");
        let gof_ca = gpu.upload(&vec![99.0_f32; q.len()]).expect("gof_ca");
        let gof_bi = gpu.upload(&vec![99.0_f32; q.len()]).expect("gof_bi");
        // Run causal & bidirectional back-to-back inside the same batch to verify dynamic flag isolation.
        gpu.with_batch(|dev| {
            WgpuFlashAttentionDecodeOps.flash_decode_multi_query_head_masked_into(
                dev, &gqf, &gkf, &gvf, &ghwf, &gof_ca, cfg, seq_q,
            )?;
            WgpuFlashAttentionDecodeOps.flash_decode_multi_query_head_masked_bidirectional_into(
                dev, &gqf, &gkf, &gvf, &ghwf, &gof_bi, cfg, seq_q,
            )
        })
        .expect("gpu mq ca+bi f32");
        let got_ca_f = gpu.download_owned(&gof_ca).expect("dl ca f32");
        let got_bi_f = gpu.download_owned(&gof_bi).expect("dl bi f32");
        assert_close(
            &got_ca_f,
            &exp_ca_f,
            1e-4,
            &format!("mq_hm_ca_f32_d{d_head}"),
        );
        assert_close(
            &got_bi_f,
            &exp_bi_f,
            1e-4,
            &format!("mq_hm_bi_f32_d{d_head}"),
        );
        for b in 0..batch {
            for qi in 0..seq_q {
                let base = ((b * n_q + 1) * seq_q + qi) * d_head;
                assert!(got_bi_f[base..base + d_head].iter().all(|&v| v == 0.0));
            }
        }

        // F16 check with non-zero sentinel buffer.
        let q16: Vec<F16> = q.iter().map(|&x| F16::from_f32(x)).collect();
        let k16: Vec<F16> = k.iter().map(|&x| F16::from_f32(x)).collect();
        let v16: Vec<F16> = v.iter().map(|&x| F16::from_f32(x)).collect();
        let hw16: Vec<F16> = hw.iter().map(|&x| F16::from_f32(x)).collect();
        let hq = host.upload(&q16).expect("hq");
        let hk = host.upload(&k16).expect("hk");
        let hv = host.upload(&v16).expect("hv");
        let hhw = host.upload(&hw16).expect("hhw");
        let ho_bi = host.alloc_zeroed::<F16>(q16.len()).expect("ho_bi");
        HostFlashAttentionDecodeOps
            .flash_decode_multi_query_head_masked_bidirectional_into(
                &host, &hq, &hk, &hv, &hhw, &ho_bi, cfg, seq_q,
            )
            .expect("host mq bi f16");
        let exp_bi = f32_from_f16(&host.download_owned(&ho_bi).expect("dl exp_bi"));

        let gq = gpu.upload(&q16).expect("gq");
        let gk = gpu.upload(&k16).expect("gk");
        let gv = gpu.upload(&v16).expect("gv");
        let ghw = gpu.upload(&hw16).expect("ghw");
        let go = gpu
            .upload(&vec![F16::from_f32(99.0); q16.len()])
            .expect("go");
        WgpuFlashAttentionDecodeOps
            .flash_decode_multi_query_head_masked_bidirectional_into(
                &gpu, &gq, &gk, &gv, &ghw, &go, cfg, seq_q,
            )
            .expect("gpu mq bi f16");
        let got = f32_from_f16(&gpu.download_owned(&go).expect("dl"));
        assert_close(&got, &exp_bi, 5e-3, &format!("mq_hm_bi_f16_d{d_head}"));
        for b in 0..batch {
            for qi in 0..seq_q {
                let base = ((b * n_q + 1) * seq_q + qi) * d_head;
                assert!(got[base..base + d_head].iter().all(|&v| v == 0.0));
            }
        }
    }
}

#[test]
fn moe_indexed_and_head_masked_quant_matmul_match_ref_q4_and_q8() {
    let Some(gpu) = gpu_device() else { return };
    if !gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        return;
    }
    let (num_experts, top_k, d, inter) = (6usize, 2usize, 128usize, 64usize);

    for is_q8 in [false, true] {
        let mut gq_p = Vec::new();
        let mut gsb_p = Vec::new();
        let mut uq_p = Vec::new();
        let mut usb_p = Vec::new();
        let mut dq_p = Vec::new();
        let mut dsb_p = Vec::new();
        let mut dg_all = Vec::new();
        let mut du_all = Vec::new();
        let mut dd_all = Vec::new();
        for e in 0..num_experts {
            let wg: Vec<f32> = (0..inter * d)
                .map(|i| (((i * 7 + e * 13) % 23) as f32 - 11.0) * 0.04)
                .collect();
            let wu: Vec<f32> = (0..inter * d)
                .map(|i| (((i * 11 + e * 5) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let wd: Vec<f32> = (0..d * inter)
                .map(|i| (((i * 5 + e * 17) % 19) as f32 - 9.0) * 0.04)
                .collect();
            if is_q8 {
                let pg = quantize_q8_group64_f32(&wg, inter, d).expect("pg");
                let pu = quantize_q8_group64_f32(&wu, inter, d).expect("pu");
                let pd = quantize_q8_group64_f32(&wd, d, inter).expect("pd");
                dg_all.push(
                    dequantize_q8_group64_f32(&pg.q_weights, &pg.scales_biases, inter, d)
                        .expect("dg"),
                );
                du_all.push(
                    dequantize_q8_group64_f32(&pu.q_weights, &pu.scales_biases, inter, d)
                        .expect("du"),
                );
                dd_all.push(
                    dequantize_q8_group64_f32(&pd.q_weights, &pd.scales_biases, d, inter)
                        .expect("dd"),
                );
                gq_p.push(pg.q_weights);
                gsb_p.push(pg.scales_biases);
                uq_p.push(pu.q_weights);
                usb_p.push(pu.scales_biases);
                dq_p.push(pd.q_weights);
                dsb_p.push(pd.scales_biases);
            } else {
                let pg = quantize_q4_group64_f32(&wg, inter, d).expect("pg");
                let pu = quantize_q4_group64_f32(&wu, inter, d).expect("pu");
                let pd = quantize_q4_group64_f32(&wd, d, inter).expect("pd");
                dg_all.push(
                    dequantize_q4_group64_f32(&pg.q_weights, &pg.scales_biases, inter, d)
                        .expect("dg"),
                );
                du_all.push(
                    dequantize_q4_group64_f32(&pu.q_weights, &pu.scales_biases, inter, d)
                        .expect("du"),
                );
                dd_all.push(
                    dequantize_q4_group64_f32(&pd.q_weights, &pd.scales_biases, d, inter)
                        .expect("dd"),
                );
                gq_p.push(pg.q_weights);
                gsb_p.push(pg.scales_biases);
                uq_p.push(pu.q_weights);
                usb_p.push(pu.scales_biases);
                dq_p.push(pd.q_weights);
                dsb_p.push(pd.scales_biases);
            }
        }
        let ggq = gpu.upload(&pack_slab(&gq_p)).expect("ggq");
        let ggsb = gpu.upload(&pack_slab(&gsb_p)).expect("ggsb");
        let guq = gpu.upload(&pack_slab(&uq_p)).expect("guq");
        let gusb = gpu.upload(&pack_slab(&usb_p)).expect("gusb");
        let gdq = gpu.upload(&pack_slab(&dq_p)).expect("gdq");
        let gdsb = gpu.upload(&pack_slab(&dsb_p)).expect("gdsb");

        for m in [1usize, 8usize] {
            let a16 = f16_vec(
                &(0..m * d)
                    .map(|i| (((i * 3) % 17) as f32 - 8.0) * 0.1)
                    .collect::<Vec<_>>(),
            );
            let a = f32_from_f16(&a16);
            let idx: Vec<u32> = (0..m * top_k)
                .map(|i| ((i * 2 + 1) % num_experts) as u32)
                .collect();
            let wts: Vec<f32> = (0..m * top_k)
                .map(|i| if i % 2 == 0 { 0.7 } else { 0.3 })
                .collect();
            let ga = gpu.upload(&a16).expect("ga");
            let gidx = gpu.upload(&idx).expect("gidx");
            let gwts = gpu.upload(&wts).expect("gwts");
            let gmlp = gpu.alloc_zeroed::<F16>(m * top_k * inter).expect("gmlp");
            let gout = gpu.upload(&f16_vec(&vec![0.25_f32; m * d])).expect("gout");
            if is_q8 {
                WgpuQuantizedMatmulOps
                    .q8_moe_gate_up_swiglu_indexed_into(
                        &gpu,
                        &ga,
                        &gidx,
                        &ggq,
                        &ggsb,
                        &guq,
                        &gusb,
                        &gmlp,
                        m,
                        num_experts,
                        top_k,
                        inter,
                        d,
                    )
                    .expect("q8 gu");
                WgpuQuantizedMatmulOps
                    .q8_moe_down_reduce_indexed_into(
                        &gpu,
                        &gmlp,
                        &gidx,
                        &gwts,
                        &gdq,
                        &gdsb,
                        &gout,
                        m,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        true,
                    )
                    .expect("q8 dr");
            } else {
                WgpuQuantizedMatmulOps
                    .q4_moe_gate_up_swiglu_indexed_into(
                        &gpu,
                        &ga,
                        &gidx,
                        &ggq,
                        &ggsb,
                        &guq,
                        &gusb,
                        &gmlp,
                        m,
                        num_experts,
                        top_k,
                        inter,
                        d,
                    )
                    .expect("q4 gu");
                WgpuQuantizedMatmulOps
                    .q4_moe_down_reduce_indexed_into(
                        &gpu,
                        &gmlp,
                        &gidx,
                        &gwts,
                        &gdq,
                        &gdsb,
                        &gout,
                        m,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        true,
                    )
                    .expect("q4 dr");
            }
            let got = f32_from_f16(&gpu.download_owned(&gout).expect("dl"));
            let mut exp = vec![0.25_f32; m * d];
            for row in 0..m {
                for ks in 0..top_k {
                    let e = idx[row * top_k + ks] as usize;
                    let mut h = vec![0.0_f64; inter];
                    for c in 0..inter {
                        let mut g = 0.0_f64;
                        let mut u = 0.0_f64;
                        for kk in 0..d {
                            let av = f64::from(a[row * d + kk]);
                            g += av * f64::from(dg_all[e][c * d + kk]);
                            u += av * f64::from(du_all[e][c * d + kk]);
                        }
                        h[c] = (g / (1.0 + (-g).exp())) * u;
                    }
                    let w = f64::from(wts[row * top_k + ks]);
                    for c in 0..d {
                        let mut dv = 0.0_f64;
                        for kk in 0..inter {
                            dv += h[kk] * f64::from(dd_all[e][c * inter + kk]);
                        }
                        exp[row * d + c] += (w * dv) as f32;
                    }
                }
            }
            assert_close(&got, &exp, 2e-2, if is_q8 { "q8_moe" } else { "q4_moe" });
        }

        // Head-masked matmul (`q_only` and `o_proj`)
        let (m, n_heads, d_head) = (4usize, 4usize, 64usize);
        let q_dim = n_heads * d_head;
        let w_q: Vec<f32> = (0..q_dim * d)
            .map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let w_o: Vec<f32> = (0..d * q_dim)
            .map(|i| (((i * 11) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let ((qq, qsb, dq), (oq, osb, do_)) = if is_q8 {
            let a = quantize_q8_group64_f32(&w_q, q_dim, d).expect("a");
            let b = quantize_q8_group64_f32(&w_o, d, q_dim).expect("b");
            let da =
                dequantize_q8_group64_f32(&a.q_weights, &a.scales_biases, q_dim, d).expect("da");
            let db =
                dequantize_q8_group64_f32(&b.q_weights, &b.scales_biases, d, q_dim).expect("db");
            (
                (a.q_weights, a.scales_biases, da),
                (b.q_weights, b.scales_biases, db),
            )
        } else {
            let a = quantize_q4_group64_f32(&w_q, q_dim, d).expect("a");
            let b = quantize_q4_group64_f32(&w_o, d, q_dim).expect("b");
            let da =
                dequantize_q4_group64_f32(&a.q_weights, &a.scales_biases, q_dim, d).expect("da");
            let db =
                dequantize_q4_group64_f32(&b.q_weights, &b.scales_biases, d, q_dim).expect("db");
            (
                (a.q_weights, a.scales_biases, da),
                (b.q_weights, b.scales_biases, db),
            )
        };
        let hw16 = f16_vec(&[
            1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0,
        ]);
        let hw = f32_from_f16(&hw16);
        let a16 = f16_vec(
            &(0..m * d)
                .map(|i| (((i * 3) % 13) as f32 - 6.0) * 0.1)
                .collect::<Vec<_>>(),
        );
        let ao16 = f16_vec(
            &(0..m * q_dim)
                .map(|i| (((i * 5) % 17) as f32 - 8.0) * 0.1)
                .collect::<Vec<_>>(),
        );
        let ga = gpu.upload(&a16).expect("ga");
        let gao = gpu.upload(&ao16).expect("gao");
        let ghw = gpu.upload(&hw16).expect("ghw");
        let gqq = gpu.upload(&qq).expect("gqq");
        let gqsb = gpu.upload(&qsb).expect("gqsb");
        let goq = gpu.upload(&oq).expect("goq");
        let gosb = gpu.upload(&osb).expect("gosb");
        let go_q = gpu.alloc_zeroed::<F16>(m * q_dim).expect("go_q");
        let go_o = gpu.alloc_zeroed::<F16>(m * d).expect("go_o");
        if is_q8 {
            WgpuQuantizedMatmulOps
                .q8_matmul_head_masked_into(
                    &gpu, &ga, &gqq, &gqsb, &ghw, &go_q, m, q_dim, d, n_heads, d_head, true,
                )
                .expect("q8 q");
            WgpuQuantizedMatmulOps
                .q8_matmul_head_masked_into(
                    &gpu, &gao, &goq, &gosb, &ghw, &go_o, m, d, q_dim, n_heads, d_head, false,
                )
                .expect("q8 o");
        } else {
            WgpuQuantizedMatmulOps
                .q4_matmul_head_masked_into(
                    &gpu, &ga, &gqq, &gqsb, &ghw, &go_q, m, q_dim, d, n_heads, d_head, true,
                )
                .expect("q4 q");
            WgpuQuantizedMatmulOps
                .q4_matmul_head_masked_into(
                    &gpu, &gao, &goq, &gosb, &ghw, &go_o, m, d, q_dim, n_heads, d_head, false,
                )
                .expect("q4 o");
        }
        let af = f32_from_f16(&a16);
        let aof = f32_from_f16(&ao16);
        let mut eq = vec![0.0_f32; m * q_dim];
        let mut eo = vec![0.0_f32; m * d];
        for r in 0..m {
            for c in 0..q_dim {
                if hw[r * n_heads + c / d_head] != 0.0 {
                    eq[r * q_dim + c] = (0..d).map(|kk| af[r * d + kk] * dq[c * d + kk]).sum();
                }
            }
            for c in 0..d {
                let mut acc = 0.0_f32;
                for kk in 0..q_dim {
                    if hw[r * n_heads + kk / d_head] != 0.0 {
                        acc += aof[r * q_dim + kk] * do_[c * q_dim + kk];
                    }
                }
                eo[r * d + c] = acc;
            }
        }
        assert_close(
            &f32_from_f16(&gpu.download_owned(&go_q).expect("dl")),
            &eq,
            2e-2,
            "hm_q_only",
        );
        assert_close(
            &f32_from_f16(&gpu.download_owned(&go_o).expect("dl")),
            &eo,
            2e-2,
            "hm_o_proj",
        );

        let alias_err = WgpuQuantizedMatmulOps.q4_matmul_head_masked_into(
            &gpu, &ga, &gqq, &gqsb, &ghw, &ga, m, q_dim, d, n_heads, d_head, true,
        );
        assert!(matches!(
            alias_err,
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
    }
}

#[test]
fn sparse_routing_bind_group_cache_steady_state_zero_misses() {
    let Some(gpu) = gpu_device() else { return };
    if !gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        return;
    }

    let (m, d, inter, num_experts, top_k) = (1usize, 64usize, 64usize, 4usize, 2usize);
    let x = gpu.upload(&f16_vec(&vec![0.25_f32; m * d])).expect("x");
    let nw = gpu.upload(&f16_vec(&vec![1.0_f32; d])).expect("nw");
    let gw = gpu.upload(&vec![0.05_f32; num_experts * d]).expect("gw");
    let bias = gpu.upload(&vec![0.0_f32; num_experts]).expect("bias");
    let eidx = gpu.alloc_zeroed::<u32>(m * top_k).expect("eidx");
    let ew = gpu.alloc_zeroed::<f32>(m * top_k).expect("ew");
    let p = quantize_q4_group64_f32(
        &vec![0.05_f32; num_experts * inter * d],
        num_experts * inter,
        d,
    )
    .expect("p");
    let pq = gpu.upload(&p.q_weights).expect("pq");
    let psb = gpu.upload(&p.scales_biases).expect("psb");
    let mlp = gpu.alloc_zeroed::<F16>(m * top_k * inter).expect("mlp");
    let out = gpu.alloc_zeroed::<F16>(m * d).expect("out");
    let rcfg = SparseRouterConfig {
        rows: m,
        hidden: d,
        num_slots: num_experts,
        top_k,
        score_kind: SparseRouterScoreKind::Softmax,
        norm_eps: 1e-5,
        has_pre_norm: true,
        logit_softcap: None,
        norm_topk_prob: true,
        routed_scale: 1.0,
    };

    let run_once = || {
        gpu.with_batch(|dev| {
            WgpuSparseRouterOps
                .sparse_router_topk_into(dev, &x, &nw, &gw, &bias, &eidx, &ew, rcfg)?;
            WgpuQuantizedMatmulOps.q4_moe_gate_up_swiglu_indexed_into(
                dev,
                &x,
                &eidx,
                &pq,
                &psb,
                &pq,
                &psb,
                &mlp,
                m,
                num_experts,
                top_k,
                inter,
                d,
            )?;
            WgpuQuantizedMatmulOps.q4_moe_down_reduce_indexed_into(
                dev,
                &mlp,
                &eidx,
                &ew,
                &pq,
                &psb,
                &out,
                m,
                num_experts,
                top_k,
                d,
                inter,
                false,
            )
        })
        .expect("batched moe step");
    };

    // Warm-up fills cache entries.
    run_once();
    let before = gpu.bind_group_cache_stats();
    run_once();
    let after = gpu.bind_group_cache_stats();
    assert_eq!(
        after.misses, before.misses,
        "steady-state bind group misses must be 0"
    );
    assert!(
        after.hits >= before.hits + 3,
        "expected >= 3 steady-state bind group hits"
    );
}

#[test]
fn sparse_routing_edge_cases_f32_non_mult4_zero_weight_and_window_inherit() {
    let Some(gpu) = gpu_device() else { return };

    // 1. base.window_size = Some(8), routed_window_size = None must inherit base window on routed heads.
    let (batch, n_q, n_kv, d_head, kv_len) = (1usize, 4usize, 4usize, 64usize, 24usize);
    let q: Vec<f32> = (0..batch * n_q * d_head)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
        .collect();
    let k: Vec<f32> = (0..batch * n_kv * kv_len * d_head)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
        .collect();
    let v: Vec<f32> = (0..batch * n_kv * kv_len * d_head)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
        .collect();
    let hw = vec![1.0_f32, 0.0, 0.8, 0.0];
    let cfg = HeadMaskedFlashDecodeConfig {
        base: FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride: kv_len,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: Some(8),
            num_sink_tokens: 2,
        },
        num_shared_kv_heads: 1,
        routed_window_size: None,
        routed_sink_tokens: 0,
    };
    let gq = gpu.upload(&q).expect("gq");
    let gk = gpu.upload(&k).expect("gk");
    let gv = gpu.upload(&v).expect("gv");
    let ghw = gpu.upload(&hw).expect("ghw");
    let go = gpu.alloc_zeroed::<f32>(q.len()).expect("go");
    WgpuFlashAttentionDecodeOps
        .flash_decode_head_masked_into(&gpu, &gq, &gk, &gv, &ghw, &go, cfg)
        .expect("f32 moh fd inherit window");
    let got = gpu.download_owned(&go).expect("dl");
    let exp = ref_flash_decode_hm(&q, &k, &v, &hw, cfg, 1, false);
    assert_close(&got, &exp, 1e-4, "f32_inherit_base_window");

    // 2. f32 MoE indexed with non-multiple-of-4 n=67, accumulate=false, zero-weight slot (NaN guard), and expert index >= num_experts clamp.
    let (m, d, inter_gu, out_n, num_experts, top_k) =
        (2usize, 64usize, 67usize, 67usize, 3usize, 2usize);
    let wg: Vec<f32> = (0..num_experts * inter_gu * d)
        .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.04)
        .collect();
    let wd: Vec<f32> = (0..num_experts * out_n * 64)
        .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.04)
        .collect();
    let pg = quantize_q4_group64_f32(&wg, num_experts * inter_gu, d).expect("pg");
    let pd = quantize_q4_group64_f32(&wd, num_experts * out_n, 64).expect("pd");
    let dd = dequantize_q4_group64_f32(&pd.q_weights, &pd.scales_biases, num_experts * out_n, 64)
        .expect("dd");
    let a: Vec<f32> = (0..m * d).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let idx = vec![0_u32, 99, 2, 1]; // 99 clamps to num_experts - 1 == 2
    let wts = vec![0.0_f32, 1.0, 0.5, 0.5]; // row 0 slot 0 weight == 0.0
    let ga = gpu.upload(&a).expect("ga");
    let gidx = gpu.upload(&idx).expect("gidx");
    let gwts = gpu.upload(&wts).expect("gwts");
    let ggq = gpu.upload(&pg.q_weights).expect("ggq");
    let ggsb = gpu.upload(&pg.scales_biases).expect("ggsb");
    let gdq = gpu.upload(&pd.q_weights).expect("gdq");
    let gdsb = gpu.upload(&pd.scales_biases).expect("gdsb");
    let gmlp_gu = gpu
        .alloc_zeroed::<f32>(m * top_k * inter_gu)
        .expect("gmlp_gu");
    WgpuQuantizedMatmulOps
        .q4_moe_gate_up_swiglu_indexed_into(
            &gpu,
            &ga,
            &gidx,
            &ggq,
            &ggsb,
            &ggq,
            &ggsb,
            &gmlp_gu,
            m,
            num_experts,
            top_k,
            inter_gu,
            d,
        )
        .expect("f32 q4 gu non-mult4");
    let dg = dequantize_q4_group64_f32(&pg.q_weights, &pg.scales_biases, num_experts * inter_gu, d)
        .expect("dg");
    let mut exp_gu = vec![0.0_f32; m * top_k * inter_gu];
    for row in 0..m {
        for ks in 0..top_k {
            let e = (idx[row * top_k + ks] as usize).min(num_experts - 1);
            for c in 0..inter_gu {
                let mut dot = 0.0_f64;
                for kk in 0..d {
                    dot += f64::from(a[row * d + kk]) * f64::from(dg[(e * inter_gu + c) * d + kk]);
                }
                let silu = dot / (1.0 + (-dot).exp());
                exp_gu[(row * top_k + ks) * inter_gu + c] = (silu * dot) as f32;
            }
        }
    }
    assert_close(
        &gpu.download_owned(&gmlp_gu).expect("dl gmlp_gu"),
        &exp_gu,
        1e-3,
        "f32_q4_gu_clamped_non_mult4",
    );
    let mut mlp_host: Vec<f32> = (0..m * top_k * 64)
        .map(|i| ((i * 3 % 13) as f32 - 6.0) * 0.1)
        .collect();
    mlp_host[0..64].fill(f32::NAN); // zero weight must skip cleanly with no NaN!
    let gmlp_nan = gpu.upload(&mlp_host).expect("gmlp64");
    let gout = gpu.upload(&vec![999.0_f32; m * out_n]).expect("gout");
    WgpuQuantizedMatmulOps
        .q4_moe_down_reduce_indexed_into(
            &gpu,
            &gmlp_nan,
            &gidx,
            &gwts,
            &gdq,
            &gdsb,
            &gout,
            m,
            num_experts,
            top_k,
            out_n,
            64,
            false,
        )
        .expect("f32 q4 dr non-mult4");
    let mut exp = vec![0.0_f32; m * out_n];
    for row in 0..m {
        for ks in 0..top_k {
            let w = wts[row * top_k + ks];
            if w == 0.0 {
                continue;
            }
            let e = (idx[row * top_k + ks] as usize).min(num_experts - 1);
            for c in 0..out_n {
                let mut dot = 0.0_f64;
                for kk in 0..64 {
                    dot += f64::from(mlp_host[(row * top_k + ks) * 64 + kk])
                        * f64::from(dd[(e * out_n + c) * 64 + kk]);
                }
                exp[row * out_n + c] += (f64::from(w) * dot) as f32;
            }
        }
    }
    assert_close(
        &gpu.download_owned(&gout).expect("dl dr"),
        &exp,
        1e-3,
        "f32_q4_dr_nan_zero_w_non_mult4",
    );

    // 3. Exact-zero inactive output heads in q_only matmul.
    let n_heads = 2usize;
    let q_dim = 128usize;
    let w_q = quantize_q4_group64_f32(&vec![0.1_f32; q_dim * d], q_dim, d).expect("wq");
    let gqq = gpu.upload(&w_q.q_weights).expect("gqq");
    let gqsb = gpu.upload(&w_q.scales_biases).expect("gqsb");
    let ghw2 = gpu.upload(&[1.0_f32, 0.0, 0.0, 1.0]).expect("ghw2");
    let go_q = gpu.alloc_zeroed::<f32>(m * q_dim).expect("go_q");
    WgpuQuantizedMatmulOps
        .q4_matmul_head_masked_into(
            &gpu, &ga, &gqq, &gqsb, &ghw2, &go_q, m, q_dim, d, n_heads, 64, true,
        )
        .expect("q_only exact zero");
    let qo_host = gpu.download_owned(&go_q).expect("dl qo");
    assert!(qo_host[64..128].iter().all(|&v| v == 0.0));
    assert!(qo_host[128..192].iter().all(|&v| v == 0.0));

    // 4. All-shared MoH num_slots=0 rejects empty dummy gate_w/bias buffers and succeeds with len-1 dummies.
    let empty_f32 = gpu.upload(&Vec::<f32>::new()).expect("empty");
    let one_f32 = gpu.upload(&[0.0_f32]).expect("one");
    let x1 = gpu.upload(&vec![0.5_f32; d]).expect("x1");
    let out_hw = gpu.alloc_zeroed::<f32>(2).expect("out_hw");
    let rcfg0 = SparseRouterConfig {
        rows: 1,
        hidden: d,
        num_slots: 0,
        top_k: 0,
        score_kind: SparseRouterScoreKind::Softmax,
        norm_eps: 1e-5,
        has_pre_norm: false,
        logit_softcap: None,
        norm_topk_prob: false,
        routed_scale: 1.0,
    };
    let moh0 = MohHeadExpandConfig {
        n_heads: 2,
        n_kv_heads: 2,
        num_shared_heads: 2,
        shared_weight_scale: 1.0,
        route_by_kv_group: false,
    };
    assert!(matches!(
        WgpuSparseRouterOps.moh_router_weights_into(
            &gpu, &x1, &one_f32, &empty_f32, &one_f32, &out_hw, rcfg0, moh0
        ),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
    WgpuSparseRouterOps
        .moh_router_weights_into(
            &gpu, &x1, &one_f32, &one_f32, &one_f32, &out_hw, rcfg0, moh0,
        )
        .expect("all-shared moh dummy len-1");
    assert_eq!(
        gpu.download_owned(&out_hw).expect("dl hw0"),
        vec![1.0_f32, 1.0_f32]
    );

    // 5. top_k == 0 && !accumulate clears stale output buffer.
    let g_stale = gpu.upload(&vec![7.0_f32; out_n]).expect("stale");
    WgpuQuantizedMatmulOps
        .q4_moe_down_reduce_indexed_into(
            &gpu,
            &gmlp_nan,
            &gidx,
            &gwts,
            &gdq,
            &gdsb,
            &g_stale,
            1,
            num_experts,
            0,
            out_n,
            64,
            false,
        )
        .expect("top_k=0 clear");
    assert!(
        gpu.download_owned(&g_stale)
            .expect("dl stale")
            .iter()
            .all(|&v| v == 0.0)
    );

    // 6. Broad aliasing checks on sparse_router_topk and moh_router_weights (matching shapes!).
    let rcfg_alias = SparseRouterConfig {
        rows: 1,
        hidden: d,
        num_slots: 2,
        top_k: 2,
        score_kind: SparseRouterScoreKind::Softmax,
        norm_eps: 1e-5,
        has_pre_norm: false,
        logit_softcap: None,
        norm_topk_prob: false,
        routed_scale: 1.0,
    };
    let g_alias_w = gpu.upload(&vec![0.1_f32; 2 * d]).expect("alias_w");
    let g_alias_b = gpu.upload(&[0.0_f32; 2]).expect("alias_b");
    let g_idx_bad = gpu.alloc_zeroed::<u32>(2).expect("idx_bad");
    let e_router = WgpuSparseRouterOps
        .sparse_router_topk_into(
            &gpu, &x1, &one_f32, &g_alias_w, &g_alias_b, &g_idx_bad, &g_alias_b, rcfg_alias,
        )
        .expect_err("router alias");
    assert!(
        e_router.to_string().contains("alias"),
        "expected alias error, got: {e_router}"
    );
    let moh_alias = MohHeadExpandConfig {
        n_heads: d,
        n_kv_heads: d,
        num_shared_heads: d,
        shared_weight_scale: 1.0,
        route_by_kv_group: false,
    };
    let rcfg_moh_alias = SparseRouterConfig {
        num_slots: 0,
        top_k: 0,
        ..rcfg_alias
    };
    let e_moh = WgpuSparseRouterOps
        .moh_router_weights_into(
            &gpu,
            &x1,
            &one_f32,
            &one_f32,
            &one_f32,
            &x1,
            rcfg_moh_alias,
            moh_alias,
        )
        .expect_err("moh alias");
    assert!(
        e_moh.to_string().contains("alias"),
        "expected alias error, got: {e_moh}"
    );
}
