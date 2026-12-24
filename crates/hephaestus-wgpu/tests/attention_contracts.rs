//! WGPU instantiation of the shared scaled dot-product attention contract.

use hephaestus_conformance::assert_attention_contract;
use hephaestus_core::{
    AttentionForwardOperands, AttentionMask, AttentionOps, ComputeDevice, StridedView,
};
use hephaestus_wgpu::{WgpuAttentionOps, WgpuDevice};
use leto::Layout;

pub(super) fn wgpu_satisfies_the_attention_contract() {
    let Some(device) = device_or_skip() else {
        return;
    };
    assert_attention_contract(&device, &WgpuAttentionOps);
}

pub(super) fn prepared_dispatch_resets_semantic_status_after_failure() {
    let Some(device) = device_or_skip() else {
        return;
    };
    let layout = Layout::c_contiguous([1, 1, 1]).expect("scalar layout");
    let query = device.upload(&[f32::NAN]).expect("query upload");
    let finite = device.upload(&[1.0_f32]).expect("finite upload");
    let output = device.upload(&[7.0_f32]).expect("output upload");
    let weights = device.upload(&[8.0_f32]).expect("weights upload");
    let prepared = WgpuAttentionOps
        .prepare_attention_forward(
            &device,
            AttentionForwardOperands {
                query: StridedView::new(&query, &layout),
                key: StridedView::new(&finite, &layout),
                value: StridedView::new(&finite, &layout),
                mask: AttentionMask::unrestricted(),
                scale: 1.0_f32,
                output: StridedView::new(&output, &layout),
                weights: StridedView::new(&weights, &layout),
            },
        )
        .expect("prepare reusable forward");
    let error = WgpuAttentionOps
        .dispatch_attention_forward(&device, &prepared)
        .expect_err("non-finite query must fail");
    assert_eq!(
        error.to_string(),
        "invalid configuration: attention query contains a non-finite value"
    );

    device
        .queue()
        .write_buffer(query.raw(), 0, eunomia::layout::bytes_of(&1.0_f32));
    WgpuAttentionOps
        .dispatch_attention_forward(&device, &prepared)
        .expect("status reset permits corrected repeated dispatch");
    assert_download_eq(&device, &output, &[1.0]);
    assert_download_eq(&device, &weights, &[1.0]);
}

pub(super) fn zero_probability_prefix_preserves_stable_convex_output() {
    let Some(device) = device_or_skip() else {
        return;
    };
    let query_layout = Layout::c_contiguous([1, 1, 1]).expect("query layout");
    let key_layout = Layout::c_contiguous([1, 2, 1]).expect("key layout");
    let weights_layout = Layout::c_contiguous([1, 1, 2]).expect("weights layout");
    let query = device.upload(&[1.0_f32]).expect("query upload");
    let key = device.upload(&[-1_000.0_f32, 0.0]).expect("key upload");
    let value = device.upload(&[f32::MAX, 2.0]).expect("value upload");
    let output = device.upload(&[7.0_f32]).expect("output upload");
    let weights = device.upload(&[8.0_f32; 2]).expect("weights upload");

    WgpuAttentionOps
        .attention_forward_into(
            &device,
            AttentionForwardOperands {
                query: StridedView::new(&query, &query_layout),
                key: StridedView::new(&key, &key_layout),
                value: StridedView::new(&value, &key_layout),
                mask: AttentionMask::unrestricted(),
                scale: 1.0_f32,
                output: StridedView::new(&output, &query_layout),
                weights: StridedView::new(&weights, &weights_layout),
            },
        )
        .expect("underflowed zero-probability prefix is valid");
    assert_download_eq(&device, &output, &[2.0]);
    assert_download_eq(&device, &weights, &[0.0, 1.0]);
}

fn device_or_skip() -> Option<WgpuDevice> {
    super::device_or_skip()
}

fn assert_download_eq(
    device: &WgpuDevice,
    buffer: &hephaestus_wgpu::WgpuBuffer<f32>,
    expected: &[f32],
) {
    let mut actual = vec![0.0_f32; expected.len()];
    device
        .download(buffer, &mut actual)
        .expect("download result");
    assert_eq!(actual, expected);
}

fn pseudo_rand(seed: usize) -> f32 {
    let x = ((seed as u64)
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1))
        >> 33;
    ((x % 1000) as f32 / 500.0) - 1.0
}

#[allow(clippy::too_many_arguments)]
fn ref_two_tier_f64(
    q: &[f32],
    k1: &[f32],
    v1: &[f32],
    bt: Option<&[u32]>,
    k2: &[f32],
    v2: &[f32],
    cfg: hephaestus_core::FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    tier1_len: usize,
    kv2_stride: usize,
    kv2_len: usize,
) -> Vec<f32> {
    let total_len = tier1_len + kv2_len;
    let sink_end = cfg.num_sink_tokens.min(total_len);
    let win_start = match cfg.window_size {
        Some(w) => total_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + total_len.saturating_sub(win_start);
    let mut out = vec![0.0_f32; cfg.batch * cfg.n_q * cfg.d_head];
    if total_visible == 0 {
        return out;
    }
    let n_rep = cfg.n_q / cfg.n_kv;
    let scale = f64::from(cfg.scale);
    for b in 0..cfg.batch {
        for q_head in 0..cfg.n_q {
            let kv_head = q_head / n_rep;
            let qo_base = (b * cfg.n_q + q_head) * cfg.d_head;
            let kv1_base = (b * cfg.n_kv + kv_head) * cfg.kv_stride * cfg.d_head;
            let kv2_base = (b * cfg.n_kv + kv_head) * kv2_stride * cfg.d_head;
            let bt_base = (b * cfg.n_kv + kv_head) * blocks_per_head;
            let mut scores = Vec::with_capacity(total_visible);
            let mut max_s = f64::NEG_INFINITY;
            for vi in 0..total_visible {
                let pos = if vi < sink_end {
                    vi
                } else {
                    win_start + (vi - sink_end)
                };
                let (in_t1, row) = if pos < tier1_len {
                    let phys_pos = if let Some(table) = bt {
                        let phys_block = table[bt_base + pos / block_size] as usize;
                        phys_block * block_size + (pos % block_size)
                    } else {
                        pos
                    };
                    (true, kv1_base + phys_pos * cfg.d_head)
                } else {
                    (false, kv2_base + (pos - tier1_len) * cfg.d_head)
                };
                let k_sl = if in_t1 { k1 } else { k2 };
                let mut dot = 0.0_f64;
                for d in 0..cfg.d_head {
                    dot += f64::from(q[qo_base + d]) * f64::from(k_sl[row + d]);
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push((in_t1, row, s));
            }
            let mut acc = vec![0.0_f64; cfg.d_head];
            let mut sum_w = 0.0_f64;
            for &(in_t1, row, s) in &scores {
                let w = (s - max_s).exp();
                sum_w += w;
                let v_sl = if in_t1 { v1 } else { v2 };
                for d in 0..cfg.d_head {
                    acc[d] += w * f64::from(v_sl[row + d]);
                }
            }
            for d in 0..cfg.d_head {
                out[qo_base + d] = (acc[d] / sum_w) as f32;
            }
        }
    }
    out
}

pub(super) fn flash_decode_two_tier_and_paged_tail_parity() {
    use eunomia::F16;
    use hephaestus_core::{DeviceFeature, FlashAttentionDecodeOps, FlashDecodeConfig};
    use hephaestus_wgpu::WgpuFlashAttentionDecodeOps;

    let Some(device) = device_or_skip() else {
        return;
    };
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);
    let max_storage = device.limits().max_storage_buffers_per_shader_stage;

    // 1. Contiguous 2-tier cases: small, Split-K, SWA+sink crossing tier boundary,
    //    window strictly inside tier 2, kv2_len=0, kv1_len=0, and Qwen3-0.6B GQA shape.
    type TwoTierCase = (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<usize>,
        usize,
    );
    let two_tier_cases: &[TwoTierCase] = &[
        (1, 4, 2, 64, 64, 17, None, 0),      // small
        (1, 4, 2, 64, 512, 42, None, 0),     // Split-K
        (1, 4, 2, 64, 128, 30, Some(64), 4), // SWA+Sink crossing boundary
        (1, 4, 2, 64, 128, 30, Some(20), 4), // window < kv2_len with sink
        (1, 4, 2, 64, 64, 0, None, 0),       // kv2_len == 0
        (1, 4, 2, 64, 0, 24, None, 0),       // kv1_len == 0
        (1, 16, 8, 128, 72, 19, None, 0),    // Qwen3-0.6B GQA shape
        (2, 4, 2, 37, 64, 19, None, 0),      // batch > 1, non-multiple-of-32 d_head
        (1, 2, 1, 256, 32, 17, None, 0),     // d_head == 256
        (1, 4, 2, 64, 3, 20, Some(4), 6),    // sink spanning kv1_len
        (1, 4, 2, 64, 32, 16, Some(0), 0),   // empty visible window -> zeros
    ];

    for &(batch, n_q, n_kv, d_head, kv1_len, kv2_len, window_size, num_sink_tokens) in
        two_tier_cases
    {
        let kv1_stride = kv1_len + 8;
        let kv2_stride = kv2_len + 4;
        let scale = 1.0_f32 / (d_head as f32).sqrt();
        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride: kv1_stride,
            kv_len: kv1_len,
            scale,
            window_size,
            num_sink_tokens,
        };
        let q_h: Vec<f32> = (0..batch * n_q * d_head)
            .map(|i| pseudo_rand(i + 1) * 0.5)
            .collect();
        let k1_h: Vec<f32> = (0..batch * n_kv * kv1_stride * d_head)
            .map(|i| pseudo_rand(i + 1001) * 0.4)
            .collect();
        let v1_h: Vec<f32> = (0..batch * n_kv * kv1_stride * d_head)
            .map(|i| pseudo_rand(i + 2001) * 0.6)
            .collect();
        let k2_h: Vec<f32> = (0..batch * n_kv * kv2_stride * d_head)
            .map(|i| pseudo_rand(i + 3001) * 0.4)
            .collect();
        let v2_h: Vec<f32> = (0..batch * n_kv * kv2_stride * d_head)
            .map(|i| pseudo_rand(i + 4001) * 0.6)
            .collect();

        let expected = ref_two_tier_f64(
            &q_h, &k1_h, &v1_h, None, &k2_h, &v2_h, cfg, 0, 1, kv1_len, kv2_stride, kv2_len,
        );
        let q = device.upload(&q_h).expect("q");
        let k1 = device.upload(&k1_h).expect("k1");
        let v1 = device.upload(&v1_h).expect("v1");
        let k2 = device.upload(&k2_h).expect("k2");
        let v2 = device.upload(&v2_h).expect("v2");
        let out = device
            .alloc_uninitialized::<f32>(expected.len())
            .expect("out");
        WgpuFlashAttentionDecodeOps
            .flash_decode_two_tier_into(
                &device, &q, &k1, &v1, &k2, &v2, &out, cfg, kv2_stride, kv2_len,
            )
            .expect("two_tier f32");
        let got = device.download_owned(&out).expect("dl out");
        for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "two_tier f32 mismatch kv1={kv1_len} kv2={kv2_len} win={window_size:?} sink={num_sink_tokens} [{i}]: {g} vs {e}"
            );
        }

        if has_f16 && ((kv1_len == 72 && kv2_len == 19) || (kv1_len == 512 && kv2_len == 42)) {
            let q16 = device
                .upload(&q_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("q16");
            let k1_16 = device
                .upload(&k1_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("k1_16");
            let v1_16 = device
                .upload(&v1_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("v1_16");
            let k2_16 = device
                .upload(&k2_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("k2_16");
            let v2_16 = device
                .upload(&v2_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                .expect("v2_16");
            let out16 = device
                .alloc_uninitialized::<F16>(expected.len())
                .expect("out16");
            WgpuFlashAttentionDecodeOps
                .flash_decode_two_tier_into(
                    &device, &q16, &k1_16, &v1_16, &k2_16, &v2_16, &out16, cfg, kv2_stride, kv2_len,
                )
                .expect("two_tier f16");
            let got16 = device.download_owned(&out16).expect("dl out16");
            for (i, (&g, &e)) in got16.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g.to_f32() - e).abs() < 2e-2,
                    "two_tier f16 mismatch [{i}]: {} vs {e}",
                    g.to_f32()
                );
            }
        }
    }

    // Contiguous two_tier aliasing rejection (`out == k1`) with matching buffer lengths.
    {
        let alias_cfg = FlashDecodeConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 4,
            kv_stride: 1,
            kv_len: 1,
            scale: 0.5,
            window_size: None,
            num_sink_tokens: 0,
        };
        let aq = device.upload(&[1.0_f32; 4]).expect("aq");
        let ak1 = device.upload(&[1.0_f32; 4]).expect("ak1");
        let av1 = device.upload(&[1.0_f32; 4]).expect("av1");
        let ak2 = device.upload(&[1.0_f32; 4]).expect("ak2");
        let av2 = device.upload(&[1.0_f32; 4]).expect("av2");
        let alias_err = WgpuFlashAttentionDecodeOps.flash_decode_two_tier_into(
            &device, &aq, &ak1, &av1, &ak2, &av2, &ak1, alias_cfg, 1, 1,
        );
        assert!(matches!(
            alias_err,
            Err(hephaestus_core::HephaestusError::InvalidConfiguration { .. })
        ));
    }

    // 2. Paged Tier 1 + contiguous tail cases (requires >= 5 storage buffers).
    if max_storage >= 5 {
        type PagedTwoTierCase<'a> = (
            usize,
            usize,
            usize,
            &'a [u32],
            usize,
            usize,
            Option<usize>,
            usize,
        );
        let paged_cases: &[PagedTwoTierCase<'_>] = &[
            (6, 16, 40, &[3, 0, 5], 19, 24, None, 0), // non-monotonic blocks + tail
            (9, 64, 576, &[8, 2, 5, 0, 7, 1, 6, 3, 4], 25, 32, None, 0), // Split-K
            (6, 16, 40, &[3, 0, 5], 0, 8, None, 0),   // tail_len == 0
            (6, 16, 0, &[3, 0, 5], 19, 24, None, 0),  // total_paged_tokens == 0
            (6, 16, 40, &[4, 1, 2], 19, 24, Some(30), 3), // SWA + Sink crossing boundary
        ];
        for &(
            total_phys_blocks,
            block_size,
            paged_tokens,
            blocks,
            tail_len,
            tail_stride,
            window_size,
            num_sink_tokens,
        ) in paged_cases
        {
            let batch = 1_usize;
            let n_q = 4_usize;
            let n_kv = 2_usize;
            let d_head = 64_usize;
            let kv_stride = total_phys_blocks * block_size;
            let blocks_per_head = blocks.len();
            let scale = 1.0_f32 / (d_head as f32).sqrt();
            let cfg = FlashDecodeConfig {
                batch,
                n_q,
                n_kv,
                d_head,
                kv_stride,
                kv_len: paged_tokens,
                scale,
                window_size,
                num_sink_tokens,
            };
            let q_h: Vec<f32> = (0..batch * n_q * d_head)
                .map(|i| pseudo_rand(i + 11) * 0.5)
                .collect();
            let kb_h: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
                .map(|i| pseudo_rand(i + 5011) * 0.4)
                .collect();
            let vb_h: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
                .map(|i| pseudo_rand(i + 6011) * 0.6)
                .collect();
            let mut bt_h = Vec::with_capacity(batch * n_kv * blocks_per_head);
            for _ in 0..(batch * n_kv) {
                bt_h.extend_from_slice(blocks);
            }
            let kt_h: Vec<f32> = (0..batch * n_kv * tail_stride * d_head)
                .map(|i| pseudo_rand(i + 7011) * 0.4)
                .collect();
            let vt_h: Vec<f32> = (0..batch * n_kv * tail_stride * d_head)
                .map(|i| pseudo_rand(i + 8011) * 0.6)
                .collect();

            let expected = ref_two_tier_f64(
                &q_h,
                &kb_h,
                &vb_h,
                Some(&bt_h),
                &kt_h,
                &vt_h,
                cfg,
                blocks_per_head,
                block_size,
                paged_tokens,
                tail_stride,
                tail_len,
            );
            let q = device.upload(&q_h).expect("q");
            let kb = device.upload(&kb_h).expect("kb");
            let vb = device.upload(&vb_h).expect("vb");
            let bt = device.upload(&bt_h).expect("bt");
            let kt = device.upload(&kt_h).expect("kt");
            let vt = device.upload(&vt_h).expect("vt");
            let out = device
                .alloc_uninitialized::<f32>(expected.len())
                .expect("out");
            WgpuFlashAttentionDecodeOps
                .flash_decode_paged_two_tier_into(
                    &device,
                    &q,
                    &kb,
                    &vb,
                    &bt,
                    &kt,
                    &vt,
                    &out,
                    cfg,
                    blocks_per_head,
                    block_size,
                    paged_tokens,
                    tail_stride,
                    tail_len,
                )
                .expect("paged_two_tier f32");
            let got = device.download_owned(&out).expect("dl paged out");
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "paged_two_tier f32 mismatch paged={paged_tokens} tail={tail_len} [{i}]: {g} vs {e}"
                );
            }

            if has_f16 && paged_tokens == 40 && tail_len == 19 && window_size.is_none() {
                let q16 = device
                    .upload(&q_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                    .expect("q16");
                let kb16 = device
                    .upload(&kb_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                    .expect("kb16");
                let vb16 = device
                    .upload(&vb_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                    .expect("vb16");
                let kt16 = device
                    .upload(&kt_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                    .expect("kt16");
                let vt16 = device
                    .upload(&vt_h.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                    .expect("vt16");
                let out16 = device
                    .alloc_uninitialized::<F16>(expected.len())
                    .expect("out16");
                WgpuFlashAttentionDecodeOps
                    .flash_decode_paged_two_tier_into(
                        &device,
                        &q16,
                        &kb16,
                        &vb16,
                        &bt,
                        &kt16,
                        &vt16,
                        &out16,
                        cfg,
                        blocks_per_head,
                        block_size,
                        paged_tokens,
                        tail_stride,
                        tail_len,
                    )
                    .expect("paged_two_tier f16");
                let got16 = device.download_owned(&out16).expect("dl paged out16");
                for (i, (&g, &e)) in got16.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        (g.to_f32() - e).abs() < 2e-2,
                        "paged_two_tier f16 mismatch [{i}]: {} vs {e}",
                        g.to_f32()
                    );
                }

                // Aliasing rejection (out aliasing q).
                let err = WgpuFlashAttentionDecodeOps.flash_decode_paged_two_tier_into(
                    &device,
                    &q,
                    &kb,
                    &vb,
                    &bt,
                    &kt,
                    &vt,
                    &q,
                    cfg,
                    blocks_per_head,
                    block_size,
                    paged_tokens,
                    tail_stride,
                    tail_len,
                );
                assert!(matches!(
                    err,
                    Err(hephaestus_core::HephaestusError::InvalidConfiguration { .. })
                ));
            }
        }
    }
}

fn quest_ref_f64(
    q: &[f32],
    k_min: &[f32],
    k_max: &[f32],
    cfg: hephaestus_core::QuestSelectConfig,
) -> Vec<u32> {
    let bph = cfg.blocks_per_head();
    let bh = cfg.batch * cfg.n_kv;
    let mut out = vec![0_u32; bh * bph];
    if bh == 0 || bph == 0 || cfg.d_head == 0 {
        return out;
    }
    let sink_end = cfg.num_sink_blocks.min(cfg.num_blocks);
    let recent_start = cfg
        .num_blocks
        .saturating_sub(cfg.num_recent_blocks)
        .max(sink_end);
    let middle_avail = recent_start - sink_end;
    let middle_pick = cfg.top_k_blocks.min(middle_avail);
    let n_rep = cfg.n_q / cfg.n_kv;

    let max_nan = |a: f64, b: f64| -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else if a >= b {
            a
        } else {
            b
        }
    };
    let score_cmp = |a: (f64, usize), b: (f64, usize)| -> core::cmp::Ordering {
        match (a.0.is_nan(), b.0.is_nan()) {
            (true, true) => a.1.cmp(&b.1),
            (true, false) => core::cmp::Ordering::Greater,
            (false, true) => core::cmp::Ordering::Less,
            (false, false) => {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            }
        }
    };

    if middle_pick == 0 || middle_pick == middle_avail {
        for g in 0..bh {
            let base = g * bph;
            for blk in 0..sink_end {
                out[base + blk] = u32::try_from(blk).expect("u32");
            }
            for mi in 0..middle_pick {
                out[base + sink_end + mi] = u32::try_from(sink_end + mi).expect("u32");
            }
            for ri in recent_start..cfg.num_blocks {
                out[base + sink_end + middle_pick + (ri - recent_start)] =
                    u32::try_from(ri).expect("u32");
            }
        }
        return out;
    }

    let score_bh = |g: usize, blk: usize| -> f64 {
        let b = g / cfg.n_kv;
        let kv_head = g % cfg.n_kv;
        let k_base = (g * cfg.num_blocks + blk) * cfg.d_head;
        let mut best_rep = f64::NEG_INFINITY;
        for r in 0..n_rep {
            let q_head = kv_head * n_rep + r;
            let q_base = (b * cfg.n_q + q_head) * cfg.d_head;
            let mut dot = 0.0_f64;
            for d in 0..cfg.d_head {
                let qv = f64::from(q[q_base + d]);
                dot += max_nan(
                    qv * f64::from(k_min[k_base + d]),
                    qv * f64::from(k_max[k_base + d]),
                );
            }
            best_rep = if r == 0 { dot } else { max_nan(best_rep, dot) };
        }
        best_rep
    };

    if cfg.per_kv_head {
        for g in 0..bh {
            let mut ranked: Vec<(f64, usize)> = (sink_end..recent_start)
                .map(|blk| (score_bh(g, blk), blk))
                .collect();
            ranked.sort_by(|&a, &b| score_cmp(a, b));
            let mut picked: Vec<usize> = ranked.iter().take(middle_pick).map(|&(_, i)| i).collect();
            picked.sort_unstable();
            let base = g * bph;
            for blk in 0..sink_end {
                out[base + blk] = u32::try_from(blk).expect("u32");
            }
            for (mi, &blk) in picked.iter().enumerate() {
                out[base + sink_end + mi] = u32::try_from(blk).expect("u32");
            }
            for ri in recent_start..cfg.num_blocks {
                out[base + sink_end + middle_pick + (ri - recent_start)] =
                    u32::try_from(ri).expect("u32");
            }
        }
    } else {
        let mut ranked: Vec<(f64, usize)> = (sink_end..recent_start)
            .map(|blk| {
                let mut total = 0.0_f64;
                for g in 0..bh {
                    total += score_bh(g, blk);
                }
                (total, blk)
            })
            .collect();
        ranked.sort_by(|&a, &b| score_cmp(a, b));
        let mut picked: Vec<usize> = ranked.iter().take(middle_pick).map(|&(_, i)| i).collect();
        picked.sort_unstable();
        for g in 0..bh {
            let base = g * bph;
            for blk in 0..sink_end {
                out[base + blk] = u32::try_from(blk).expect("u32");
            }
            for (mi, &blk) in picked.iter().enumerate() {
                out[base + sink_end + mi] = u32::try_from(blk).expect("u32");
            }
            for ri in recent_start..cfg.num_blocks {
                out[base + sink_end + middle_pick + (ri - recent_start)] =
                    u32::try_from(ri).expect("u32");
            }
        }
    }
    out
}

/// Live parity tests for zero-D2H fused & 2-stage GPU Quest block selection
/// (`f32` and `F16`), covering Qwen3-0.6B shape, odd `d_head = 37`, tie-breaking,
/// `NaN` below `-inf`, `middle_avail > 1024` 2-stage fallback, pinned fast paths,
/// and aliasing rejection.
pub(super) fn quest_select_blocks_parity_and_2stage_fallback() {
    use eunomia::F16;
    use hephaestus_core::{DeviceFeature, FlashAttentionDecodeOps, QuestSelectConfig};
    use hephaestus_wgpu::WgpuFlashAttentionDecodeOps;

    let Some(device) = super::device_or_skip() else {
        return;
    };
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);

    let run_case = |cfg: QuestSelectConfig, use_ties: bool| {
        let bph = cfg.blocks_per_head();
        let q_len = cfg.batch * cfg.n_q * cfg.d_head;
        let k_len = cfg.batch * cfg.n_kv * cfg.num_blocks * cfg.d_head;
        let out_len = cfg.batch * cfg.n_kv * bph;

        let q_f32: Vec<f32> = if use_ties {
            vec![0.5_f32; q_len]
        } else {
            (0..q_len)
                .map(|i| (((i * 37 + 11) % 23) as f32 - 11.0) * 0.125)
                .collect()
        };
        let k_min_f32: Vec<f32> = if use_ties {
            vec![1.0_f32; k_len]
        } else {
            (0..k_len)
                .map(|i| (((i * 19 + 7) % 17) as f32 - 8.0) * 0.0625)
                .collect()
        };
        let k_max_f32: Vec<f32> = if use_ties {
            vec![1.0_f32; k_len]
        } else {
            k_min_f32
                .iter()
                .enumerate()
                .map(|(i, &lo)| lo + (((i * 13 + 3) % 9) as f32) * 0.0625)
                .collect()
        };

        // Exact f32 parity vs f64 reference.
        let expected_f32 = quest_ref_f64(&q_f32, &k_min_f32, &k_max_f32, cfg);
        let q_buf = device.upload(&q_f32).expect("q_buf");
        let k_min_buf = device.upload(&k_min_f32).expect("k_min_buf");
        let k_max_buf = device.upload(&k_max_f32).expect("k_max_buf");
        let out_buf = device.alloc_zeroed::<u32>(out_len).expect("out_buf");
        WgpuFlashAttentionDecodeOps
            .quest_select_blocks_into(&device, &q_buf, &k_min_buf, &k_max_buf, &out_buf, cfg)
            .expect("quest f32");
        let got_f32 = device.download_owned(&out_buf).expect("dl quest f32");
        assert_eq!(got_f32, expected_f32, "quest f32 mismatch for {cfg:?}");

        // F16 parity using F16-quantized values for reference so ties match identically.
        if has_f16 {
            let q_16: Vec<F16> = q_f32.iter().copied().map(F16::from_f32).collect();
            let k_min_16: Vec<F16> = k_min_f32.iter().copied().map(F16::from_f32).collect();
            let k_max_16: Vec<F16> = k_max_f32.iter().copied().map(F16::from_f32).collect();
            let q_16_f32: Vec<f32> = q_16.iter().map(|x| x.to_f32()).collect();
            let k_min_16_f32: Vec<f32> = k_min_16.iter().map(|x| x.to_f32()).collect();
            let k_max_16_f32: Vec<f32> = k_max_16.iter().map(|x| x.to_f32()).collect();
            let expected_16 = quest_ref_f64(&q_16_f32, &k_min_16_f32, &k_max_16_f32, cfg);
            let q16_buf = device.upload(&q_16).expect("q16_buf");
            let kmin16_buf = device.upload(&k_min_16).expect("kmin16_buf");
            let kmax16_buf = device.upload(&k_max_16).expect("kmax16_buf");
            let out16_buf = device.alloc_zeroed::<u32>(out_len).expect("out16_buf");
            WgpuFlashAttentionDecodeOps
                .quest_select_blocks_into(
                    &device,
                    &q16_buf,
                    &kmin16_buf,
                    &kmax16_buf,
                    &out16_buf,
                    cfg,
                )
                .expect("quest f16");
            let got_16 = device.download_owned(&out16_buf).expect("dl quest f16");
            assert_eq!(got_16, expected_16, "quest f16 mismatch for {cfg:?}");
        }
    };

    // 1. Qwen3-0.6B shape (batch=2, n_q=16, n_kv=8, d_head=128), both modes.
    for per_kv_head in [false, true] {
        run_case(
            QuestSelectConfig {
                batch: 2,
                n_q: 16,
                n_kv: 8,
                d_head: 128,
                num_blocks: 32,
                top_k_blocks: 6,
                num_sink_blocks: 2,
                num_recent_blocks: 3,
                per_kv_head,
            },
            false,
        );
    }

    // 2. Non-multiple-of-32 head dim (d_head = 37), both modes.
    for per_kv_head in [false, true] {
        run_case(
            QuestSelectConfig {
                batch: 2,
                n_q: 4,
                n_kv: 2,
                d_head: 37,
                num_blocks: 24,
                top_k_blocks: 5,
                num_sink_blocks: 1,
                num_recent_blocks: 2,
                per_kv_head,
            },
            false,
        );
    }

    // 3. Exact tie-breaking (lowest block index wins).
    run_case(
        QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 8,
            num_blocks: 12,
            top_k_blocks: 4,
            num_sink_blocks: 2,
            num_recent_blocks: 2,
            per_kv_head: true,
        },
        true,
    );

    // 4. NaN ranks strictly below -inf (positive finite q = 1.0 so q * -inf == -inf, NOT NaN).
    {
        for per_kv_head in [true, false] {
            let nan_cfg = QuestSelectConfig {
                batch: if per_kv_head { 1 } else { 2 },
                n_q: if per_kv_head { 2 } else { 4 },
                n_kv: if per_kv_head { 1 } else { 2 },
                d_head: 1,
                num_blocks: 6,
                top_k_blocks: 3,
                num_sink_blocks: 1,
                num_recent_blocks: 1,
                per_kv_head,
            };
            let bh = nan_cfg.batch * nan_cfg.n_kv;
            let q_nan = vec![1.0_f32; nan_cfg.batch * nan_cfg.n_q];
            let mut k_min_nan = vec![0.0_f32; bh * 6];
            let mut k_max_nan = vec![0.0_f32; bh * 6];
            for g in 0..bh {
                let base = g * 6;
                k_min_nan[base + 3] = 1.0;
                k_max_nan[base + 3] = 1.0;
                k_min_nan[base + 4] = 2.0;
                k_max_nan[base + 4] = 2.0;
            }
            // Middle block 1 = NaN, middle block 2 = -inf, blocks 3 & 4 finite.
            // In per_kv_head = false, head 0 poisons global sum of block 1 -> NaN
            // and block 2 -> -inf.
            k_min_nan[1] = f32::NAN;
            k_max_nan[1] = 100.0;
            k_min_nan[2] = f32::NEG_INFINITY;
            k_max_nan[2] = f32::NEG_INFINITY;

            let expected: Vec<u32> = [0_u32, 2, 3, 4, 5].repeat(bh);
            assert_eq!(
                quest_ref_f64(&q_nan, &k_min_nan, &k_max_nan, nan_cfg),
                expected
            );

            let q_b = device.upload(&q_nan).expect("q_nan");
            let kmin_b = device.upload(&k_min_nan).expect("k_min_nan");
            let kmax_b = device.upload(&k_max_nan).expect("k_max_nan");
            let out_b = device.alloc_zeroed::<u32>(expected.len()).expect("out_nan");
            WgpuFlashAttentionDecodeOps
                .quest_select_blocks_into(&device, &q_b, &kmin_b, &kmax_b, &out_b, nan_cfg)
                .expect("quest nan f32");
            let got = device.download_owned(&out_b).expect("dl quest nan f32");
            assert_eq!(
                got, expected,
                "NaN block 1 must be excluded and -inf block 2 included (per_kv_head={per_kv_head})"
            );

            if has_f16 {
                let q16_b = device
                    .upload(&q_nan.iter().copied().map(F16::from_f32).collect::<Vec<_>>())
                    .expect("q_nan_16");
                let kmin16_b = device
                    .upload(
                        &k_min_nan
                            .iter()
                            .copied()
                            .map(F16::from_f32)
                            .collect::<Vec<_>>(),
                    )
                    .expect("kmin_nan_16");
                let kmax16_b = device
                    .upload(
                        &k_max_nan
                            .iter()
                            .copied()
                            .map(F16::from_f32)
                            .collect::<Vec<_>>(),
                    )
                    .expect("kmax_nan_16");
                let out16_b = device
                    .alloc_zeroed::<u32>(expected.len())
                    .expect("out_nan_16");
                WgpuFlashAttentionDecodeOps
                    .quest_select_blocks_into(
                        &device, &q16_b, &kmin16_b, &kmax16_b, &out16_b, nan_cfg,
                    )
                    .expect("quest nan f16");
                let got16 = device.download_owned(&out16_b).expect("dl quest nan f16");
                assert_eq!(
                    got16, expected,
                    "F16 NaN block 1 must be excluded and -inf block 2 included (per_kv_head={per_kv_head})"
                );
            }
        }
    }

    // 4b. -0.0 vs +0.0 tie-breaking, all-NaN, and all--inf tie-breaking (lowest index wins).
    {
        let edge_cfg = QuestSelectConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 1,
            num_blocks: 6,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        };
        let q_b = device.upload(&[1.0_f32]).expect("q_edge");
        for (label, k_vals) in [
            ("-0.0 vs +0.0 tie", vec![0.0_f32, 0.0, -0.0, -0.0, 0.0, 0.0]),
            (
                "all-NaN tie",
                vec![0.0_f32, f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.0],
            ),
            (
                "all--inf tie",
                vec![
                    0.0_f32,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    0.0,
                ],
            ),
        ] {
            let k_b = device.upload(&k_vals).expect("k_edge");
            let out_b = device.alloc_zeroed::<u32>(4).expect("out_edge");
            WgpuFlashAttentionDecodeOps
                .quest_select_blocks_into(&device, &q_b, &k_b, &k_b, &out_b, edge_cfg)
                .expect("quest edge");
            assert_eq!(
                device.download_owned(&out_b).expect("dl edge"),
                vec![0_u32, 1, 2, 5],
                "{label} must break ties by lowest block index"
            );
        }
    }

    // 5. Pinned fast paths: top_k = 0 and all_selected.
    run_case(
        QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 16,
            num_blocks: 10,
            top_k_blocks: 0,
            num_sink_blocks: 2,
            num_recent_blocks: 3,
            per_kv_head: false,
        },
        false,
    );
    run_case(
        QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 16,
            num_blocks: 10,
            top_k_blocks: 20,
            num_sink_blocks: 2,
            num_recent_blocks: 3,
            per_kv_head: true,
        },
        false,
    );

    // 5b. Extra shape & boundary coverage: d_head = 256 (d_cap = 8),
    // middle_avail = 1024 (exact fused/2-stage boundary), middle_pick = 1,
    // sink_end = 0, num_recent_blocks = 0.
    run_case(
        QuestSelectConfig {
            batch: 1,
            n_q: 2,
            n_kv: 1,
            d_head: 256,
            num_blocks: 16,
            top_k_blocks: 4,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        },
        false,
    );
    run_case(
        QuestSelectConfig {
            batch: 1,
            n_q: 4,
            n_kv: 2,
            d_head: 16,
            num_blocks: 1026,
            top_k_blocks: 4,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        },
        false,
    );
    run_case(
        QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 32,
            num_blocks: 10,
            top_k_blocks: 1,
            num_sink_blocks: 0,
            num_recent_blocks: 0,
            per_kv_head: false,
        },
        false,
    );

    // 6. 2-stage fallback (middle_avail = 1028 > 1024), both modes.
    for per_kv_head in [false, true] {
        run_case(
            QuestSelectConfig {
                batch: 1,
                n_q: 4,
                n_kv: 2,
                d_head: 16,
                num_blocks: 1030,
                top_k_blocks: 4,
                num_sink_blocks: 1,
                num_recent_blocks: 1,
                per_kv_head,
            },
            false,
        );
    }
}

fn ref_invert_unit_lower_tri_f64(a: &[f64], batch: usize, n: usize) -> Vec<f64> {
    let nn = n * n;
    let mut out = vec![0.0_f64; batch * nn];
    let mut col_buf = vec![0.0_f64; n];
    for b in 0..batch {
        let base = b * nn;
        for col in 0..n {
            for v in col_buf.iter_mut().take(col) {
                *v = 0.0;
            }
            col_buf[col] = 1.0;
            for r in (col + 1)..n {
                let mut acc = 0.0_f64;
                let row_base = base + r * n;
                for (k, &tk) in col_buf.iter().enumerate().take(r).skip(col) {
                    acc += a[row_base + k] * tk;
                }
                col_buf[r] = -acc;
            }
            for (r, &val) in col_buf.iter().enumerate() {
                out[base + r * n + col] = val;
            }
        }
    }
    out
}

pub(super) fn linear_attn_invert_unit_lower_tri_parity_and_edges() {
    use eunomia::F16;
    use hephaestus_core::{DeviceFeature, HephaestusError, LinearAttentionOps};
    use hephaestus_wgpu::WgpuLinearAttentionOps;

    let Some(device) = device_or_skip() else {
        return;
    };
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);

    // 1. Error checks: aliasing (including zero-dim) and n > 64.
    let small = device.upload(&[1.0_f32; 4]).expect("small");
    assert!(matches!(
        WgpuLinearAttentionOps.invert_unit_lower_tri_into(&device, &small, &small, 1, 2),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
    let empty_a = device.alloc_uninitialized::<f32>(0).expect("empty a");
    let empty_o = device.alloc_uninitialized::<f32>(0).expect("empty o");
    assert!(matches!(
        WgpuLinearAttentionOps.invert_unit_lower_tri_into(&device, &empty_a, &empty_a, 0, 0),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
    assert!(
        WgpuLinearAttentionOps
            .invert_unit_lower_tri_into(&device, &empty_a, &empty_o, 0, 4)
            .is_ok()
    );
    assert!(
        WgpuLinearAttentionOps
            .invert_unit_lower_tri_into(&device, &empty_a, &empty_o, 8, 0)
            .is_ok()
    );
    let too_big_a = device.alloc_uninitialized::<f32>(65 * 65).expect("65x65 a");
    let too_big_o = device.alloc_uninitialized::<f32>(65 * 65).expect("65x65 o");
    assert!(matches!(
        WgpuLinearAttentionOps.invert_unit_lower_tri_into(&device, &too_big_a, &too_big_o, 1, 65),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));

    // 2. Parity across sizes and batch counts, including garbage diag/upper
    //    and collinear 0.99 / alternating-sign matrices.
    let garbage = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e9, -777.0];
    for &batch in &[1_usize, 128] {
        for &n in &[1_usize, 2, 4, 17, 32, 48, 64] {
            let nn = n * n;
            let mut a_f32 = vec![0.0_f32; batch * nn];
            for b in 0..batch {
                let base = b * nn;
                for r in 0..n {
                    for c in 0..n {
                        let val = if r > c {
                            match b % 4 {
                                0 => 0.99_f32,
                                1 => {
                                    if (r + c) % 2 == 0 {
                                        0.99_f32
                                    } else {
                                        -0.99_f32
                                    }
                                }
                                _ => pseudo_rand(b * 4099 + r * 67 + c + 1) * 0.2,
                            }
                        } else {
                            // Diagonal and strict upper triangle must be strictly ignored.
                            garbage[(b + r + c) % garbage.len()]
                        };
                        a_f32[base + r * n + c] = val;
                    }
                }
            }
            let a_f64: Vec<f64> = a_f32.iter().map(|&v| f64::from(v)).collect();
            let expected = ref_invert_unit_lower_tri_f64(&a_f64, batch, n);

            let a_buf = device.upload(&a_f32).expect("upload a_f32");
            // Pre-fill output with a non-zero sentinel so skipped upper-triangle
            // zero writes cannot hide behind freshly zeroed pages.
            let out_buf = device
                .upload(&vec![-999.0_f32; batch * nn])
                .expect("upload out_f32 sentinel");
            WgpuLinearAttentionOps
                .invert_unit_lower_tri_into(&device, &a_buf, &out_buf, batch, n)
                .expect("gpu trinv f32");
            let got = device.download_owned(&out_buf).expect("dl out_f32");

            for b in 0..batch {
                let base = b * nn;
                for r in 0..n {
                    for c in 0..n {
                        let g = got[base + r * n + c];
                        let e = expected[base + r * n + c] as f32;
                        if r < c {
                            assert_eq!(
                                g, 0.0,
                                "strict upper must be exact 0.0 (batch={batch}, n={n}, b={b}, r={r}, c={c})"
                            );
                        } else if r == c {
                            assert_eq!(
                                g, 1.0,
                                "diag must be exact 1.0 (batch={batch}, n={n}, b={b}, r={r})"
                            );
                        } else {
                            assert!(
                                g.is_finite() && (g - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                                "f32 mismatch (batch={batch}, n={n}, b={b}, r={r}, c={c}): got={g} exp={e}"
                            );
                        }
                    }
                }
                // Check L * T == I residual on both b == 0 (0.99) and b == 1 (alternating +-0.99).
                if b == 0 || b == 1 {
                    let mut max_res = 0.0_f64;
                    for r in 0..n {
                        for c in 0..n {
                            let mut sum = 0.0_f64;
                            for k in 0..n {
                                let l_rk = if r == k {
                                    1.0
                                } else if r > k {
                                    a_f64[base + r * n + k]
                                } else {
                                    0.0
                                };
                                sum += l_rk * f64::from(got[base + k * n + c]);
                            }
                            let id = if r == c { 1.0 } else { 0.0 };
                            max_res = max_res.max((sum - id).abs());
                        }
                    }
                    assert!(
                        max_res < 1e-4,
                        "L*T residual too large (batch={batch}, n={n}): {max_res}"
                    );
                }
            }

            if has_f16 && (batch == 1 || n == 1 || n == 17 || n == 32 || n == 64) {
                let a_f16: Vec<F16> = a_f32.iter().map(|&v| F16::from_f32(v)).collect();
                let a_f16_as_f64: Vec<f64> = a_f16.iter().map(|v| f64::from(v.to_f32())).collect();
                let exp_f16 = ref_invert_unit_lower_tri_f64(&a_f16_as_f64, batch, n);
                let a16_buf = device.upload(&a_f16).expect("upload a_f16");
                let out16_buf = device
                    .upload(&vec![F16::from_f32(-999.0); batch * nn])
                    .expect("upload out_f16 sentinel");
                WgpuLinearAttentionOps
                    .invert_unit_lower_tri_into(&device, &a16_buf, &out16_buf, batch, n)
                    .expect("gpu trinv f16");
                let got16 = device.download_owned(&out16_buf).expect("dl out_f16");
                for b in 0..batch {
                    let base = b * nn;
                    for r in 0..n {
                        for c in 0..n {
                            let g = got16[base + r * n + c].to_f32();
                            let e = exp_f16[base + r * n + c] as f32;
                            if r < c {
                                assert_eq!(g, 0.0, "f16 strict upper must be 0.0");
                            } else if r == c {
                                assert_eq!(g, 1.0, "f16 diag must be 1.0");
                            } else {
                                assert!(
                                    g.is_finite() && (g - e).abs() <= 2e-3 + 2e-3 * e.abs(),
                                    "f16 mismatch (batch={batch}, n={n}, b={b}, r={r}, c={c}): got={g} exp={e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Repeated batched dispatches hit BindGroupCache.
    let batch = 4_usize;
    let n = 32_usize;
    let a_buf = device
        .upload(&vec![0.1_f32; batch * n * n])
        .expect("cache a");
    let out_buf = device
        .alloc_uninitialized::<f32>(batch * n * n)
        .expect("cache out");
    let before = device.bind_group_cache_stats();
    device
        .with_batch(|dev| {
            WgpuLinearAttentionOps.invert_unit_lower_tri_into(dev, &a_buf, &out_buf, batch, n)?;
            WgpuLinearAttentionOps.invert_unit_lower_tri_into(dev, &a_buf, &out_buf, batch, n)?;
            Ok(())
        })
        .expect("batched trinv");
    let after = device.bind_group_cache_stats();
    assert!(
        after.hits > before.hits,
        "expected trinv BindGroupCache hit: before={before:?} after={after:?}"
    );

    // 4. Lightweight 2D-dispatch test (batch = 65_536 > 65_535, n = 2 => grid_y = 2).
    let batch_2d = 65_536_usize;
    let mut a_2d = vec![0.0_f32; batch_2d * 4];
    for b in 0..batch_2d {
        let base = b * 4;
        let l10 = (((b % 17) as f32) - 8.0) * 0.1;
        a_2d[base] = f32::NAN;
        a_2d[base + 1] = -777.0;
        a_2d[base + 2] = l10;
        a_2d[base + 3] = f32::INFINITY;
    }
    let a_2d_buf = device.upload(&a_2d).expect("upload a_2d");
    let out_2d_buf = device
        .upload(&vec![-999.0_f32; batch_2d * 4])
        .expect("upload out_2d sentinel");
    WgpuLinearAttentionOps
        .invert_unit_lower_tri_into(&device, &a_2d_buf, &out_2d_buf, batch_2d, 2)
        .expect("2d dispatch trinv");
    let got_2d = device.download_owned(&out_2d_buf).expect("dl out_2d");
    for &b in &[0_usize, 65_534, 65_535] {
        let base = b * 4;
        let exp_l10 = -a_2d[base + 2];
        assert_eq!(got_2d[base], 1.0, "2d diag[0,0] at b={b}");
        assert_eq!(got_2d[base + 1], 0.0, "2d upper[0,1] at b={b}");
        assert!(
            (got_2d[base + 2] - exp_l10).abs() < 1e-6,
            "2d lower[1,0] at b={b}: {} vs {exp_l10}",
            got_2d[base + 2]
        );
        assert_eq!(got_2d[base + 3], 1.0, "2d diag[1,1] at b={b}");
    }
}
