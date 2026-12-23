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
