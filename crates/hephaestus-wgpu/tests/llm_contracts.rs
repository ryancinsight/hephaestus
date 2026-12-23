//! Differential live-Metal/WGPU contract tests for zero-readback parallel
//! `EmbeddingOps::gather_into_unchecked` and fused `RmsNormOps`,
//! `RotaryEmbeddingOps`, and `SwiGluOps` (both `f32` and `F16`, including
//! inside `with_batch` and in-place execution).

use super::device_features::device_with_optional_features;
use eunomia::F16;
use hephaestus_core::{
    ComputeDevice, DeviceFeature, EmbeddingOps, RmsNormOps, RotaryEmbeddingOps, SwiGluOps,
};
use hephaestus_wgpu::{
    WgpuDevice, WgpuEmbeddingOps, WgpuRmsNormOps, WgpuRotaryEmbeddingOps, WgpuSwiGluOps,
};

fn ref_rms_norm(x: &[f32], w: &[f32], rows: usize, hidden: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * hidden];
    for r in 0..rows {
        let base = r * hidden;
        let sum_sq: f32 = x[base..base + hidden].iter().map(|v| v * v).sum();
        let scale = 1.0_f32 / (sum_sq / hidden as f32 + eps).sqrt();
        for d in 0..hidden {
            out[base + d] = x[base + d] * scale * w[d];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn ref_rope(
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Vec<f32> {
    let half = head_dim / 2;
    let mut out = vec![0.0_f32; x.len()];
    for bh in 0..(batch * heads) {
        for s in 0..seq_len {
            let row = (bh * seq_len + s) * head_dim;
            let tbl = (pos_offset + s) * half;
            for d in 0..half {
                let x0 = x[row + d];
                let x1 = x[row + d + half];
                let c = cos[tbl + d];
                let sn = sin[tbl + d];
                out[row + d] = x0 * c - x1 * sn;
                out[row + d + half] = x0 * sn + x1 * c;
            }
        }
    }
    out
}

fn ref_swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let e = (-g.abs()).exp();
            let sig = if g >= 0.0 {
                1.0 / (1.0 + e)
            } else {
                e / (1.0 + e)
            };
            let silu = if g < -f32::MAX { -0.0 } else { g * sig };
            silu * u
        })
        .collect()
}

fn acquire_llm_device() -> Option<WgpuDevice> {
    device_with_optional_features(
        "hephaestus-llm-contracts",
        &[DeviceFeature::ShaderF16, DeviceFeature::Subgroups],
    )
}

pub(super) fn llm_fused_ops_and_unchecked_gather_parity_on_metal() {
    let Some(device) = acquire_llm_device() else {
        return;
    };
    let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);

    // 1. EmbeddingOps::gather_into_unchecked (vec4 dim=8 and scalar dim=5)
    for (num_emb, dim, idxs) in [
        (16_usize, 8_usize, vec![3_u32, 0, 15, 7, 3]),
        (10_usize, 5_usize, vec![9_u32, 2, 0, 4]),
    ] {
        let table_f32: Vec<f32> = (0..num_emb * dim).map(|i| i as f32 * 0.25 - 2.0).collect();
        let expected: Vec<f32> = idxs
            .iter()
            .flat_map(|&idx| {
                table_f32[idx as usize * dim..(idx as usize + 1) * dim]
                    .iter()
                    .copied()
            })
            .collect();
        let tbl_b = device.upload(&table_f32).expect("emb tbl");
        let idx_b = device.upload(&idxs).expect("emb idx");
        let out_b = device.alloc_zeroed::<f32>(expected.len()).expect("emb out");
        device
            .with_batch(|dev| {
                WgpuEmbeddingOps.gather_into_unchecked(dev, &tbl_b, num_emb, dim, &idx_b, &out_b)
            })
            .expect("f32 unchecked gather");
        assert_eq!(device.download_owned(&out_b).expect("dl"), expected);

        if has_f16 {
            let table_h: Vec<F16> = table_f32.iter().copied().map(F16::from_f32).collect();
            let tbl_hb = device.upload(&table_h).expect("emb h tbl");
            let out_hb = device
                .alloc_zeroed::<F16>(expected.len())
                .expect("emb h out");
            device
                .with_batch(|dev| {
                    WgpuEmbeddingOps
                        .gather_into_unchecked(dev, &tbl_hb, num_emb, dim, &idx_b, &out_hb)
                })
                .expect("f16 unchecked gather");
            let got_h: Vec<f32> = device
                .download_owned(&out_hb)
                .expect("dl h")
                .into_iter()
                .map(F16::to_f32)
                .collect();
            assert_eq!(got_h, expected);
        }
    }

    // 2. RmsNormOps (vec4 hidden=128 and scalar hidden=67) + in-place + with_batch
    let eps = 1e-5_f32;
    for (rows, hidden) in [(3_usize, 128_usize), (2, 67)] {
        let x_f32: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i * 13 + 7) % 31) as f32 * 0.1 - 1.5)
            .collect();
        let w_f32: Vec<f32> = (0..hidden)
            .map(|i| ((i * 5 + 3) % 17) as f32 * 0.1 + 0.5)
            .collect();
        let expected = ref_rms_norm(&x_f32, &w_f32, rows, hidden, eps);

        let x_b = device.upload(&x_f32).expect("rms x");
        let w_b = device.upload(&w_f32).expect("rms w");
        let out_b = device.alloc_zeroed::<f32>(rows * hidden).expect("rms out");
        device
            .with_batch(|dev| {
                WgpuRmsNormOps.rms_norm_into(dev, &x_b, &w_b, &out_b, rows, hidden, eps)?;
                // In-place check inside same batch
                WgpuRmsNormOps.rms_norm_into(dev, &x_b, &w_b, &x_b, rows, hidden, eps)
            })
            .expect("f32 rms norm");
        for (i, (g, e)) in device
            .download_owned(&out_b)
            .expect("dl rms")
            .iter()
            .zip(&expected)
            .enumerate()
        {
            assert!(
                (g - e).abs() < 1e-5,
                "f32 rms hidden={hidden} i={i}: {g} vs {e}"
            );
        }
        assert_eq!(
            device.download_owned(&x_b).expect("dl rms inplace"),
            device.download_owned(&out_b).expect("dl rms out")
        );

        if has_f16 {
            let x_h: Vec<F16> = x_f32.iter().copied().map(F16::from_f32).collect();
            let w_h: Vec<F16> = w_f32.iter().copied().map(F16::from_f32).collect();
            let exp_h = ref_rms_norm(
                &x_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
                &w_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
                rows,
                hidden,
                eps,
            );
            let x_hb = device.upload(&x_h).expect("rms h x");
            let w_hb = device.upload(&w_h).expect("rms h w");
            let out_hb = device
                .alloc_zeroed::<F16>(rows * hidden)
                .expect("rms h out");
            device
                .with_batch(|dev| {
                    WgpuRmsNormOps.rms_norm_into(dev, &x_hb, &w_hb, &out_hb, rows, hidden, eps)
                })
                .expect("f16 rms norm");
            for (i, (g, e)) in device
                .download_owned(&out_hb)
                .expect("dl rms h")
                .iter()
                .zip(&exp_h)
                .enumerate()
            {
                let tol = 0.01 + 0.005 * e.abs();
                assert!(
                    (g.to_f32() - e).abs() < tol,
                    "f16 rms hidden={hidden} i={i}: {} vs {e}",
                    g.to_f32()
                );
            }
        }
    }

    // 3. RotaryEmbeddingOps (NeoX half-rotated, pos_offset > 0, in-place safe)
    let (batch, heads, seq_len, head_dim, pos_offset) =
        (2_usize, 3_usize, 4_usize, 16_usize, 5_usize);
    let max_seq = pos_offset + seq_len + 2;
    let half = head_dim / 2;
    let x_len = batch * heads * seq_len * head_dim;
    let x_f32: Vec<f32> = (0..x_len).map(|i| (i % 19) as f32 * 0.15 - 1.2).collect();
    let cos_f32: Vec<f32> = (0..max_seq * half)
        .map(|i| (i as f32 * 0.17).cos())
        .collect();
    let sin_f32: Vec<f32> = (0..max_seq * half)
        .map(|i| (i as f32 * 0.17).sin())
        .collect();
    let exp_rope = ref_rope(
        &x_f32, &cos_f32, &sin_f32, batch, heads, seq_len, head_dim, pos_offset,
    );

    let x_b = device.upload(&x_f32).expect("rope x");
    let c_b = device.upload(&cos_f32).expect("rope c");
    let s_b = device.upload(&sin_f32).expect("rope s");
    let out_b = device.alloc_zeroed::<f32>(x_len).expect("rope out");
    device
        .with_batch(|dev| {
            WgpuRotaryEmbeddingOps.rope_into(
                dev, &x_b, &c_b, &s_b, &out_b, batch, heads, seq_len, head_dim, pos_offset,
            )?;
            WgpuRotaryEmbeddingOps.rope_into(
                dev, &x_b, &c_b, &s_b, &x_b, batch, heads, seq_len, head_dim, pos_offset,
            )
        })
        .expect("f32 rope");
    for (i, (g, e)) in device
        .download_owned(&out_b)
        .expect("dl rope")
        .iter()
        .zip(&exp_rope)
        .enumerate()
    {
        assert!((g - e).abs() < 1e-5, "f32 rope i={i}: {g} vs {e}");
    }
    assert_eq!(
        device.download_owned(&x_b).expect("dl rope inplace"),
        device.download_owned(&out_b).expect("dl rope out")
    );

    if has_f16 {
        let x_h: Vec<F16> = x_f32.iter().copied().map(F16::from_f32).collect();
        let c_h: Vec<F16> = cos_f32.iter().copied().map(F16::from_f32).collect();
        let s_h: Vec<F16> = sin_f32.iter().copied().map(F16::from_f32).collect();
        let exp_h = ref_rope(
            &x_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
            &c_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
            &s_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
            batch,
            heads,
            seq_len,
            head_dim,
            pos_offset,
        );
        let x_hb = device.upload(&x_h).expect("rope h x");
        let c_hb = device.upload(&c_h).expect("rope h c");
        let s_hb = device.upload(&s_h).expect("rope h s");
        let out_hb = device.alloc_zeroed::<F16>(x_len).expect("rope h out");
        device
            .with_batch(|dev| {
                WgpuRotaryEmbeddingOps.rope_into(
                    dev, &x_hb, &c_hb, &s_hb, &out_hb, batch, heads, seq_len, head_dim, pos_offset,
                )
            })
            .expect("f16 rope");
        for (i, (g, e)) in device
            .download_owned(&out_hb)
            .expect("dl rope h")
            .iter()
            .zip(&exp_h)
            .enumerate()
        {
            assert!(
                (g.to_f32() - e).abs() < 0.01,
                "f16 rope i={i}: {} vs {e}",
                g.to_f32()
            );
        }
    }

    // 4. SwiGluOps (vec4 len=128 and scalar len=67) + extreme tail values + with_batch
    for len in [128_usize, 67_usize] {
        let mut gate_f32: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 - 10.0).collect();
        gate_f32[0] = -100.0;
        gate_f32[1] = 100.0;
        let up_f32: Vec<f32> = (0..len)
            .map(|i| ((i * 7 + 1) % 23) as f32 * 0.1 - 1.0)
            .collect();
        let expected = ref_swiglu(&gate_f32, &up_f32);

        let g_b = device.upload(&gate_f32).expect("swiglu g");
        let u_b = device.upload(&up_f32).expect("swiglu u");
        let o_b = device.alloc_zeroed::<f32>(len).expect("swiglu o");
        device
            .with_batch(|dev| WgpuSwiGluOps.swiglu_into(dev, &g_b, &u_b, &o_b, len))
            .expect("f32 swiglu");
        for (i, (g, e)) in device
            .download_owned(&o_b)
            .expect("dl swiglu")
            .iter()
            .zip(&expected)
            .enumerate()
        {
            assert!(
                (g - e).abs() < 1e-4,
                "f32 swiglu len={len} i={i}: {g} vs {e}"
            );
        }

        if has_f16 {
            let gate_h: Vec<F16> = gate_f32.iter().copied().map(F16::from_f32).collect();
            let up_h: Vec<F16> = up_f32.iter().copied().map(F16::from_f32).collect();
            let exp_h = ref_swiglu(
                &gate_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
                &up_h.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
            );
            let g_hb = device.upload(&gate_h).expect("swiglu h g");
            let u_hb = device.upload(&up_h).expect("swiglu h u");
            let o_hb = device.alloc_zeroed::<F16>(len).expect("swiglu h o");
            device
                .with_batch(|dev| WgpuSwiGluOps.swiglu_into(dev, &g_hb, &u_hb, &o_hb, len))
                .expect("f16 swiglu");
            for (i, (g, e)) in device
                .download_owned(&o_hb)
                .expect("dl swiglu h")
                .iter()
                .zip(&exp_h)
                .enumerate()
            {
                let tol = 0.02 + 0.005 * e.abs();
                assert!(
                    (g.to_f32() - e).abs() < tol,
                    "f16 swiglu len={len} i={i}: {} vs {e}",
                    g.to_f32()
                );
            }
        }
    }

    // 5. Reject illegal output aliases (weight/cos/sin)
    let small_x = device.alloc_zeroed::<f32>(4).expect("small x");
    let small_w = device.alloc_zeroed::<f32>(4).expect("small w");
    assert!(
        WgpuRmsNormOps
            .rms_norm_into(&device, &small_x, &small_w, &small_w, 1, 4, 1e-5)
            .is_err()
    );
    let small_c = device.alloc_zeroed::<f32>(2).expect("small c");
    let small_s = device.alloc_zeroed::<f32>(2).expect("small s");
    assert!(
        WgpuRotaryEmbeddingOps
            .rope_into(
                &device, &small_c, &small_c, &small_s, &small_c, 1, 1, 1, 2, 0
            )
            .is_err()
    );
}
