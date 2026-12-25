//! Correctness contracts and Apple Silicon throughput benchmarks for
//! `Q4Group64` quantized matmul/SwiGLU, multi-row weight-reusing GEMV
//! (`M = 1..=8`), fused `ResidualAdd + RMSNorm`, fused
//! `QK-Norm + RoPE + KV-Write`, and selective `BindGroupCache` invalidation.

use std::time::Instant;

use eunomia::{F16, Pod};
use hephaestus_core::{
    ArgReduceOps, ComputeDevice, DeviceBuffer, DeviceFeature, FlashAttentionDecodeOps,
    FlashDecodeConfig, Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, QkNormRopeKvWriteConfig,
    QuantizedMatmulOps, RmsNormOps, RotaryEmbeddingOps, StridedView, dequantize_q4_group64_f32,
    quantize_q4_group64_f32,
};
use hephaestus_wgpu::{
    StridedOperand, WgpuArgReduceOps, WgpuBuffer, WgpuDevice, WgpuFlashAttentionDecodeOps,
    WgpuQuantizedMatmulOps, WgpuRmsNormOps, WgpuRotaryEmbeddingOps, matmul_into, wgpu,
};
use leto::Layout;

fn acquire_metal_or_default() -> Option<WgpuDevice> {
    let hi_limits = wgpu::Limits {
        max_storage_buffer_binding_size: 1024 * 1024 * 1024,
        max_buffer_size: 1024 * 1024 * 1024,
        ..wgpu::Limits::default()
    };
    let features = wgpu::Features::SHADER_F16 | wgpu::Features::SUBGROUP;
    if let Ok(dev) =
        WgpuDevice::try_default_with_features_and_limits("q4-test", features, hi_limits.clone())
    {
        return Some(dev);
    }
    if let Ok(dev) = WgpuDevice::try_default_with_features_and_limits(
        "q4-test",
        wgpu::Features::SHADER_F16,
        hi_limits,
    ) {
        return Some(dev);
    }
    // Standard WebGPU limits (8 storage buffers/stage) for software Vulkan/Lavapipe CI.
    if let Ok(dev) = WgpuDevice::try_default_with_features_and_limits(
        "q4-test",
        wgpu::Features::empty(),
        wgpu::Limits::default(),
    ) {
        return Some(dev);
    }
    WgpuDevice::try_default("q4-test").ok()
}

fn dl<T: Pod + Default + Copy>(dev: &WgpuDevice, buf: &WgpuBuffer<T>) -> Vec<T> {
    let mut out = vec![T::default(); buf.len()];
    dev.download(buf, &mut out).expect("download");
    out
}

fn dl_f16_as_f32(dev: &WgpuDevice, buf: &WgpuBuffer<F16>) -> Vec<f32> {
    dl(dev, buf).into_iter().map(F16::to_f32).collect()
}

fn assert_close_f32(got: &[f32], exp: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            g.is_finite() && (g - e).abs() <= tol,
            "{label}[{i}]: got={g} exp={e} diff={} tol={tol}",
            (g - e).abs()
        );
    }
}

fn q4_dot_ref(a_row: &[f32], q_row: &[u32], sb_row: &[u32], k: usize) -> f64 {
    let groups = k / Q4_GROUP_SIZE;
    let words_per_group = Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32;
    let mut acc = 0.0_f64;
    for (g, &sb) in sb_row.iter().enumerate().take(groups) {
        let scale = f64::from(F16::from_bits((sb & 0xFFFF) as u16).to_f32());
        let bias = f64::from(F16::from_bits((sb >> 16) as u16).to_f32());
        for w_idx in 0..words_per_group {
            let packed = q_row[g * words_per_group + w_idx];
            for nib in 0..Q4_WEIGHTS_PER_U32 {
                let q = f64::from((packed >> (nib * 4)) & 0xF);
                let av = f64::from(a_row[g * Q4_GROUP_SIZE + w_idx * Q4_WEIGHTS_PER_U32 + nib]);
                acc += av * (q * scale + bias);
            }
        }
    }
    acc
}

fn q4_matmul_ref(a: &[f32], q: &[u32], sb: &[u32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let wpr = k / Q4_WEIGHTS_PER_U32;
    let gpr = k / Q4_GROUP_SIZE;
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            out[r * n + c] = q4_dot_ref(
                &a[r * k..(r + 1) * k],
                &q[c * wpr..(c + 1) * wpr],
                &sb[c * gpr..(c + 1) * gpr],
                k,
            ) as f32;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn q4_gate_up_swiglu_ref(
    a: &[f32],
    gq: &[u32],
    gsb: &[u32],
    uq: &[u32],
    usb: &[u32],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let wpr = k / Q4_WEIGHTS_PER_U32;
    let gpr = k / Q4_GROUP_SIZE;
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let g = q4_dot_ref(
                &a[r * k..(r + 1) * k],
                &gq[c * wpr..(c + 1) * wpr],
                &gsb[c * gpr..(c + 1) * gpr],
                k,
            );
            let u = q4_dot_ref(
                &a[r * k..(r + 1) * k],
                &uq[c * wpr..(c + 1) * wpr],
                &usb[c * gpr..(c + 1) * gpr],
                k,
            );
            out[r * n + c] = ((g / (1.0 + (-g).exp())) * u) as f32;
        }
    }
    out
}

#[test]
fn q4_matmul_and_gate_up_swiglu_f32_and_f16_match_host_across_m_tiles() {
    let Some(gpu) = acquire_metal_or_default() else {
        return;
    };
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    for &(m, n, k) in &[
        (1, 1, 64),
        (1, 7, 128),
        (2, 13, 64),
        (4, 32, 256),
        (5, 19, 128),
        (8, 64, 192),
        (17, 29, 128),
    ] {
        let a_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let w_gate_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 53 + 7) % 101) as f32 - 50.0) * 0.015)
            .collect();
        let w_up_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 71 + 3) % 89) as f32 - 44.0) * 0.015)
            .collect();

        let qg = quantize_q4_group64_f32(&w_gate_f32, n, k).expect("quantize gate");
        let qu = quantize_q4_group64_f32(&w_up_f32, n, k).expect("quantize up");

        let deq = dequantize_q4_group64_f32(&qg.q_weights, &qg.scales_biases, n, k)
            .expect("dequantize gate");
        let max_q_err = w_gate_f32
            .iter()
            .zip(&deq)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_q_err < 0.06,
            "q4 roundtrip error too large for ({m},{n},{k}): {max_q_err}"
        );

        let ref_mm = q4_matmul_ref(&a_f32, &qg.q_weights, &qg.scales_biases, m, n, k);
        let ref_sw = q4_gate_up_swiglu_ref(
            &a_f32,
            &qg.q_weights,
            &qg.scales_biases,
            &qu.q_weights,
            &qu.scales_biases,
            m,
            n,
            k,
        );

        let ga = gpu.upload(&a_f32).expect("test op");
        let ggq = gpu.upload(&qg.q_weights).expect("test op");
        let ggsb = gpu.upload(&qg.scales_biases).expect("test op");
        let guq = gpu.upload(&qu.q_weights).expect("test op");
        let gusb = gpu.upload(&qu.scales_biases).expect("test op");
        let gout_mm = gpu.alloc_uninitialized::<f32>(m * n).expect("test op");
        let gout_sw = gpu.alloc_uninitialized::<f32>(m * n).expect("test op");
        gpu.with_batch(|dev| {
            WgpuQuantizedMatmulOps.q4_matmul_into(dev, &ga, &ggq, &ggsb, &gout_mm, m, n, k)?;
            WgpuQuantizedMatmulOps
                .q4_gate_up_swiglu_into(dev, &ga, &ggq, &ggsb, &guq, &gusb, &gout_sw, m, n, k)
        })
        .expect("test op");
        assert_close_f32(
            &dl(&gpu, &gout_mm),
            &ref_mm,
            1e-4,
            &format!("q4_mm_f32_{m}x{n}x{k}"),
        );
        assert_close_f32(
            &dl(&gpu, &gout_sw),
            &ref_sw,
            1e-4,
            &format!("q4_sw_f32_{m}x{n}x{k}"),
        );

        if has_f16 {
            let a_f16: Vec<F16> = a_f32.iter().map(|&v| F16::from_f32(v)).collect();
            let a_f16_as_f32: Vec<f32> = a_f16.iter().map(|&v| v.to_f32()).collect();
            let ref_mm16 = q4_matmul_ref(&a_f16_as_f32, &qg.q_weights, &qg.scales_biases, m, n, k);
            let ref_sw16 = q4_gate_up_swiglu_ref(
                &a_f16_as_f32,
                &qg.q_weights,
                &qg.scales_biases,
                &qu.q_weights,
                &qu.scales_biases,
                m,
                n,
                k,
            );

            let ga16 = gpu.upload(&a_f16).expect("test op");
            let gout_mm16 = gpu.alloc_uninitialized::<F16>(m * n).expect("test op");
            let gout_sw16 = gpu.alloc_uninitialized::<F16>(m * n).expect("test op");
            gpu.with_batch(|dev| {
                WgpuQuantizedMatmulOps
                    .q4_matmul_into(dev, &ga16, &ggq, &ggsb, &gout_mm16, m, n, k)?;
                WgpuQuantizedMatmulOps.q4_gate_up_swiglu_into(
                    dev, &ga16, &ggq, &ggsb, &guq, &gusb, &gout_sw16, m, n, k,
                )
            })
            .expect("test op");
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gout_mm16),
                &ref_mm16,
                2e-2,
                &format!("q4_mm_f16_{m}x{n}x{k}"),
            );
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gout_sw16),
                &ref_sw16,
                2e-2,
                &format!("q4_sw_f16_{m}x{n}x{k}"),
            );
        }
    }

    assert!(quantize_q4_group64_f32(&[0.0; 32], 1, 32).is_err());
    // Weights exceeding F16 max range must error cleanly rather than producing NaN.
    let mut overflow_w = vec![0.0_f32; 64];
    overflow_w[0] = -70_000.0;
    assert!(quantize_q4_group64_f32(&overflow_w, 1, 64).is_err());
    let ga = gpu.upload(&[0.0_f32; 64]).expect("upload");
    let gq = gpu.upload(&[0_u32; 8]).expect("upload");
    let gsb = gpu.upload(&[0_u32; 1]).expect("upload");
    let gout = gpu.alloc_uninitialized::<f32>(1).expect("alloc");
    assert!(
        WgpuQuantizedMatmulOps
            .q4_matmul_into(&gpu, &ga, &gq, &gsb, &ga, 1, 64, 64)
            .is_err()
    );
    assert!(
        WgpuQuantizedMatmulOps
            .q4_matmul_into(&gpu, &ga, &gq, &gsb, &gout, 1, 1, 32)
            .is_err()
    );
}

#[test]
fn fused_rms_norm_residual_and_qk_norm_rope_kv_write_f32_and_f16_match_host() {
    let Some(gpu) = acquire_metal_or_default() else {
        return;
    };
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    for &(rows, hidden, in_place) in &[(3, 128, false), (2, 128, true), (2, 67, false)] {
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.25)
            .collect();
        let res: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.15)
            .collect();
        let w: Vec<f32> = (0..hidden).map(|i| 0.5 + (i % 13) as f32 * 0.08).collect();

        let mut ref_s = vec![0.0_f32; rows * hidden];
        let mut ref_n = vec![0.0_f32; rows * hidden];
        for r in 0..rows {
            let mut sq = 0.0_f64;
            for d in 0..hidden {
                let s = x[r * hidden + d] + res[r * hidden + d];
                ref_s[r * hidden + d] = s;
                sq += f64::from(s) * f64::from(s);
            }
            let scale = 1.0 / (sq / (hidden as f64) + 1e-6).sqrt();
            for d in 0..hidden {
                ref_n[r * hidden + d] =
                    (f64::from(ref_s[r * hidden + d]) * scale * f64::from(w[d])) as f32;
            }
        }

        let gx = gpu.upload(&x).expect("test op");
        let gr = gpu.upload(&res).expect("test op");
        let gw = gpu.upload(&w).expect("test op");
        let gn = gpu
            .alloc_uninitialized::<f32>(rows * hidden)
            .expect("test op");
        let got_s = if in_place {
            gpu.with_batch(|dev| {
                WgpuRmsNormOps
                    .rms_norm_residual_into(dev, &gx, &gr, &gw, &gx, &gn, rows, hidden, 1e-6)
            })
            .expect("test op");
            dl(&gpu, &gx)
        } else {
            let gs = gpu
                .alloc_uninitialized::<f32>(rows * hidden)
                .expect("test op");
            gpu.with_batch(|dev| {
                WgpuRmsNormOps
                    .rms_norm_residual_into(dev, &gx, &gr, &gw, &gs, &gn, rows, hidden, 1e-6)
            })
            .expect("test op");
            dl(&gpu, &gs)
        };
        assert_close_f32(&got_s, &ref_s, 1e-5, "rms_norm_res_sum_f32");
        assert_close_f32(&dl(&gpu, &gn), &ref_n, 1e-5, "rms_norm_res_norm_f32");
    }

    for &(batch, seq_len, apply_qk_norm) in &[(1, 1, true), (2, 4, true), (1, 3, false)] {
        let n_q = 4;
        let n_kv = 2;
        let d_head = 128;
        let kv_stride = 16;
        let kv_write_offset = 5;
        let pos_offset = 7;
        let max_pos = 32;
        let total_heads = n_q + 2 * n_kv;
        let qkv: Vec<f32> = (0..batch * seq_len * total_heads * d_head)
            .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.05)
            .collect();
        let qw: Vec<f32> = (0..d_head).map(|i| 0.7 + (i as f32) * 0.005).collect();
        let kw: Vec<f32> = (0..d_head).map(|i| 1.1 - (i as f32) * 0.003).collect();
        let half = d_head / 2;
        let cos: Vec<f32> = (0..max_pos * half)
            .map(|i| ((i as f32) * 0.03).cos())
            .collect();
        let sin: Vec<f32> = (0..max_pos * half)
            .map(|i| ((i as f32) * 0.03).sin())
            .collect();
        let sentinel_kv = vec![-7.25_f32; batch * n_kv * kv_stride * d_head];
        let cfg = QkNormRopeKvWriteConfig {
            batch,
            seq_len,
            n_q,
            n_kv,
            d_head,
            pos_offset,
            kv_stride,
            kv_write_offset,
            eps: 1e-6,
            apply_qk_norm,
        };

        let mut ref_q = vec![0.0_f32; batch * n_q * seq_len * d_head];
        let mut ref_k = sentinel_kv.clone();
        let mut ref_v = sentinel_kv.clone();
        for b in 0..batch {
            for s in 0..seq_len {
                let tok = (b * seq_len + s) * total_heads * d_head;
                let rope_row = (pos_offset + s) * half;
                for h in 0..n_q {
                    let mut tmp = vec![0.0_f64; d_head];
                    let mut sq = 0.0_f64;
                    for d in 0..d_head {
                        let v = f64::from(qkv[tok + h * d_head + d]);
                        tmp[d] = v;
                        sq += v * v;
                    }
                    if apply_qk_norm {
                        let sc = 1.0 / (sq / (d_head as f64) + 1e-6).sqrt();
                        for d in 0..d_head {
                            tmp[d] *= sc * f64::from(qw[d]);
                        }
                    }
                    let dst = ((b * n_q + h) * seq_len + s) * d_head;
                    for d in 0..half {
                        let c = f64::from(cos[rope_row + d]);
                        let sn = f64::from(sin[rope_row + d]);
                        ref_q[dst + d] = (tmp[d] * c - tmp[d + half] * sn) as f32;
                        ref_q[dst + d + half] = (tmp[d + half] * c + tmp[d] * sn) as f32;
                    }
                }
                for h in 0..n_kv {
                    let mut tmp = vec![0.0_f64; d_head];
                    let mut sq = 0.0_f64;
                    for d in 0..d_head {
                        let v = f64::from(qkv[tok + (n_q + h) * d_head + d]);
                        tmp[d] = v;
                        sq += v * v;
                    }
                    if apply_qk_norm {
                        let sc = 1.0 / (sq / (d_head as f64) + 1e-6).sqrt();
                        for d in 0..d_head {
                            tmp[d] *= sc * f64::from(kw[d]);
                        }
                    }
                    let dst = ((b * n_kv + h) * kv_stride + (kv_write_offset + s)) * d_head;
                    for d in 0..half {
                        let c = f64::from(cos[rope_row + d]);
                        let sn = f64::from(sin[rope_row + d]);
                        ref_k[dst + d] = (tmp[d] * c - tmp[d + half] * sn) as f32;
                        ref_k[dst + d + half] = (tmp[d + half] * c + tmp[d] * sn) as f32;
                    }
                    let vsrc = tok + (n_q + n_kv + h) * d_head;
                    ref_v[dst..dst + d_head].copy_from_slice(&qkv[vsrc..vsrc + d_head]);
                }
            }
        }

        let gqkv = gpu.upload(&qkv).expect("test op");
        let gqw = gpu.upload(&qw).expect("test op");
        let gkw = gpu.upload(&kw).expect("test op");
        let gcos = gpu.upload(&cos).expect("test op");
        let gsin = gpu.upload(&sin).expect("test op");
        let gqout = gpu
            .alloc_uninitialized::<f32>(batch * n_q * seq_len * d_head)
            .expect("test op");
        let gkcache = gpu.upload(&sentinel_kv).expect("test op");
        let gvcache = gpu.upload(&sentinel_kv).expect("test op");
        gpu.with_batch(|dev| {
            WgpuRotaryEmbeddingOps.qk_norm_rope_kv_write_into(
                dev, &gqkv, &gqw, &gkw, &gcos, &gsin, &gqout, &gkcache, &gvcache, cfg,
            )
        })
        .expect("test op");
        assert_close_f32(&dl(&gpu, &gqout), &ref_q, 1e-4, "qk_norm_rope_q_f32");
        assert_close_f32(&dl(&gpu, &gkcache), &ref_k, 1e-4, "qk_norm_rope_k_f32");
        assert_close_f32(&dl(&gpu, &gvcache), &ref_v, 1e-5, "qk_norm_rope_v_f32");

        if has_f16 {
            let to_f16 = |s: &[f32]| -> Vec<F16> { s.iter().map(|&v| F16::from_f32(v)).collect() };
            let gqkv16 = gpu.upload(&to_f16(&qkv)).expect("test op");
            let gqw16 = gpu.upload(&to_f16(&qw)).expect("test op");
            let gkw16 = gpu.upload(&to_f16(&kw)).expect("test op");
            let gcos16 = gpu.upload(&to_f16(&cos)).expect("test op");
            let gsin16 = gpu.upload(&to_f16(&sin)).expect("test op");
            let gqout16 = gpu
                .alloc_uninitialized::<F16>(batch * n_q * seq_len * d_head)
                .expect("test op");
            let gkcache16 = gpu.upload(&to_f16(&sentinel_kv)).expect("test op");
            let gvcache16 = gpu.upload(&to_f16(&sentinel_kv)).expect("test op");
            gpu.with_batch(|dev| {
                WgpuRotaryEmbeddingOps.qk_norm_rope_kv_write_into(
                    dev, &gqkv16, &gqw16, &gkw16, &gcos16, &gsin16, &gqout16, &gkcache16,
                    &gvcache16, cfg,
                )
            })
            .expect("test op");
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gqout16),
                &ref_q,
                2e-2,
                "qk_norm_rope_q_f16",
            );
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gkcache16),
                &ref_k,
                2e-2,
                "qk_norm_rope_k_f16",
            );
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gvcache16),
                &ref_v,
                2e-2,
                "qk_norm_rope_v_f16",
            );
        }
    }
}

#[test]
fn multi_row_transposed_gemv_f16_and_f32_match_host_m1_to_m8() {
    let Some(gpu) = acquire_metal_or_default() else {
        return;
    };
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    for &(m, n, k) in &[
        (1, 32, 128),
        (2, 37, 128),
        (4, 64, 256),
        (5, 48, 128),
        (8, 64, 128),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03)
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let mut expected = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[r * k + kk]) * f64::from(w[c * k + kk]);
                }
                expected[r * n + c] = acc as f32;
            }
        }

        let ga = gpu.upload(&a).expect("test op");
        let gw = gpu.upload(&w).expect("test op");
        let gc = gpu.alloc_uninitialized::<f32>(m * n).expect("test op");
        let a_layout = Layout::c_contiguous([m, k]).expect("test op");
        let b_layout = Layout::try_new([k, n], [1, k as isize], 0).expect("test op");
        let c_layout = Layout::c_contiguous([m, n]).expect("test op");
        gpu.with_batch(|dev| {
            matmul_into(
                dev,
                StridedOperand {
                    buffer: &ga,
                    layout: &a_layout,
                },
                StridedOperand {
                    buffer: &gw,
                    layout: &b_layout,
                },
                StridedOperand {
                    buffer: &gc,
                    layout: &c_layout,
                },
            )
        })
        .expect("test op");
        assert_close_f32(
            &dl(&gpu, &gc),
            &expected,
            1e-4,
            &format!("gemv_t_f32_{m}x{n}x{k}"),
        );

        if has_f16 {
            let a16: Vec<F16> = a.iter().map(|&v| F16::from_f32(v)).collect();
            let w16: Vec<F16> = w.iter().map(|&v| F16::from_f32(v)).collect();
            let ga16 = gpu.upload(&a16).expect("test op");
            let gw16 = gpu.upload(&w16).expect("test op");
            let gc16 = gpu.alloc_uninitialized::<F16>(m * n).expect("test op");
            gpu.with_batch(|dev| {
                matmul_into(
                    dev,
                    StridedOperand {
                        buffer: &ga16,
                        layout: &a_layout,
                    },
                    StridedOperand {
                        buffer: &gw16,
                        layout: &b_layout,
                    },
                    StridedOperand {
                        buffer: &gc16,
                        layout: &c_layout,
                    },
                )
            })
            .expect("test op");
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gc16),
                &expected,
                2e-2,
                &format!("gemv_t_f16_{m}x{n}x{k}"),
            );
        }
    }
}

#[test]
#[ignore = "live Apple Silicon M4 Max 28-layer Qwen3-0.6B Q4 vs F16 throughput benchmark"]
fn bench_qwen3_0_6b_q4_fused_decode_m4_max() {
    let Some(gpu) = acquire_metal_or_default() else {
        eprintln!("skipping benchmark: no GPU device");
        return;
    };
    assert!(
        gpu.supports_device_feature(DeviceFeature::ShaderF16),
        "benchmark requires ShaderF16"
    );
    let has_sg = gpu.supports_device_feature(DeviceFeature::Subgroups);

    let layers = 28usize;
    let d = 1024usize;
    let inter = 3072usize;
    let n_q = 16usize;
    let n_kv = 8usize;
    let d_head = 128usize;
    let q_dim = n_q * d_head;
    let kv_dim = n_kv * d_head;
    let qkv_dim = q_dim + 2 * kv_dim;
    let vocab = 151_936usize;
    let kv_stride = 512usize;
    let kv_len_start = 128usize;

    let make_q4 = |n: usize, k: usize, seed: usize| {
        let words = n * (k / 8);
        let groups = n * (k / 64);
        let qw: Vec<u32> = (0..words)
            .map(|i| ((i.wrapping_mul(2654435761) ^ seed) as u32) | 0x1111_1111)
            .collect();
        let sb_val = u32::from(F16::from_f32(0.002).to_bits())
            | (u32::from(F16::from_f32(-0.015).to_bits()) << 16);
        let sb = vec![sb_val; groups];
        (
            gpu.upload(&qw).expect("test op"),
            gpu.upload(&sb).expect("test op"),
        )
    };

    struct Q4Layer {
        in_norm: WgpuBuffer<F16>,
        post_norm: WgpuBuffer<F16>,
        q_norm: WgpuBuffer<F16>,
        k_norm: WgpuBuffer<F16>,
        qkv_q: WgpuBuffer<u32>,
        qkv_sb: WgpuBuffer<u32>,
        o_q: WgpuBuffer<u32>,
        o_sb: WgpuBuffer<u32>,
        gate_q: WgpuBuffer<u32>,
        gate_sb: WgpuBuffer<u32>,
        up_q: WgpuBuffer<u32>,
        up_sb: WgpuBuffer<u32>,
        down_q: WgpuBuffer<u32>,
        down_sb: WgpuBuffer<u32>,
        k_cache: WgpuBuffer<F16>,
        v_cache: WgpuBuffer<F16>,
    }

    let ones_d = vec![F16::from_f32(1.0); d];
    let ones_head = vec![F16::from_f32(1.0); d_head];
    let zeros_kv = vec![F16::from_f32(0.01); n_kv * kv_stride * d_head];
    let cos_tbl = gpu
        .upload(&vec![F16::from_f32(1.0); 2048 * (d_head / 2)])
        .expect("test op");
    let sin_tbl = gpu
        .upload(&vec![F16::from_f32(0.0); 2048 * (d_head / 2)])
        .expect("test op");

    let mut q4_layers = Vec::with_capacity(layers);
    for l in 0..layers {
        let (qkv_q, qkv_sb) = make_q4(qkv_dim, d, l * 7 + 1);
        let (o_q, o_sb) = make_q4(d, q_dim, l * 7 + 2);
        let (gate_q, gate_sb) = make_q4(inter, d, l * 7 + 3);
        let (up_q, up_sb) = make_q4(inter, d, l * 7 + 4);
        let (down_q, down_sb) = make_q4(d, inter, l * 7 + 5);
        q4_layers.push(Q4Layer {
            in_norm: gpu.upload(&ones_d).expect("test op"),
            post_norm: gpu.upload(&ones_d).expect("test op"),
            q_norm: gpu.upload(&ones_head).expect("test op"),
            k_norm: gpu.upload(&ones_head).expect("test op"),
            qkv_q,
            qkv_sb,
            o_q,
            o_sb,
            gate_q,
            gate_sb,
            up_q,
            up_sb,
            down_q,
            down_sb,
            k_cache: gpu.upload(&zeros_kv).expect("test op"),
            v_cache: gpu.upload(&zeros_kv).expect("test op"),
        });
    }
    let final_norm = gpu.upload(&ones_d).expect("test op");
    let (lm_head_q, lm_head_sb) = make_q4(vocab, d, 999);

    for &m in &[1usize, 4usize, 8usize] {
        let h_buf = gpu
            .upload(&vec![F16::from_f32(0.05); m * d])
            .expect("test op");
        let normed_buf = gpu.alloc_uninitialized::<F16>(m * d).expect("test op");
        let qkv_buf = gpu
            .alloc_uninitialized::<F16>(m * qkv_dim)
            .expect("test op");
        let q_rot_buf = gpu.alloc_uninitialized::<F16>(m * q_dim).expect("test op");
        let attn_buf = gpu.alloc_uninitialized::<F16>(m * q_dim).expect("test op");
        let proj_buf = gpu.alloc_uninitialized::<F16>(m * d).expect("test op");
        let mlp_buf = gpu.alloc_uninitialized::<F16>(m * inter).expect("test op");
        let logits_buf = gpu.alloc_uninitialized::<F16>(m * vocab).expect("test op");
        let argmax_buf = gpu.alloc_uninitialized::<u32>(m).expect("test op");
        let logits_layout = Layout::c_contiguous([m, vocab]).expect("test op");
        let argmax_layout = Layout::c_contiguous([m, 1]).expect("test op");

        let run_step = |step: usize| -> hephaestus_core::Result<()> {
            let pos = kv_len_start + (step * m) % 256;
            gpu.with_batch(|dev| {
                WgpuRmsNormOps.rms_norm_into(
                    dev,
                    &h_buf,
                    &q4_layers[0].in_norm,
                    &normed_buf,
                    m,
                    d,
                    1e-6,
                )?;
                for (li, layer) in q4_layers.iter().enumerate() {
                    WgpuQuantizedMatmulOps.q4_matmul_into(
                        dev,
                        &normed_buf,
                        &layer.qkv_q,
                        &layer.qkv_sb,
                        &qkv_buf,
                        m,
                        qkv_dim,
                        d,
                    )?;
                    WgpuRotaryEmbeddingOps.qk_norm_rope_kv_write_into(
                        dev,
                        &qkv_buf,
                        &layer.q_norm,
                        &layer.k_norm,
                        &cos_tbl,
                        &sin_tbl,
                        &q_rot_buf,
                        &layer.k_cache,
                        &layer.v_cache,
                        QkNormRopeKvWriteConfig {
                            batch: 1,
                            seq_len: m,
                            n_q,
                            n_kv,
                            d_head,
                            pos_offset: pos,
                            kv_stride,
                            kv_write_offset: pos,
                            eps: 1e-6,
                            apply_qk_norm: true,
                        },
                    )?;
                    if m == 1 {
                        WgpuFlashAttentionDecodeOps.flash_decode_into(
                            dev,
                            &q_rot_buf,
                            &layer.k_cache,
                            &layer.v_cache,
                            &attn_buf,
                            FlashDecodeConfig {
                                batch: 1,
                                n_q,
                                n_kv,
                                d_head,
                                kv_stride,
                                kv_len: pos + 1,
                                scale: 1.0 / (d_head as f32).sqrt(),
                                window_size: None,
                                num_sink_tokens: 0,
                            },
                        )?;
                    } else {
                        WgpuFlashAttentionDecodeOps.flash_decode_multi_query_into(
                            dev,
                            &q_rot_buf,
                            &layer.k_cache,
                            &layer.v_cache,
                            &attn_buf,
                            FlashDecodeConfig {
                                batch: 1,
                                n_q,
                                n_kv,
                                d_head,
                                kv_stride,
                                kv_len: pos + m,
                                scale: 1.0 / (d_head as f32).sqrt(),
                                window_size: None,
                                num_sink_tokens: 0,
                            },
                            m,
                        )?;
                    }
                    WgpuQuantizedMatmulOps.q4_matmul_into(
                        dev,
                        &attn_buf,
                        &layer.o_q,
                        &layer.o_sb,
                        &proj_buf,
                        m,
                        d,
                        q_dim,
                    )?;
                    WgpuRmsNormOps.rms_norm_residual_into(
                        dev,
                        &h_buf,
                        &proj_buf,
                        &layer.post_norm,
                        &h_buf,
                        &normed_buf,
                        m,
                        d,
                        1e-6,
                    )?;
                    WgpuQuantizedMatmulOps.q4_gate_up_swiglu_into(
                        dev,
                        &normed_buf,
                        &layer.gate_q,
                        &layer.gate_sb,
                        &layer.up_q,
                        &layer.up_sb,
                        &mlp_buf,
                        m,
                        inter,
                        d,
                    )?;
                    WgpuQuantizedMatmulOps.q4_matmul_into(
                        dev,
                        &mlp_buf,
                        &layer.down_q,
                        &layer.down_sb,
                        &proj_buf,
                        m,
                        d,
                        inter,
                    )?;
                    let next_norm = if li + 1 < layers {
                        &q4_layers[li + 1].in_norm
                    } else {
                        &final_norm
                    };
                    WgpuRmsNormOps.rms_norm_residual_into(
                        dev,
                        &h_buf,
                        &proj_buf,
                        next_norm,
                        &h_buf,
                        &normed_buf,
                        m,
                        d,
                        1e-6,
                    )?;
                }
                WgpuQuantizedMatmulOps.q4_matmul_into(
                    dev,
                    &normed_buf,
                    &lm_head_q,
                    &lm_head_sb,
                    &logits_buf,
                    m,
                    vocab,
                    d,
                )?;
                WgpuArgReduceOps.argmax_axis_into(
                    dev,
                    StridedView::new(&logits_buf, &logits_layout),
                    1,
                    StridedView::new(&argmax_buf, &argmax_layout),
                )
            })?;
            let mut tok = vec![0_u32; m];
            gpu.download(&argmax_buf, &mut tok)?;
            Ok(())
        };

        for s in 0..5 {
            run_step(s).expect("test op");
        }
        let bg_before = gpu.bind_group_cache_stats();
        let steps = 64usize;
        let t0 = Instant::now();
        for s in 0..steps {
            run_step(s).expect("test op");
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        let bg_after = gpu.bind_group_cache_stats();
        let ms_per_step = elapsed_ms / (steps as f64);
        let tok_per_sec = ((steps * m) as f64) / (elapsed_ms * 1e-3);
        let total_weight_bytes = 596_000_000.0_f64 * 0.5625;
        let eff_gb_s = (total_weight_bytes * 1e-9) / (ms_per_step * 1e-3);
        let bg_hits = bg_after.hits - bg_before.hits;
        let bg_misses = bg_after.misses - bg_before.misses;
        println!(
            "[Qwen3-0.6B Q4 Fused M={m} sg={has_sg}] {ms_per_step:.3} ms/step => {tok_per_sec:.1} tok/s (eff {eff_gb_s:.1} GB/s) | BindGroupCache +{bg_hits} hits / +{bg_misses} misses"
        );
    }

    // Phase breakdown for M in {1, 4, 8}: isolate lm_head Q4 GEMV, 28L Q4 GEMVs, 28L fused norms/RoPE, 28L flash_decode, argmax.
    for &pm in &[1usize, 4, 8] {
        let h_buf = gpu
            .upload(&vec![F16::from_f32(0.05); pm * d])
            .expect("test op");
        let normed_buf = gpu.alloc_uninitialized::<F16>(pm * d).expect("test op");
        let qkv_buf = gpu
            .alloc_uninitialized::<F16>(pm * qkv_dim)
            .expect("test op");
        let q_rot_buf = gpu.alloc_uninitialized::<F16>(pm * q_dim).expect("test op");
        let attn_buf = gpu.alloc_uninitialized::<F16>(pm * q_dim).expect("test op");
        let proj_buf = gpu.alloc_uninitialized::<F16>(pm * d).expect("test op");
        let mlp_buf = gpu.alloc_uninitialized::<F16>(pm * inter).expect("test op");
        let logits_buf = gpu.alloc_uninitialized::<F16>(pm * vocab).expect("test op");
        let argmax_buf = gpu.alloc_uninitialized::<u32>(pm).expect("test op");
        let logits_layout = Layout::c_contiguous([pm, vocab]).expect("test op");
        let argmax_layout = Layout::c_contiguous([pm, 1]).expect("test op");
        let mut tok = vec![0_u32; pm];

        println!("--- Phase breakdown M={pm} ---");
        let mut time_phase = |name: &str, bytes_gb: f64, iters: usize, f: &dyn Fn(&WgpuDevice)| {
            for _ in 0..4 {
                gpu.with_batch(|dev| {
                    f(dev);
                    Ok(())
                })
                .expect("test op");
                gpu.download(&argmax_buf, &mut tok).expect("test op");
            }
            let t0 = Instant::now();
            for _ in 0..iters {
                gpu.with_batch(|dev| {
                    f(dev);
                    Ok(())
                })
                .expect("test op");
                gpu.download(&argmax_buf, &mut tok).expect("test op");
            }
            let ms = (t0.elapsed().as_secs_f64() * 1e3) / (iters as f64);
            let gbs = if bytes_gb > 0.0 {
                bytes_gb / (ms * 1e-3)
            } else {
                0.0
            };
            println!("  [phase {name:26}] {ms:.3} ms ({gbs:.1} GB/s)");
        };

        time_phase("lm_head_q4 (87.5MB, 1dp)", 0.0875, 32, &|dev| {
            WgpuQuantizedMatmulOps
                .q4_matmul_into(
                    dev,
                    &normed_buf,
                    &lm_head_q,
                    &lm_head_sb,
                    &logits_buf,
                    pm,
                    vocab,
                    d,
                )
                .expect("test op");
        });
        time_phase("28L_q4_gemvs (248MB,112dp)", 0.2477, 32, &|dev| {
            for layer in &q4_layers {
                WgpuQuantizedMatmulOps
                    .q4_matmul_into(
                        dev,
                        &normed_buf,
                        &layer.qkv_q,
                        &layer.qkv_sb,
                        &qkv_buf,
                        pm,
                        qkv_dim,
                        d,
                    )
                    .expect("test op");
                WgpuQuantizedMatmulOps
                    .q4_matmul_into(
                        dev,
                        &attn_buf,
                        &layer.o_q,
                        &layer.o_sb,
                        &proj_buf,
                        pm,
                        d,
                        q_dim,
                    )
                    .expect("test op");
                WgpuQuantizedMatmulOps
                    .q4_gate_up_swiglu_into(
                        dev,
                        &normed_buf,
                        &layer.gate_q,
                        &layer.gate_sb,
                        &layer.up_q,
                        &layer.up_sb,
                        &mlp_buf,
                        pm,
                        inter,
                        d,
                    )
                    .expect("test op");
                WgpuQuantizedMatmulOps
                    .q4_matmul_into(
                        dev,
                        &mlp_buf,
                        &layer.down_q,
                        &layer.down_sb,
                        &proj_buf,
                        pm,
                        d,
                        inter,
                    )
                    .expect("test op");
            }
        });
        time_phase("28L_norms+qk_rope (85dp)", 0.0, 32, &|dev| {
            WgpuRmsNormOps
                .rms_norm_into(dev, &h_buf, &q4_layers[0].in_norm, &normed_buf, pm, d, 1e-6)
                .expect("test op");
            for (li, layer) in q4_layers.iter().enumerate() {
                WgpuRotaryEmbeddingOps
                    .qk_norm_rope_kv_write_into(
                        dev,
                        &qkv_buf,
                        &layer.q_norm,
                        &layer.k_norm,
                        &cos_tbl,
                        &sin_tbl,
                        &q_rot_buf,
                        &layer.k_cache,
                        &layer.v_cache,
                        QkNormRopeKvWriteConfig {
                            batch: 1,
                            seq_len: pm,
                            n_q,
                            n_kv,
                            d_head,
                            pos_offset: 128,
                            kv_stride,
                            kv_write_offset: 128,
                            eps: 1e-6,
                            apply_qk_norm: true,
                        },
                    )
                    .expect("test op");
                WgpuRmsNormOps
                    .rms_norm_residual_into(
                        dev,
                        &h_buf,
                        &proj_buf,
                        &layer.post_norm,
                        &h_buf,
                        &normed_buf,
                        pm,
                        d,
                        1e-6,
                    )
                    .expect("test op");
                let next_norm = if li + 1 < layers {
                    &q4_layers[li + 1].in_norm
                } else {
                    &final_norm
                };
                WgpuRmsNormOps
                    .rms_norm_residual_into(
                        dev,
                        &h_buf,
                        &proj_buf,
                        next_norm,
                        &h_buf,
                        &normed_buf,
                        pm,
                        d,
                        1e-6,
                    )
                    .expect("test op");
            }
        });
        time_phase("28L_flash_decode (kv=256)", 0.0294, 32, &|dev| {
            for layer in &q4_layers {
                if pm == 1 {
                    WgpuFlashAttentionDecodeOps
                        .flash_decode_into(
                            dev,
                            &q_rot_buf,
                            &layer.k_cache,
                            &layer.v_cache,
                            &attn_buf,
                            FlashDecodeConfig {
                                batch: 1,
                                n_q,
                                n_kv,
                                d_head,
                                kv_stride,
                                kv_len: 256,
                                scale: 1.0 / (d_head as f32).sqrt(),
                                window_size: None,
                                num_sink_tokens: 0,
                            },
                        )
                        .expect("test op");
                } else {
                    WgpuFlashAttentionDecodeOps
                        .flash_decode_multi_query_into(
                            dev,
                            &q_rot_buf,
                            &layer.k_cache,
                            &layer.v_cache,
                            &attn_buf,
                            FlashDecodeConfig {
                                batch: 1,
                                n_q,
                                n_kv,
                                d_head,
                                kv_stride,
                                kv_len: 256,
                                scale: 1.0 / (d_head as f32).sqrt(),
                                window_size: None,
                                num_sink_tokens: 0,
                            },
                            pm,
                        )
                        .expect("test op");
                }
            }
        });
        time_phase("argmax_vocab (1dp)", 0.0003 * (pm as f64), 32, &|dev| {
            WgpuArgReduceOps
                .argmax_axis_into(
                    dev,
                    StridedView::new(&logits_buf, &logits_layout),
                    1,
                    StridedView::new(&argmax_buf, &argmax_layout),
                )
                .expect("test op");
        });
    }
}

#[test]
fn flash_decode_vec4_4sg_matches_reference_f32_and_f16() {
    let Some(gpu) = acquire_metal_or_default() else {
        return;
    };
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);
    let batch = 1usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let kv_stride = 160usize;

    for &(d_head, kv_len, window_size, num_sink_tokens) in &[
        (64usize, 1usize, None, 0usize),
        (64, 3, None, 0),
        (96, 5, None, 0),
        (128, 128, None, 0),
        (128, 133, None, 0),
        (128, 140, Some(32), 4),
    ] {
        let q: Vec<f32> = (0..batch * n_q * d_head)
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let k: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| (((i * 31 + 7) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let v: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| (((i * 13 + 11) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let scale = 1.0 / (d_head as f32).sqrt();

        // Exact f64 reference
        let sink_end = num_sink_tokens.min(kv_len);
        let win_start = match window_size {
            Some(w) => kv_len.saturating_sub(w).max(sink_end),
            None => sink_end,
        };
        let mut visible = Vec::new();
        for p in 0..sink_end {
            visible.push(p);
        }
        for p in win_start..kv_len {
            visible.push(p);
        }
        let mut expected = vec![0.0_f32; batch * n_q * d_head];
        let n_rep = n_q / n_kv;
        for h in 0..n_q {
            let kvh = h / n_rep;
            let mut scores = Vec::with_capacity(visible.len());
            let mut max_s = f64::NEG_INFINITY;
            for &pos in &visible {
                let mut dot = 0.0_f64;
                for d in 0..d_head {
                    dot += f64::from(q[h * d_head + d])
                        * f64::from(k[(kvh * kv_stride + pos) * d_head + d]);
                }
                let s = dot * f64::from(scale);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0_f64;
            let weights: Vec<f64> = scores
                .iter()
                .map(|&s| {
                    let w = (s - max_s).exp();
                    denom += w;
                    w
                })
                .collect();
            for d in 0..d_head {
                let mut acc = 0.0_f64;
                for (&pos, &w) in visible.iter().zip(weights.iter()) {
                    acc += (w / denom) * f64::from(v[(kvh * kv_stride + pos) * d_head + d]);
                }
                expected[h * d_head + d] = acc as f32;
            }
        }

        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale,
            window_size,
            num_sink_tokens,
        };
        let gq = gpu.upload(&q).expect("test op");
        let gk = gpu.upload(&k).expect("test op");
        let gv = gpu.upload(&v).expect("test op");
        let gout = gpu
            .alloc_uninitialized::<f32>(batch * n_q * d_head)
            .expect("test op");
        gpu.with_batch(|dev| {
            WgpuFlashAttentionDecodeOps.flash_decode_into(dev, &gq, &gk, &gv, &gout, cfg)
        })
        .expect("test op");
        assert_close_f32(
            &dl(&gpu, &gout),
            &expected,
            1e-4,
            &format!("flash_decode_f32_d{d_head}_kv{kv_len}"),
        );

        if has_f16 {
            let q16: Vec<F16> = q.iter().map(|&x| F16::from_f32(x)).collect();
            let k16: Vec<F16> = k.iter().map(|&x| F16::from_f32(x)).collect();
            let v16: Vec<F16> = v.iter().map(|&x| F16::from_f32(x)).collect();
            let gq16 = gpu.upload(&q16).expect("test op");
            let gk16 = gpu.upload(&k16).expect("test op");
            let gv16 = gpu.upload(&v16).expect("test op");
            let gout16 = gpu
                .alloc_uninitialized::<F16>(batch * n_q * d_head)
                .expect("test op");
            gpu.with_batch(|dev| {
                WgpuFlashAttentionDecodeOps
                    .flash_decode_into(dev, &gq16, &gk16, &gv16, &gout16, cfg)
            })
            .expect("test op");
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gout16),
                &expected,
                5e-3,
                &format!("flash_decode_f16_d{d_head}_kv{kv_len}"),
            );
        }
    }
}

#[test]
fn selective_bind_group_cache_eviction_preserves_unaffected_entries() {
    let Some(gpu) = acquire_metal_or_default() else {
        return;
    };
    // Warm up a persistent resident RMSNorm bind group.
    let x = gpu.upload(&[1.0_f32; 128]).expect("upload");
    let w = gpu.upload(&[1.0_f32; 128]).expect("upload");
    let out = gpu.alloc_uninitialized::<f32>(128).expect("alloc");
    gpu.with_batch(|dev| WgpuRmsNormOps.rms_norm_into(dev, &x, &w, &out, 1, 128, 1e-6))
        .expect("test op");
    let stats_warm = gpu.bind_group_cache_stats();
    assert!(stats_warm.entries >= 1);

    // Churn transient slab allocations (> 256 MiB across many distinct slabs) to
    // force StorageSlabPool recycling & eviction of transient buffers.
    for _ in 0..36 {
        let transient = gpu
            .alloc_uninitialized::<f32>(4 * 1024 * 1024)
            .expect("test op"); // 16 MiB
        drop(transient);
    }

    // Re-running the resident op must still hit the cached bind group with 0 new misses.
    let stats_before = gpu.bind_group_cache_stats();
    gpu.with_batch(|dev| WgpuRmsNormOps.rms_norm_into(dev, &x, &w, &out, 1, 128, 1e-6))
        .expect("test op");
    let stats_after = gpu.bind_group_cache_stats();
    assert_eq!(
        stats_after.misses - stats_before.misses,
        0,
        "evicting unrelated storage slabs must not wipe cached bind groups for live resident buffers"
    );
    assert!(stats_after.hits > stats_before.hits);
}

#[test]
fn flash_decode_vec4_4sg_paged_two_tier_and_multi_query_match_reference_f32_and_f16() {
    let Some(gpu) = acquire_metal_or_default() else {
        return;
    };
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    // 1. Paged & two-tier paths exercise `flash_decode_stage1_vec4_4sg_shader`
    //    across d_head in {64, 96, 128} and kv_len in {1, 2, 3, 4, 128, 129, 256}.
    let batch = 1usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let block_size = 16usize;
    for &(d_head, kv_len) in &[
        (64usize, 1usize),
        (64, 2),
        (64, 3),
        (64, 4),
        (96, 128),
        (128, 129),
        (128, 256),
    ] {
        let num_blocks = kv_len.div_ceil(block_size).max(1);
        let kv_stride = num_blocks * block_size;
        let q: Vec<f32> = (0..batch * n_q * d_head)
            .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let k: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| (((i * 29 + 11) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let v: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| (((i * 17 + 7) % 39) as f32 - 19.0) * 0.04)
            .collect();
        let scale = 1.0 / (d_head as f32).sqrt();

        // Permute physical blocks in reverse order to genuinely test indirection.
        let mut k_paged = vec![0.0_f32; k.len()];
        let mut v_paged = vec![0.0_f32; v.len()];
        let mut block_indices = vec![0_u32; batch * n_kv * num_blocks];
        for h in 0..n_kv {
            for blk in 0..num_blocks {
                let phys = num_blocks - 1 - blk;
                block_indices[h * num_blocks + blk] = phys as u32;
                let src_off = (h * kv_stride + blk * block_size) * d_head;
                let dst_off = (h * kv_stride + phys * block_size) * d_head;
                let n_el = block_size * d_head;
                k_paged[dst_off..dst_off + n_el].copy_from_slice(&k[src_off..src_off + n_el]);
                v_paged[dst_off..dst_off + n_el].copy_from_slice(&v[src_off..src_off + n_el]);
            }
        }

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
        let gq = gpu.upload(&q).expect("upload");
        let gk = gpu.upload(&k).expect("upload");
        let gv = gpu.upload(&v).expect("upload");
        let gkp = gpu.upload(&k_paged).expect("upload");
        let gvp = gpu.upload(&v_paged).expect("upload");
        let gbt = gpu.upload(&block_indices).expect("upload");
        let gout_ref = gpu.alloc_uninitialized::<f32>(q.len()).expect("alloc");
        let gout_paged = gpu.alloc_uninitialized::<f32>(q.len()).expect("alloc");

        gpu.with_batch(|dev| {
            WgpuFlashAttentionDecodeOps.flash_decode_into(dev, &gq, &gk, &gv, &gout_ref, cfg)?;
            WgpuFlashAttentionDecodeOps.flash_decode_paged_into(
                dev,
                &gq,
                &gkp,
                &gvp,
                &gbt,
                &gout_paged,
                cfg,
                num_blocks,
                block_size,
                kv_len,
            )
        })
        .expect("paged flash_decode");
        let ref_vals = dl(&gpu, &gout_ref);
        assert_close_f32(
            &dl(&gpu, &gout_paged),
            &ref_vals,
            1e-4,
            &format!("paged_vec4_f32_d{d_head}_kv{kv_len}"),
        );

        // Two-tier split (tier1 + tier2) when kv_len >= 2
        if kv_len >= 2 {
            let t1_len = kv_len / 2;
            let t2_len = kv_len - t1_len;
            let mut k2 = vec![0.0_f32; batch * n_kv * t2_len * d_head];
            let mut v2 = vec![0.0_f32; batch * n_kv * t2_len * d_head];
            for h in 0..n_kv {
                let src = (h * kv_stride + t1_len) * d_head;
                let dst = h * t2_len * d_head;
                let n_el = t2_len * d_head;
                k2[dst..dst + n_el].copy_from_slice(&k[src..src + n_el]);
                v2[dst..dst + n_el].copy_from_slice(&v[src..src + n_el]);
            }
            let gk2 = gpu.upload(&k2).expect("upload");
            let gv2 = gpu.upload(&v2).expect("upload");
            let gout_2t = gpu.alloc_uninitialized::<f32>(q.len()).expect("alloc");
            let cfg_t1 = FlashDecodeConfig {
                kv_len: t1_len,
                ..cfg
            };
            gpu.with_batch(|dev| {
                WgpuFlashAttentionDecodeOps.flash_decode_two_tier_into(
                    dev, &gq, &gk, &gv, &gk2, &gv2, &gout_2t, cfg_t1, t2_len, t2_len,
                )
            })
            .expect("two_tier flash_decode");
            assert_close_f32(
                &dl(&gpu, &gout_2t),
                &ref_vals,
                1e-4,
                &format!("two_tier_vec4_f32_d{d_head}_kv{kv_len}"),
            );
        }
    }

    // 2. Multi-query causal `flash_decode_multi_query_into` across seq_q = 1..=8,
    //    both vec4_4sg (d_head=64,96,128) and scalar fallback (d_head=66),
    //    with and without sliding window + sink, in f32 and F16.
    for &(d_head, seq_q, kv_len, window_size, num_sink_tokens) in &[
        (64usize, 1usize, 1usize, None, 0usize),
        (64, 2, 2, None, 0),
        (64, 4, 16, None, 0),
        (96, 5, 129, None, 0),
        (128, 4, 132, None, 0),
        (128, 8, 136, None, 0),
        (128, 8, 256, Some(32), 4),
        (66, 4, 20, None, 0),
    ] {
        let kv_stride = kv_len + 8;
        let q: Vec<f32> = (0..batch * n_q * seq_q * d_head)
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let k: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| (((i * 31 + 7) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let v: Vec<f32> = (0..batch * n_kv * kv_stride * d_head)
            .map(|i| (((i * 13 + 11) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let scale = 1.0 / (d_head as f32).sqrt();

        // Exact f64 causal multi-query oracle
        let mut expected = vec![0.0_f32; q.len()];
        let n_rep = n_q / n_kv;
        for h in 0..n_q {
            let kvh = h / n_rep;
            for qi in 0..seq_q {
                let end_pos = kv_len - seq_q + 1 + qi;
                let (sink_end, win_start) = match window_size {
                    None => (0, 0),
                    Some(w) => {
                        let s = num_sink_tokens.min(end_pos);
                        (s, end_pos.saturating_sub(w).max(s))
                    }
                };
                let mut vis = Vec::new();
                for p in 0..sink_end {
                    vis.push(p);
                }
                for p in win_start..end_pos {
                    vis.push(p);
                }
                let qo_base = (h * seq_q + qi) * d_head;
                let mut scores = Vec::with_capacity(vis.len());
                let mut max_s = f64::NEG_INFINITY;
                for &pos in &vis {
                    let mut dot = 0.0_f64;
                    for d in 0..d_head {
                        dot += f64::from(q[qo_base + d])
                            * f64::from(k[(kvh * kv_stride + pos) * d_head + d]);
                    }
                    let s = dot * f64::from(scale);
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0_f64;
                let ws: Vec<f64> = scores
                    .iter()
                    .map(|&s| {
                        let w = (s - max_s).exp();
                        denom += w;
                        w
                    })
                    .collect();
                for d in 0..d_head {
                    let mut acc = 0.0_f64;
                    for (&pos, &w) in vis.iter().zip(ws.iter()) {
                        acc += (w / denom) * f64::from(v[(kvh * kv_stride + pos) * d_head + d]);
                    }
                    expected[qo_base + d] = acc as f32;
                }
            }
        }

        let cfg = FlashDecodeConfig {
            batch,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale,
            window_size,
            num_sink_tokens,
        };
        let gq = gpu.upload(&q).expect("upload");
        let gk = gpu.upload(&k).expect("upload");
        let gv = gpu.upload(&v).expect("upload");
        let gout = gpu.alloc_uninitialized::<f32>(q.len()).expect("alloc");
        gpu.with_batch(|dev| {
            WgpuFlashAttentionDecodeOps
                .flash_decode_multi_query_into(dev, &gq, &gk, &gv, &gout, cfg, seq_q)
        })
        .expect("flash_decode_multi_query f32");
        assert_close_f32(
            &dl(&gpu, &gout),
            &expected,
            1e-4,
            &format!("flash_decode_mq_f32_d{d_head}_m{seq_q}_kv{kv_len}"),
        );

        if has_f16 {
            let q16: Vec<F16> = q.iter().map(|&x| F16::from_f32(x)).collect();
            let k16: Vec<F16> = k.iter().map(|&x| F16::from_f32(x)).collect();
            let v16: Vec<F16> = v.iter().map(|&x| F16::from_f32(x)).collect();
            let gq16 = gpu.upload(&q16).expect("upload");
            let gk16 = gpu.upload(&k16).expect("upload");
            let gv16 = gpu.upload(&v16).expect("upload");
            let gout16 = gpu.alloc_uninitialized::<F16>(q.len()).expect("alloc");
            gpu.with_batch(|dev| {
                WgpuFlashAttentionDecodeOps
                    .flash_decode_multi_query_into(dev, &gq16, &gk16, &gv16, &gout16, cfg, seq_q)
            })
            .expect("flash_decode_multi_query f16");
            assert_close_f32(
                &dl_f16_as_f32(&gpu, &gout16),
                &expected,
                5e-3,
                &format!("flash_decode_mq_f16_d{d_head}_m{seq_q}_kv{kv_len}"),
            );
        }
    }

    // Reject invalid seq_q > 8, kv_len < seq_q, and output aliasing.
    let gq_s = gpu.upload(&[1.0_f32; 4 * 64]).expect("upload");
    let gk_s = gpu.upload(&[1.0_f32; 4 * 64]).expect("upload");
    let gv_s = gpu.upload(&[1.0_f32; 4 * 64]).expect("upload");
    let gout_s = gpu.alloc_uninitialized::<f32>(4 * 64).expect("alloc");
    let bad_cfg = FlashDecodeConfig {
        batch: 1,
        n_q: 1,
        n_kv: 1,
        d_head: 64,
        kv_stride: 4,
        kv_len: 2,
        scale: 0.125,
        window_size: None,
        num_sink_tokens: 0,
    };
    assert!(
        WgpuFlashAttentionDecodeOps
            .flash_decode_multi_query_into(&gpu, &gq_s, &gk_s, &gv_s, &gout_s, bad_cfg, 4)
            .is_err(),
        "kv_len < seq_q must error"
    );
    assert!(
        WgpuFlashAttentionDecodeOps
            .flash_decode_multi_query_into(
                &gpu,
                &gq_s,
                &gk_s,
                &gv_s,
                &gq_s,
                FlashDecodeConfig {
                    kv_len: 4,
                    ..bad_cfg
                },
                4
            )
            .is_err(),
        "output aliasing q must error"
    );

    // Verify qk_norm_rope_kv_write rejects output aliasing cos / q_norm_weight.
    let gqkv_a = gpu.upload(&[0.0_f32; 3 * 64]).expect("upload");
    let gwn_a = gpu.upload(&[1.0_f32; 64]).expect("upload");
    let gcos_a = gpu.upload(&[1.0_f32; 64]).expect("upload");
    let gsin_a = gpu.upload(&[0.0_f32; 64]).expect("upload");
    let gkc_a = gpu.alloc_uninitialized::<f32>(64).expect("alloc");
    let gvc_a = gpu.alloc_uninitialized::<f32>(64).expect("alloc");
    let qk_cfg = QkNormRopeKvWriteConfig {
        batch: 1,
        seq_len: 1,
        n_q: 1,
        n_kv: 1,
        d_head: 64,
        pos_offset: 0,
        kv_stride: 1,
        kv_write_offset: 0,
        eps: 1e-6,
        apply_qk_norm: true,
    };
    assert!(
        WgpuRotaryEmbeddingOps
            .qk_norm_rope_kv_write_into(
                &gpu, &gqkv_a, &gwn_a, &gwn_a, &gcos_a, &gsin_a, &gcos_a, &gkc_a, &gvc_a, qk_cfg,
            )
            .is_err(),
        "q_out aliasing cos must error"
    );
    assert!(
        WgpuRotaryEmbeddingOps
            .qk_norm_rope_kv_write_into(
                &gpu, &gqkv_a, &gwn_a, &gwn_a, &gcos_a, &gsin_a, &gwn_a, &gkc_a, &gvc_a, qk_cfg,
            )
            .is_err(),
        "q_out aliasing q_norm_weight must error"
    );
}
