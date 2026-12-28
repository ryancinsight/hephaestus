//! GPU vs Host parity contract tests for Cycle 17 zero-D2H `SparseDepthLoopOps`,
//! `RowIndexedDecodeOps`, and `SparseRouterMlpOps` (`f32` and `F16`, batched indirect dispatch).
#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use eunomia::{F16, Pod};
use hephaestus_core::{
    ComputeDevice, DeviceBuffer, DeviceFeature, FlashDecodeConfig, HeadMaskedFlashDecodeConfig,
    ModRouteConfig, MohHeadExpandConfig, MolHaltStepConfig, RotaryEmbeddingOps,
    RowIndexedDecodeOps, SparseDepthLoopOps, SparseRouterConfig, SparseRouterMlpConfig,
    SparseRouterMlpOps, SparseRouterScoreKind, quantize_q4_group64_f32, quantize_q8_group64_f32,
};
use hephaestus_host::{
    HostDevice, HostRotaryEmbeddingOps, HostRowIndexedDecodeOps, HostSparseDepthLoopOps,
    HostSparseRouterMlpOps,
};
use hephaestus_wgpu::{
    WgpuDevice, WgpuRotaryEmbeddingOps, WgpuRowIndexedDecodeOps, WgpuSparseDepthLoopOps,
    WgpuSparseRouterMlpOps,
};

fn dl<D: ComputeDevice, T: Pod>(dev: &D, buf: &D::Buffer<T>) -> Vec<T> {
    let mut out = vec![T::zeroed(); buf.len()];
    dev.download(buf, &mut out).unwrap();
    out
}

fn gpu_device() -> Option<WgpuDevice> {
    let mut limits = WgpuDevice::default_device_limits();
    limits.max_storage_buffers_per_shader_stage = Some(10);
    limits.max_buffers_and_acceleration_structures_per_shader_stage = Some(11);
    WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
        "hephaestus-sparse-depth-loop-test",
        hephaestus_core::DevicePreference::HighPerformance,
        &[DeviceFeature::Subgroups, DeviceFeature::ShaderF16],
        limits,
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

fn det_vec(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (i as f32 * 0.73 + seed * 1.91).sin() * scale)
        .collect()
}

fn quant_pair(w: &[f32], n: usize, k: usize, is_q8: bool) -> (Vec<u32>, Vec<u32>) {
    if is_q8 {
        let p = quantize_q8_group64_f32(w, n, k).unwrap();
        (p.q_weights, p.scales_biases)
    } else {
        let p = quantize_q4_group64_f32(w, n, k).unwrap();
        (p.q_weights, p.scales_biases)
    }
}

fn pack_slab(parts: &[Vec<u32>]) -> Vec<u32> {
    let mut out = Vec::new();
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

#[test]
fn mol_halt_step_soft_and_hard_parity_f32_and_f16() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let rows = 8usize;
    let hidden = 64usize;
    let h_data = det_vec(rows * hidden, 1.0, 0.8);
    let norm_data = (0..hidden)
        .map(|i| 0.8 + 0.4 * (i as f32 * 0.31).cos())
        .collect::<Vec<_>>();
    let gate_w = det_vec(hidden, 3.0, 0.5);

    // Push some rows strongly positive so hard exit triggers staggered across rows.
    let mut h_stag = h_data.clone();
    for r in 0..rows {
        let sign = if r % 2 == 0 { 3.5 } else { -3.5 };
        for c in 0..hidden {
            h_stag[r * hidden + c] = sign * gate_w[c];
        }
    }

    for (hard_exit, allow_exit, gate_b) in [
        (false, false, 0.25_f32),
        (true, true, 0.85_f32),
        (true, true, 80.0_f32), // forces all rows to exit -> n_active == 0!
    ] {
        let cfg = MolHaltStepConfig {
            rows,
            hidden,
            is_last_loop: false,
            hard_exit,
            allow_exit,
            is_first_accum: true,
            exit_threshold: 0.7,
            norm_eps: 1e-5,
            has_pre_norm: true,
            norm_feature_weight: 0.2,
        };
        let remain_init = vec![1.0_f32; rows];
        let cum_init = vec![0.0_f32; rows];
        let active_init = vec![1_u32; rows];
        let mol_init = vec![0.0_f32; rows * hidden];

        // Host step 0 + step 1
        let h_h = host.upload(&h_stag).unwrap();
        let h_n = host.upload(&norm_data).unwrap();
        let h_gw = host.upload(&gate_w).unwrap();
        let h_rem = host.upload(&remain_init).unwrap();
        let h_cum = host.upload(&cum_init).unwrap();
        let h_act = host.upload(&active_init).unwrap();
        let h_mol = host.upload(&mol_init).unwrap();
        let h_ar = host.alloc_zeroed::<u32>(rows).unwrap();
        let h_ac = host.alloc_zeroed::<u32>(4).unwrap();
        HostSparseDepthLoopOps
            .mol_halt_step_into(
                &host, &h_h, &h_n, &h_gw, gate_b, &h_rem, &h_cum, &h_act, &h_mol, &h_ar, &h_ac, cfg,
            )
            .unwrap();
        let cfg_last = MolHaltStepConfig {
            is_last_loop: true,
            is_first_accum: false,
            ..cfg
        };
        HostSparseDepthLoopOps
            .mol_halt_step_into(
                &host, &h_h, &h_n, &h_gw, gate_b, &h_rem, &h_cum, &h_act, &h_mol, &h_ar, &h_ac,
                cfg_last,
            )
            .unwrap();
        let exp_mol_step0_and_last = dl(&host, &h_mol);
        let exp_ac_last = dl(&host, &h_ac);
        assert_eq!(exp_ac_last, [0, 1, 1, 0]);

        // GPU f32
        let g_h = gpu.upload(&h_stag).unwrap();
        let g_n = gpu.upload(&norm_data).unwrap();
        let g_gw = gpu.upload(&gate_w).unwrap();
        let g_rem = gpu.upload(&remain_init).unwrap();
        let g_cum = gpu.upload(&cum_init).unwrap();
        let g_act = gpu.upload(&active_init).unwrap();
        let g_mol = gpu.upload(&mol_init).unwrap();
        let g_ar = gpu.alloc_zeroed::<u32>(rows).unwrap();
        let g_ac = gpu.alloc_zeroed::<u32>(4).unwrap();
        gpu.with_batch(|d| {
            WgpuSparseDepthLoopOps.mol_halt_step_into(
                d, &g_h, &g_n, &g_gw, gate_b, &g_rem, &g_cum, &g_act, &g_mol, &g_ar, &g_ac, cfg,
            )?;
            WgpuSparseDepthLoopOps.mol_halt_step_into(
                d, &g_h, &g_n, &g_gw, gate_b, &g_rem, &g_cum, &g_act, &g_mol, &g_ar, &g_ac,
                cfg_last,
            )
        })
        .unwrap();
        assert_close(
            &dl(&gpu, &g_mol),
            &exp_mol_step0_and_last,
            1e-4,
            "mol_f32_final",
        );
        assert_eq!(dl(&gpu, &g_ac), [0, 1, 1, 0]);

        // GPU step 0 alone vs host step 0 alone (verify n_active + row compaction)
        let h_rem0 = host.upload(&remain_init).unwrap();
        let h_cum0 = host.upload(&cum_init).unwrap();
        let h_act0 = host.upload(&active_init).unwrap();
        let h_mol0 = host.upload(&mol_init).unwrap();
        let h_ar0 = host.alloc_zeroed::<u32>(rows).unwrap();
        let h_ac0 = host.alloc_zeroed::<u32>(4).unwrap();
        HostSparseDepthLoopOps
            .mol_halt_step_into(
                &host, &h_h, &h_n, &h_gw, gate_b, &h_rem0, &h_cum0, &h_act0, &h_mol0, &h_ar0,
                &h_ac0, cfg,
            )
            .unwrap();
        let exp_ac0 = dl(&host, &h_ac0);
        let exp_ar0 = dl(&host, &h_ar0);
        let n0 = exp_ac0[0] as usize;
        if gate_b > 10.0 {
            assert_eq!(n0, 0, "high bias must exit all rows");
        }

        let g_rem0 = gpu.upload(&remain_init).unwrap();
        let g_cum0 = gpu.upload(&cum_init).unwrap();
        let g_act0 = gpu.upload(&active_init).unwrap();
        let g_mol0 = gpu.upload(&mol_init).unwrap();
        let g_ar0 = gpu.alloc_zeroed::<u32>(rows).unwrap();
        let g_ac0 = gpu.alloc_zeroed::<u32>(4).unwrap();
        WgpuSparseDepthLoopOps
            .mol_halt_step_into(
                &gpu, &g_h, &g_n, &g_gw, gate_b, &g_rem0, &g_cum0, &g_act0, &g_mol0, &g_ar0,
                &g_ac0, cfg,
            )
            .unwrap();
        let got_ac0 = dl(&gpu, &g_ac0);
        let got_ar0 = dl(&gpu, &g_ar0);
        assert_eq!(got_ac0, exp_ac0, "mol step0 active_count mismatch");
        assert_eq!(&got_ar0[..n0], &exp_ar0[..n0], "mol step0 active_rows");

        // GPU F16
        if gpu.supports_device_feature(DeviceFeature::ShaderF16) {
            let g_h16 = gpu.upload(&f16_vec(&h_stag)).unwrap();
            let g_n16 = gpu.upload(&f16_vec(&norm_data)).unwrap();
            let g_rem16 = gpu.upload(&remain_init).unwrap();
            let g_cum16 = gpu.upload(&cum_init).unwrap();
            let g_act16 = gpu.upload(&active_init).unwrap();
            let g_mol16 = gpu.upload(&f16_vec(&mol_init)).unwrap();
            let g_ar16 = gpu.alloc_zeroed::<u32>(rows).unwrap();
            let g_ac16 = gpu.alloc_zeroed::<u32>(4).unwrap();
            gpu.with_batch(|d| {
                WgpuSparseDepthLoopOps.mol_halt_step_into(
                    d, &g_h16, &g_n16, &g_gw, gate_b, &g_rem16, &g_cum16, &g_act16, &g_mol16,
                    &g_ar16, &g_ac16, cfg,
                )?;
                WgpuSparseDepthLoopOps.mol_halt_step_into(
                    d, &g_h16, &g_n16, &g_gw, gate_b, &g_rem16, &g_cum16, &g_act16, &g_mol16,
                    &g_ar16, &g_ac16, cfg_last,
                )
            })
            .unwrap();
            assert_close(
                &f32_from_f16(&dl(&gpu, &g_mol16)),
                &exp_mol_step0_and_last,
                2e-2,
                "mol_f16_final",
            );
        }
    }
}

#[test]
fn mod_route_tokens_topk_and_threshold_parity() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let batch = 2usize;
    let seq_len = 6usize;
    let max_rows = batch * seq_len;
    let hidden = 64usize;
    let x = det_vec(max_rows * hidden, 2.0, 0.6);
    let norm = vec![1.0_f32; hidden];
    let rw = det_vec(hidden, 5.0, 0.12);
    let parent_mask: Vec<u32> = (0..max_rows).map(|i| u32::from(i % 3 != 1)).collect();

    for (use_threshold, has_parent_active) in [(false, false), (false, true), (true, true)] {
        let cfg = ModRouteConfig {
            batch,
            seq_len,
            hidden,
            capacity: 3,
            threshold: 0.5,
            use_threshold,
            has_parent_active,
            norm_eps: 1e-5,
            has_pre_norm: true,
            norm_feature_weight: 0.15,
        };
        let hx = host.upload(&x).unwrap();
        let hn = host.upload(&norm).unwrap();
        let hr = host.upload(&rw).unwrap();
        let hp = host.upload(&parent_mask).unwrap();
        let h_rows = host.alloc_zeroed::<u32>(max_rows).unwrap();
        let h_w = host.alloc_zeroed::<f32>(max_rows).unwrap();
        let h_cnt = host.alloc_zeroed::<u32>(4).unwrap();
        HostSparseDepthLoopOps
            .mod_route_tokens_into(&host, &hx, &hn, &hr, -0.05, &hp, &h_rows, &h_w, &h_cnt, cfg)
            .unwrap();
        let exp_cnt = dl(&host, &h_cnt);
        let exp_rows = dl(&host, &h_rows);
        let exp_w = dl(&host, &h_w);
        let n = exp_cnt[0] as usize;

        let gx = gpu.upload(&x).unwrap();
        let gn = gpu.upload(&norm).unwrap();
        let gr = gpu.upload(&rw).unwrap();
        let gp = gpu.upload(&parent_mask).unwrap();
        let g_rows = gpu.alloc_zeroed::<u32>(max_rows).unwrap();
        let g_w = gpu.alloc_zeroed::<f32>(max_rows).unwrap();
        let g_cnt = gpu.alloc_zeroed::<u32>(4).unwrap();
        WgpuSparseDepthLoopOps
            .mod_route_tokens_into(&gpu, &gx, &gn, &gr, -0.05, &gp, &g_rows, &g_w, &g_cnt, cfg)
            .unwrap();
        let got_cnt = dl(&gpu, &g_cnt);
        let got_rows = dl(&gpu, &g_rows);
        let got_w = dl(&gpu, &g_w);
        assert_eq!(got_cnt, exp_cnt, "mod count");
        assert_eq!(&got_rows[..n], &exp_rows[..n], "mod rows");
        assert_close(&got_w[..n], &exp_w[..n], 1e-4, "mod weights");
    }
}

#[test]
fn sparse_router_mlp_and_moh_parity_f32_and_f16() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let rows = 5usize;
    let hidden = 64usize;
    let mlp_hidden = 16usize;
    let num_slots = 6usize;
    let top_k = 2usize;
    let x = det_vec(rows * hidden, 4.0, 0.9);
    let norm = det_vec(hidden, 6.0, 0.3)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect::<Vec<_>>();
    let w1 = det_vec(mlp_hidden * hidden, 7.0, 0.25);
    let b1 = det_vec(mlp_hidden, 8.0, 0.15);
    let w2 = det_vec(num_slots * mlp_hidden, 9.0, 0.4);
    let b2 = det_vec(num_slots, 10.0, 0.2);
    let lb = det_vec(num_slots, 11.0, 0.05);

    for score_kind in [
        SparseRouterScoreKind::Softmax,
        SparseRouterScoreKind::Sigmoid,
    ] {
        let cfg = SparseRouterMlpConfig {
            base: SparseRouterConfig {
                rows,
                hidden,
                num_slots,
                top_k,
                score_kind,
                norm_eps: 1e-5,
                logit_softcap: Some(4.0),
                norm_topk_prob: true,
                routed_scale: 1.5,
                has_pre_norm: true,
            },
            mlp_hidden,
            has_bias: true,
            norm_feature_weight: 0.3,
        };
        let hx = host.upload(&x).unwrap();
        let hn = host.upload(&norm).unwrap();
        let hw1 = host.upload(&w1).unwrap();
        let hb1 = host.upload(&b1).unwrap();
        let hw2 = host.upload(&w2).unwrap();
        let hb2 = host.upload(&b2).unwrap();
        let hlb = host.upload(&lb).unwrap();
        let hi = host.alloc_zeroed::<u32>(rows * top_k).unwrap();
        let hw = host.alloc_zeroed::<f32>(rows * top_k).unwrap();
        HostSparseRouterMlpOps
            .sparse_router_mlp_topk_into(
                &host, &hx, &hn, &hw1, &hb1, &hw2, &hb2, &hlb, &hi, &hw, cfg,
            )
            .unwrap();
        let exp_idx = dl(&host, &hi);
        let exp_w = dl(&host, &hw);

        let gx = gpu.upload(&x).unwrap();
        let gn = gpu.upload(&norm).unwrap();
        let gw1 = gpu.upload(&w1).unwrap();
        let gb1 = gpu.upload(&b1).unwrap();
        let gw2 = gpu.upload(&w2).unwrap();
        let gb2 = gpu.upload(&b2).unwrap();
        let glb = gpu.upload(&lb).unwrap();
        let gi = gpu.alloc_zeroed::<u32>(rows * top_k).unwrap();
        let gw = gpu.alloc_zeroed::<f32>(rows * top_k).unwrap();
        WgpuSparseRouterMlpOps
            .sparse_router_mlp_topk_into(
                &gpu, &gx, &gn, &gw1, &gb1, &gw2, &gb2, &glb, &gi, &gw, cfg,
            )
            .unwrap();
        assert_eq!(dl(&gpu, &gi), exp_idx, "mlp router idx");
        assert_close(&dl(&gpu, &gw), &exp_w, 1e-4, "mlp router weights");

        // MoH expansion (grouped)
        let moh_cfg = MohHeadExpandConfig {
            n_heads: 16,
            n_kv_heads: 8,
            num_shared_heads: 2,
            shared_weight_scale: 1.0,
            route_by_kv_group: true,
        };
        let h_hw = host.alloc_zeroed::<f32>(rows * moh_cfg.n_heads).unwrap();
        HostSparseRouterMlpOps
            .moh_router_mlp_weights_into(
                &host, &hx, &hn, &hw1, &hb1, &hw2, &hb2, &hlb, &h_hw, cfg, moh_cfg,
            )
            .unwrap();
        let exp_hw = dl(&host, &h_hw);

        let g_hw = gpu.alloc_zeroed::<f32>(rows * moh_cfg.n_heads).unwrap();
        WgpuSparseRouterMlpOps
            .moh_router_mlp_weights_into(
                &gpu, &gx, &gn, &gw1, &gb1, &gw2, &gb2, &glb, &g_hw, cfg, moh_cfg,
            )
            .unwrap();
        assert_close(&dl(&gpu, &g_hw), &exp_hw, 1e-4, "mlp moh f32");

        if gpu.supports_device_feature(DeviceFeature::ShaderF16) {
            let gx16 = gpu.upload(&f16_vec(&x)).unwrap();
            let gn16 = gpu.upload(&f16_vec(&norm)).unwrap();
            let g_hw16 = gpu.alloc_zeroed::<F16>(rows * moh_cfg.n_heads).unwrap();
            WgpuSparseRouterMlpOps
                .moh_router_mlp_weights_into(
                    &gpu, &gx16, &gn16, &gw1, &gb1, &gw2, &gb2, &glb, &g_hw16, cfg, moh_cfg,
                )
                .unwrap();
            assert_close(
                &f32_from_f16(&dl(&gpu, &g_hw16)),
                &exp_hw,
                1e-2,
                "mlp moh f16",
            );
        }
    }
}

#[test]
fn row_indexed_indirect_quant_moe_flash_decode_and_gather_scatter_parity() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let max_rows = 8usize;
    let hidden = 64usize;
    let inter = 64usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let d_head = 16usize;
    let kv_stride = 16usize;
    let kv_len = 12usize;
    let num_experts = 4usize;
    let top_k = 2usize;

    let src = det_vec(max_rows * hidden, 1.5, 0.7);
    let w_proj = det_vec(hidden * hidden, 2.5, 0.35);
    let w_gate = det_vec(inter * hidden, 3.5, 0.35);
    let w_up = det_vec(inter * hidden, 4.5, 0.35);
    let k_cache = det_vec(max_rows * n_kv * kv_stride * d_head, 5.5, 0.4);
    let v_cache = det_vec(max_rows * n_kv * kv_stride * d_head, 6.5, 0.4);
    let q_all = det_vec(max_rows * n_q * d_head, 7.5, 0.5);
    let hw_all = vec![1.0_f32, 0.0, 0.8, 0.5]
        .into_iter()
        .cycle()
        .take(max_rows * n_q)
        .collect::<Vec<_>>();
    let exp_idx = vec![0_u32, 2, 1, 3, 2, 0, 3, 1, 0, 1, 2, 3, 1, 2, 3, 0];
    let exp_wt = vec![
        0.6_f32, 0.4, 0.7, 0.3, 0.5, 0.5, 0.8, 0.2, 0.9, 0.1, 0.55, 0.45, 0.65, 0.35, 0.4, 0.6,
    ];

    let hm_cfg = HeadMaskedFlashDecodeConfig {
        base: FlashDecodeConfig {
            batch: max_rows,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: Some(6),
            num_sink_tokens: 2,
        },
        num_shared_kv_heads: 1,
        routed_window_size: Some(3),
        routed_sink_tokens: 1,
    };

    for is_q8 in [false, true] {
        let (wq, wsb) = quant_pair(&w_proj, hidden, hidden, is_q8);
        let (gq, gsb) = quant_pair(&w_gate, inter, hidden, is_q8);
        let (uq, usb) = quant_pair(&w_up, inter, hidden, is_q8);
        let mut eg_q = Vec::new();
        let mut eg_sb = Vec::new();
        let mut eu_q = Vec::new();
        let mut eu_sb = Vec::new();
        let mut ed_q = Vec::new();
        let mut ed_sb = Vec::new();
        for e in 0..num_experts {
            let eg = det_vec(inter * hidden, 10.0 + e as f32, 0.3);
            let eu = det_vec(inter * hidden, 20.0 + e as f32, 0.3);
            let ed = det_vec(hidden * inter, 30.0 + e as f32, 0.3);
            let (a, b) = quant_pair(&eg, inter, hidden, is_q8);
            let (c, d) = quant_pair(&eu, inter, hidden, is_q8);
            let (f, g) = quant_pair(&ed, hidden, inter, is_q8);
            eg_q.push(a);
            eg_sb.push(b);
            eu_q.push(c);
            eu_sb.push(d);
            ed_q.push(f);
            ed_sb.push(g);
        }
        let eg_q = pack_slab(&eg_q);
        let eg_sb = pack_slab(&eg_sb);
        let eu_q = pack_slab(&eu_q);
        let eu_sb = pack_slab(&eu_sb);
        let ed_q = pack_slab(&ed_q);
        let ed_sb = pack_slab(&ed_sb);

        for n_active in [0_u32, 2, 5] {
            let row_ids: Vec<u32> = vec![7, 2, 5, 0, 4, 1, 6, 3];
            let row_w: Vec<f32> = (0..max_rows).map(|i| 0.3 + 0.1 * i as f32).collect();
            let active_count = [n_active, 1, 1, 0];
            let n_act = n_active as usize;

            let sentinel = vec![-9.0_f32; max_rows * hidden];
            let dst_init = det_vec(max_rows * hidden, 9.0, 0.2);

            // Host reference
            let h_src = host.upload(&src).unwrap();
            let h_ids = host.upload(&row_ids).unwrap();
            let h_rw = host.upload(&row_w).unwrap();
            let h_ac = host.upload(&active_count).unwrap();
            let h_gath = host.upload(&sentinel).unwrap();
            let h_dst = host.upload(&dst_init).unwrap();
            let h_wq = host.upload(&wq).unwrap();
            let h_wsb = host.upload(&wsb).unwrap();
            let h_gq = host.upload(&gq).unwrap();
            let h_gsb = host.upload(&gsb).unwrap();
            let h_uq = host.upload(&uq).unwrap();
            let h_usb = host.upload(&usb).unwrap();
            let h_out_mm = host.upload(&sentinel).unwrap();
            let h_out_sw = host.upload(&sentinel).unwrap();
            let h_out_hm = host.upload(&sentinel).unwrap();
            let h_egq = host.upload(&eg_q).unwrap();
            let h_egsb = host.upload(&eg_sb).unwrap();
            let h_euq = host.upload(&eu_q).unwrap();
            let h_eusb = host.upload(&eu_sb).unwrap();
            let h_edq = host.upload(&ed_q).unwrap();
            let h_edsb = host.upload(&ed_sb).unwrap();
            let h_eidx = host.upload(&exp_idx).unwrap();
            let h_ewt = host.upload(&exp_wt).unwrap();
            let h_moe_mid = host.alloc_zeroed::<f32>(max_rows * top_k * inter).unwrap();
            let h_moe_out = host.upload(&sentinel).unwrap();
            let h_q = host.upload(&q_all).unwrap();
            let h_k = host.upload(&k_cache).unwrap();
            let h_v = host.upload(&v_cache).unwrap();
            let h_hw = host.upload(&hw_all).unwrap();
            let h_fd_out = host.alloc_zeroed::<f32>(max_rows * n_q * d_head).unwrap();

            HostSparseDepthLoopOps
                .gather_rows_into(&host, &h_src, &h_ids, &h_ac, &h_gath, max_rows, hidden)
                .unwrap();
            HostRowIndexedDecodeOps
                .quant_matmul_active_rows_into(
                    &host, &h_gath, &h_wq, &h_wsb, &h_ac, &h_out_mm, max_rows, hidden, hidden,
                    is_q8,
                )
                .unwrap();
            HostRowIndexedDecodeOps
                .quant_gate_up_swiglu_active_rows_into(
                    &host, &h_gath, &h_gq, &h_gsb, &h_uq, &h_usb, &h_ac, &h_out_sw, max_rows,
                    inter, hidden, is_q8,
                )
                .unwrap();
            HostRowIndexedDecodeOps
                .quant_matmul_head_masked_active_rows_into(
                    &host, &h_gath, &h_wq, &h_wsb, &h_hw, &h_ac, &h_out_hm, max_rows, hidden,
                    hidden, n_q, d_head, true, is_q8,
                )
                .unwrap();
            HostRowIndexedDecodeOps
                .quant_moe_gate_up_swiglu_active_rows_into(
                    &host,
                    &h_gath,
                    &h_eidx,
                    &h_egq,
                    &h_egsb,
                    &h_euq,
                    &h_eusb,
                    &h_ac,
                    &h_moe_mid,
                    max_rows,
                    num_experts,
                    top_k,
                    inter,
                    hidden,
                    is_q8,
                )
                .unwrap();
            HostRowIndexedDecodeOps
                .quant_moe_down_reduce_active_rows_into(
                    &host,
                    &h_moe_mid,
                    &h_eidx,
                    &h_ewt,
                    &h_edq,
                    &h_edsb,
                    &h_ac,
                    &h_moe_out,
                    max_rows,
                    num_experts,
                    top_k,
                    hidden,
                    inter,
                    false,
                    is_q8,
                )
                .unwrap();
            HostRowIndexedDecodeOps
                .flash_decode_row_indexed_into(
                    &host, &h_q, &h_k, &h_v, &h_hw, &h_ids, &h_ac, &h_fd_out, max_rows, hm_cfg,
                    true,
                )
                .unwrap();
            HostSparseDepthLoopOps
                .scatter_add_weighted_rows_into(
                    &host, &h_out_mm, &h_ids, &h_rw, &h_ac, &h_dst, max_rows, hidden,
                )
                .unwrap();

            // GPU — all chained inside ONE batch with zero CPU readback between passes!
            let g_src = gpu.upload(&src).unwrap();
            let g_ids = gpu.upload(&row_ids).unwrap();
            let g_rw = gpu.upload(&row_w).unwrap();
            let g_ac = gpu.upload(&active_count).unwrap();
            let g_gath = gpu.upload(&sentinel).unwrap();
            let g_dst = gpu.upload(&dst_init).unwrap();
            let g_wq = gpu.upload(&wq).unwrap();
            let g_wsb = gpu.upload(&wsb).unwrap();
            let g_gq = gpu.upload(&gq).unwrap();
            let g_gsb = gpu.upload(&gsb).unwrap();
            let g_uq = gpu.upload(&uq).unwrap();
            let g_usb = gpu.upload(&usb).unwrap();
            let g_out_mm = gpu.upload(&sentinel).unwrap();
            let g_out_sw = gpu.upload(&sentinel).unwrap();
            let g_out_hm = gpu.upload(&sentinel).unwrap();
            let g_egq = gpu.upload(&eg_q).unwrap();
            let g_egsb = gpu.upload(&eg_sb).unwrap();
            let g_euq = gpu.upload(&eu_q).unwrap();
            let g_eusb = gpu.upload(&eu_sb).unwrap();
            let g_edq = gpu.upload(&ed_q).unwrap();
            let g_edsb = gpu.upload(&ed_sb).unwrap();
            let g_eidx = gpu.upload(&exp_idx).unwrap();
            let g_ewt = gpu.upload(&exp_wt).unwrap();
            let g_moe_mid = gpu.alloc_zeroed::<f32>(max_rows * top_k * inter).unwrap();
            let g_moe_out = gpu.upload(&sentinel).unwrap();
            let g_q = gpu.upload(&q_all).unwrap();
            let g_k = gpu.upload(&k_cache).unwrap();
            let g_v = gpu.upload(&v_cache).unwrap();
            let g_hw = gpu.upload(&hw_all).unwrap();
            let g_fd_out = gpu.alloc_zeroed::<f32>(max_rows * n_q * d_head).unwrap();

            gpu.with_batch(|d| {
                WgpuSparseDepthLoopOps
                    .gather_rows_into(d, &g_src, &g_ids, &g_ac, &g_gath, max_rows, hidden)?;
                WgpuRowIndexedDecodeOps.quant_matmul_active_rows_into(
                    d, &g_gath, &g_wq, &g_wsb, &g_ac, &g_out_mm, max_rows, hidden, hidden, is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_gate_up_swiglu_active_rows_into(
                    d, &g_gath, &g_gq, &g_gsb, &g_uq, &g_usb, &g_ac, &g_out_sw, max_rows, inter,
                    hidden, is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_matmul_head_masked_active_rows_into(
                    d, &g_gath, &g_wq, &g_wsb, &g_hw, &g_ac, &g_out_hm, max_rows, hidden, hidden,
                    n_q, d_head, true, is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_moe_gate_up_swiglu_active_rows_into(
                    d,
                    &g_gath,
                    &g_eidx,
                    &g_egq,
                    &g_egsb,
                    &g_euq,
                    &g_eusb,
                    &g_ac,
                    &g_moe_mid,
                    max_rows,
                    num_experts,
                    top_k,
                    inter,
                    hidden,
                    is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_moe_down_reduce_active_rows_into(
                    d,
                    &g_moe_mid,
                    &g_eidx,
                    &g_ewt,
                    &g_edq,
                    &g_edsb,
                    &g_ac,
                    &g_moe_out,
                    max_rows,
                    num_experts,
                    top_k,
                    hidden,
                    inter,
                    false,
                    is_q8,
                )?;
                WgpuRowIndexedDecodeOps.flash_decode_row_indexed_into(
                    d, &g_q, &g_k, &g_v, &g_hw, &g_ids, &g_ac, &g_fd_out, max_rows, hm_cfg, true,
                )?;
                WgpuSparseDepthLoopOps.scatter_add_weighted_rows_into(
                    d, &g_out_mm, &g_ids, &g_rw, &g_ac, &g_dst, max_rows, hidden,
                )
            })
            .unwrap();

            // Active slices match Host; inactive rows remain untouched at sentinel (-9.0)!
            let tag = if is_q8 { "q8" } else { "q4" };
            let got_gath = dl(&gpu, &g_gath);
            let got_mm = dl(&gpu, &g_out_mm);
            let got_sw = dl(&gpu, &g_out_sw);
            let got_hm = dl(&gpu, &g_out_hm);
            let got_moe = dl(&gpu, &g_moe_out);
            let got_fd = dl(&gpu, &g_fd_out);
            let got_dst = dl(&gpu, &g_dst);

            assert_close(
                &got_gath[..n_act * hidden],
                &dl(&host, &h_gath)[..n_act * hidden],
                1e-5,
                &format!("gather_{tag}_n{n_act}"),
            );
            assert_close(
                &got_mm[..n_act * hidden],
                &dl(&host, &h_out_mm)[..n_act * hidden],
                1e-3,
                &format!("mm_{tag}_n{n_act}"),
            );
            assert_close(
                &got_sw[..n_act * inter],
                &dl(&host, &h_out_sw)[..n_act * inter],
                1e-3,
                &format!("sw_{tag}_n{n_act}"),
            );
            assert_close(
                &got_hm[..n_act * hidden],
                &dl(&host, &h_out_hm)[..n_act * hidden],
                1e-3,
                &format!("hm_{tag}_n{n_act}"),
            );
            assert_close(
                &got_moe[..n_act * hidden],
                &dl(&host, &h_moe_out)[..n_act * hidden],
                2e-3,
                &format!("moe_{tag}_n{n_act}"),
            );
            assert_close(
                &got_fd[..n_act * n_q * d_head],
                &dl(&host, &h_fd_out)[..n_act * n_q * d_head],
                1e-4,
                &format!("fd_{tag}_n{n_act}"),
            );
            assert_close(
                &got_dst,
                &dl(&host, &h_dst),
                1e-3,
                &format!("scatter_{tag}_n{n_act}"),
            );
            // Inactive rows must NOT have been overwritten!
            if n_act < max_rows {
                assert_close(
                    &got_mm[n_act * hidden..],
                    &sentinel[n_act * hidden..],
                    0.0,
                    &format!("mm_sentinel_{tag}_n{n_act}"),
                );
            }
        }
    }
}

#[test]
fn indirect_clamping_zero_active_tail_f16_and_validation_guards() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let max_rows = 4usize;
    let hidden = 64usize;
    let n_q = 4usize;
    let n_kv = 2usize;
    let d_head = 16usize;
    let kv_stride = 8usize;
    let kv_len = 6usize;

    let src = det_vec(max_rows * hidden, 3.1, 0.5);
    let w_proj = det_vec(hidden * hidden, 4.2, 0.3);
    let (wq, wsb) = quant_pair(&w_proj, hidden, hidden, false);
    let k_cache = det_vec(max_rows * n_kv * kv_stride * d_head, 5.1, 0.3);
    let v_cache = det_vec(max_rows * n_kv * kv_stride * d_head, 6.1, 0.3);
    let q_all = det_vec(max_rows * n_q * d_head, 7.1, 0.4);
    let hw_all = vec![1.0_f32; max_rows * n_q];
    let row_ids = vec![3_u32, 1, 0, 2];
    let row_w = vec![0.5_f32; max_rows];
    // Intentionally > max_rows and with trailing zeros `[n, 0, 0, 0]`:
    let active_clamped = [99_u32, 0, 0, 0];

    let hm_cfg = HeadMaskedFlashDecodeConfig {
        base: FlashDecodeConfig {
            batch: max_rows,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: None,
            num_sink_tokens: 0,
        },
        num_shared_kv_heads: n_kv,
        routed_window_size: None,
        routed_sink_tokens: 0,
    };

    // Host reference (clamps 99 -> 4)
    let h_src = host.upload(&src).unwrap();
    let h_ids = host.upload(&row_ids).unwrap();
    let h_rw = host.upload(&row_w).unwrap();
    let h_ac = host.upload(&active_clamped).unwrap();
    let h_gath = host.alloc_zeroed::<f32>(max_rows * hidden).unwrap();
    let h_dst = host.alloc_zeroed::<f32>(max_rows * hidden).unwrap();
    let h_wq = host.upload(&wq).unwrap();
    let h_wsb = host.upload(&wsb).unwrap();
    let h_mm = host.alloc_zeroed::<f32>(max_rows * hidden).unwrap();
    let h_q = host.upload(&q_all).unwrap();
    let h_k = host.upload(&k_cache).unwrap();
    let h_v = host.upload(&v_cache).unwrap();
    let h_hw = host.upload(&hw_all).unwrap();
    let h_fd = host.alloc_zeroed::<f32>(max_rows * n_q * d_head).unwrap();

    HostSparseDepthLoopOps
        .gather_rows_into(&host, &h_src, &h_ids, &h_ac, &h_gath, max_rows, hidden)
        .unwrap();
    HostRowIndexedDecodeOps
        .quant_matmul_active_rows_into(
            &host, &h_gath, &h_wq, &h_wsb, &h_ac, &h_mm, max_rows, hidden, hidden, false,
        )
        .unwrap();
    HostRowIndexedDecodeOps
        .flash_decode_row_indexed_into(
            &host, &h_q, &h_k, &h_v, &h_hw, &h_ids, &h_ac, &h_fd, max_rows, hm_cfg, false,
        )
        .unwrap();
    HostSparseDepthLoopOps
        .scatter_add_weighted_rows_into(
            &host, &h_mm, &h_ids, &h_rw, &h_ac, &h_dst, max_rows, hidden,
        )
        .unwrap();

    // GPU F16 path with clamped [99, 0, 0, 0]
    if gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        let g_src = gpu.upload(&f16_vec(&src)).unwrap();
        let g_ids = gpu.upload(&row_ids).unwrap();
        let g_rw = gpu.upload(&row_w).unwrap();
        let g_ac = gpu.upload(&active_clamped).unwrap();
        let g_gath = gpu.alloc_zeroed::<F16>(max_rows * hidden).unwrap();
        let g_dst = gpu.alloc_zeroed::<F16>(max_rows * hidden).unwrap();
        let g_wq = gpu.upload(&wq).unwrap();
        let g_wsb = gpu.upload(&wsb).unwrap();
        let g_mm = gpu.alloc_zeroed::<F16>(max_rows * hidden).unwrap();
        let g_q = gpu.upload(&f16_vec(&q_all)).unwrap();
        let g_k = gpu.upload(&f16_vec(&k_cache)).unwrap();
        let g_v = gpu.upload(&f16_vec(&v_cache)).unwrap();
        let g_hw = gpu.upload(&f16_vec(&hw_all)).unwrap();
        let g_fd = gpu.alloc_zeroed::<F16>(max_rows * n_q * d_head).unwrap();

        gpu.with_batch(|d| {
            WgpuSparseDepthLoopOps
                .gather_rows_into(d, &g_src, &g_ids, &g_ac, &g_gath, max_rows, hidden)?;
            WgpuRowIndexedDecodeOps.quant_matmul_active_rows_into(
                d, &g_gath, &g_wq, &g_wsb, &g_ac, &g_mm, max_rows, hidden, hidden, false,
            )?;
            WgpuRowIndexedDecodeOps.flash_decode_row_indexed_into(
                d, &g_q, &g_k, &g_v, &g_hw, &g_ids, &g_ac, &g_fd, max_rows, hm_cfg, false,
            )?;
            WgpuSparseDepthLoopOps.scatter_add_weighted_rows_into(
                d, &g_mm, &g_ids, &g_rw, &g_ac, &g_dst, max_rows, hidden,
            )
        })
        .unwrap();

        assert_close(
            &f32_from_f16(&dl(&gpu, &g_mm)),
            &dl(&host, &h_mm),
            2e-2,
            "clamped_f16_mm",
        );
        assert_close(
            &f32_from_f16(&dl(&gpu, &g_fd)),
            &dl(&host, &h_fd),
            1e-2,
            "clamped_f16_fd",
        );
        assert_close(
            &f32_from_f16(&dl(&gpu, &g_dst)),
            &dl(&host, &h_dst),
            2e-2,
            "clamped_f16_scatter",
        );

        // Aliasing must return Err on gather_rows_into
        assert!(
            WgpuSparseDepthLoopOps
                .gather_rows_into(&gpu, &g_src, &g_ids, &g_ac, &g_src, max_rows, hidden)
                .is_err(),
            "gather_rows aliasing must be rejected"
        );
    }

    // Zero-row early-return writes [0, 1, 1, 0] cleanly even with dummy 1-element buffers.
    let dummy_f = gpu.alloc_zeroed::<f32>(1).unwrap();
    let dummy_u = gpu.alloc_zeroed::<u32>(1).unwrap();
    let ac_out = gpu.upload(&[7_u32, 7, 7, 7]).unwrap();
    WgpuSparseDepthLoopOps
        .mol_halt_step_into(
            &gpu,
            &dummy_f,
            &dummy_f,
            &dummy_f,
            0.0,
            &dummy_f,
            &dummy_f,
            &dummy_u,
            &dummy_f,
            &dummy_u,
            &ac_out,
            MolHaltStepConfig {
                rows: 0,
                hidden,
                is_last_loop: false,
                hard_exit: true,
                allow_exit: true,
                is_first_accum: true,
                exit_threshold: 0.5,
                norm_eps: 1e-5,
                has_pre_norm: false,
                norm_feature_weight: 0.1,
            },
        )
        .unwrap();
    assert_eq!(dl(&gpu, &ac_out), [0, 1, 1, 0]);

    // norm_eps == 0.0 with norm_feature_weight != 0.0 must be rejected.
    assert!(
        WgpuSparseDepthLoopOps
            .mol_halt_step_into(
                &gpu,
                &dummy_f,
                &dummy_f,
                &dummy_f,
                0.0,
                &dummy_f,
                &dummy_f,
                &dummy_u,
                &dummy_f,
                &dummy_u,
                &ac_out,
                MolHaltStepConfig {
                    rows: 0,
                    hidden,
                    is_last_loop: false,
                    hard_exit: true,
                    allow_exit: true,
                    is_first_accum: true,
                    exit_threshold: 0.5,
                    norm_eps: 0.0,
                    has_pre_norm: false,
                    norm_feature_weight: 0.1,
                },
            )
            .is_err(),
        "norm_eps == 0.0 with norm_feature_weight != 0.0 must fail"
    );
}

#[test]
fn flash_decode_row_indexed_non_unit_hw_and_d_head_edges() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let max_rows = 4usize;
    let n_q = 8usize;
    let n_kv = 4usize;
    let kv_stride = 32usize;
    let kv_len = 24usize;
    let row_ids = vec![3_u32, 1, 0, 2];
    let hw_pattern = [0.0_f32, 0.25, 0.75, 1.5, 2.0];
    let hw_masked: Vec<f32> = (0..max_rows * n_q)
        .map(|i| hw_pattern[i % hw_pattern.len()])
        .collect();
    let hw_dummy_one = vec![99.0_f32; 1];
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    for d_head in [128usize, 64, 37, 256] {
        let q_all = det_vec(max_rows * n_q * d_head, 1.7 + d_head as f32, 0.4);
        let k_cache = det_vec(max_rows * n_kv * kv_stride * d_head, 2.3, 0.3);
        let v_cache = det_vec(max_rows * n_kv * kv_stride * d_head, 3.7, 0.5);
        let hm_cfg = HeadMaskedFlashDecodeConfig {
            base: FlashDecodeConfig {
                batch: max_rows,
                n_q,
                n_kv,
                d_head,
                kv_stride,
                kv_len,
                scale: 1.0 / (d_head as f32).sqrt(),
                window_size: Some(8),
                num_sink_tokens: 2,
            },
            num_shared_kv_heads: 2,
            routed_window_size: Some(6),
            routed_sink_tokens: 1,
        };
        let hm_cfg_empty = HeadMaskedFlashDecodeConfig {
            base: FlashDecodeConfig {
                kv_len: 0,
                ..hm_cfg.base
            },
            ..hm_cfg
        };

        for (head_masked, hw_data, active_count, cfg_use, label) in [
            (
                true,
                &hw_masked,
                [3_u32, 1, 1, 0],
                hm_cfg,
                "masked_non_unit",
            ),
            (
                false,
                &hw_dummy_one,
                [4_u32, 1, 1, 0],
                hm_cfg,
                "unmasked_dummy_hw1",
            ),
            (
                true,
                &hw_masked,
                [0_u32, 1, 1, 0],
                hm_cfg,
                "zero_active_sentinel",
            ),
            (
                true,
                &hw_masked,
                [2_u32, 1, 1, 0],
                hm_cfg_empty,
                "empty_kv_len0",
            ),
        ] {
            let sentinel = vec![-9.0_f32; max_rows * n_q * d_head];
            let h_q = host.upload(&q_all).unwrap();
            let h_k = host.upload(&k_cache).unwrap();
            let h_v = host.upload(&v_cache).unwrap();
            let h_hw = host.upload(hw_data).unwrap();
            let h_ids = host.upload(&row_ids).unwrap();
            let h_ac = host.upload(&active_count).unwrap();
            let h_out = host.upload(&sentinel).unwrap();
            HostRowIndexedDecodeOps
                .flash_decode_row_indexed_into(
                    &host,
                    &h_q,
                    &h_k,
                    &h_v,
                    &h_hw,
                    &h_ids,
                    &h_ac,
                    &h_out,
                    max_rows,
                    cfg_use,
                    head_masked,
                )
                .unwrap();
            let exp = dl(&host, &h_out);

            let g_q = gpu.upload(&q_all).unwrap();
            let g_k = gpu.upload(&k_cache).unwrap();
            let g_v = gpu.upload(&v_cache).unwrap();
            let g_hw = gpu.upload(hw_data).unwrap();
            let g_ids = gpu.upload(&row_ids).unwrap();
            let g_ac = gpu.upload(&active_count).unwrap();
            let g_out = gpu.upload(&sentinel).unwrap();
            WgpuRowIndexedDecodeOps
                .flash_decode_row_indexed_into(
                    &gpu,
                    &g_q,
                    &g_k,
                    &g_v,
                    &g_hw,
                    &g_ids,
                    &g_ac,
                    &g_out,
                    max_rows,
                    cfg_use,
                    head_masked,
                )
                .unwrap();
            let got = dl(&gpu, &g_out);
            let n_act = active_count[0] as usize;
            let active_elems = n_act * n_q * d_head;
            assert_close(
                &got[..active_elems],
                &exp[..active_elems],
                1e-4,
                &format!("fd_f32_d{d_head}_{label}"),
            );
            assert!(
                got[active_elems..].iter().all(|&v| v == -9.0),
                "fd_f32_d{d_head}_{label}: inactive rows overwritten"
            );

            if has_f16 {
                let s16 = f16_vec(&sentinel);
                let g_q16 = gpu.upload(&f16_vec(&q_all)).unwrap();
                let g_k16 = gpu.upload(&f16_vec(&k_cache)).unwrap();
                let g_v16 = gpu.upload(&f16_vec(&v_cache)).unwrap();
                let g_hw16 = gpu.upload(&f16_vec(hw_data)).unwrap();
                let g_out16 = gpu.upload(&s16).unwrap();
                WgpuRowIndexedDecodeOps
                    .flash_decode_row_indexed_into(
                        &gpu,
                        &g_q16,
                        &g_k16,
                        &g_v16,
                        &g_hw16,
                        &g_ids,
                        &g_ac,
                        &g_out16,
                        max_rows,
                        cfg_use,
                        head_masked,
                    )
                    .unwrap();
                let got16 = f32_from_f16(&dl(&gpu, &g_out16));
                assert_close(
                    &got16[..active_elems],
                    &exp[..active_elems],
                    1e-2,
                    &format!("fd_f16_d{d_head}_{label}"),
                );
                assert!(
                    got16[active_elems..].iter().all(|&v| v == -9.0),
                    "fd_f16_d{d_head}_{label}: inactive rows overwritten"
                );
            }
        }
    }

    // Reject d_head > 256 cleanly.
    let d_bad = 260usize;
    let bad_cfg = HeadMaskedFlashDecodeConfig {
        base: FlashDecodeConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: d_bad,
            kv_stride: 1,
            kv_len: 1,
            scale: 1.0,
            window_size: None,
            num_sink_tokens: 0,
        },
        num_shared_kv_heads: 1,
        routed_window_size: None,
        routed_sink_tokens: 0,
    };
    let zq = gpu.alloc_zeroed::<f32>(d_bad).unwrap();
    let zi = gpu.upload(&[0_u32]).unwrap();
    let zac = gpu.upload(&[1_u32, 1, 1, 0]).unwrap();
    assert!(
        WgpuRowIndexedDecodeOps
            .flash_decode_row_indexed_into(
                &gpu, &zq, &zq, &zq, &zq, &zi, &zac, &zq, 1, bad_cfg, false
            )
            .is_err(),
        "d_head=260 must return Err"
    );
}

#[test]
fn sparse_router_mlp_1024x64_and_streaming_parity() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    let cases: &[(usize, usize, usize, usize, usize, bool, &str)] = &[
        (8, 1024, 64, 8, 2, true, "cached_1024x64_grouped"),
        (3, 1025, 12, 13, 3, false, "stream_1025x12_s13_perhead"),
    ];
    let combos: &[(SparseRouterScoreKind, bool, bool, Option<f32>, f32)] = &[
        (SparseRouterScoreKind::Softmax, true, true, Some(4.0), 0.25),
        (SparseRouterScoreKind::Sigmoid, false, false, None, 0.0),
        (SparseRouterScoreKind::Softmax, true, false, None, 0.0),
        (SparseRouterScoreKind::Sigmoid, false, true, Some(3.0), 0.15),
    ];

    for &(rows, hidden, mlp_hidden, num_slots, top_k, route_by_kv_group, case_name) in cases {
        let x = det_vec(rows * hidden, 1.3, 0.6);
        let norm = (0..hidden)
            .map(|i| 0.75 + 0.35 * (i as f32 * 0.19).cos())
            .collect::<Vec<_>>();
        let w1 = det_vec(mlp_hidden * hidden, 2.7, 0.08);
        let b1 = det_vec(mlp_hidden, 3.1, 0.2);
        let w2 = det_vec(num_slots * mlp_hidden, 4.3, 0.2);
        let b2 = det_vec(num_slots, 5.1, 0.15);
        let lb = det_vec(num_slots, 6.7, 0.05);

        let hx = host.upload(&x).unwrap();
        let hn = host.upload(&norm).unwrap();
        let hw1 = host.upload(&w1).unwrap();
        let hb1 = host.upload(&b1).unwrap();
        let hw2 = host.upload(&w2).unwrap();
        let hb2 = host.upload(&b2).unwrap();
        let hlb = host.upload(&lb).unwrap();

        let gx = gpu.upload(&x).unwrap();
        let gn = gpu.upload(&norm).unwrap();
        let gw1 = gpu.upload(&w1).unwrap();
        let gb1 = gpu.upload(&b1).unwrap();
        let gw2 = gpu.upload(&w2).unwrap();
        let gb2 = gpu.upload(&b2).unwrap();
        let glb = gpu.upload(&lb).unwrap();

        for (ci, &(score_kind, has_pre_norm, has_bias, logit_softcap, norm_feature_weight)) in
            combos.iter().enumerate()
        {
            let cfg = SparseRouterMlpConfig {
                base: SparseRouterConfig {
                    rows,
                    hidden,
                    num_slots,
                    top_k,
                    score_kind,
                    norm_eps: 1e-5,
                    logit_softcap,
                    norm_topk_prob: ci % 2 == 0,
                    routed_scale: if ci % 2 == 0 { 1.25 } else { 0.75 },
                    has_pre_norm,
                },
                mlp_hidden,
                has_bias,
                norm_feature_weight,
            };
            let hi = host.alloc_zeroed::<u32>(rows * top_k).unwrap();
            let hw = host.alloc_zeroed::<f32>(rows * top_k).unwrap();
            HostSparseRouterMlpOps
                .sparse_router_mlp_topk_into(
                    &host, &hx, &hn, &hw1, &hb1, &hw2, &hb2, &hlb, &hi, &hw, cfg,
                )
                .unwrap();
            let exp_idx = dl(&host, &hi);
            let exp_w = dl(&host, &hw);

            let gi = gpu.alloc_zeroed::<u32>(rows * top_k).unwrap();
            let gw = gpu.alloc_zeroed::<f32>(rows * top_k).unwrap();
            WgpuSparseRouterMlpOps
                .sparse_router_mlp_topk_into(
                    &gpu, &gx, &gn, &gw1, &gb1, &gw2, &gb2, &glb, &gi, &gw, cfg,
                )
                .unwrap();
            let lbl = format!("{case_name}_c{ci}");
            assert_eq!(dl(&gpu, &gi), exp_idx, "{lbl} idx");
            assert_close(&dl(&gpu, &gw), &exp_w, 1e-4, &format!("{lbl} weights"));

            let moh_cfg = MohHeadExpandConfig {
                n_heads: if route_by_kv_group {
                    (2 + num_slots) * 2
                } else {
                    2 + num_slots
                },
                n_kv_heads: 2 + num_slots,
                num_shared_heads: 2,
                shared_weight_scale: 1.25,
                route_by_kv_group,
            };
            let h_hw = host.alloc_zeroed::<f32>(rows * moh_cfg.n_heads).unwrap();
            HostSparseRouterMlpOps
                .moh_router_mlp_weights_into(
                    &host, &hx, &hn, &hw1, &hb1, &hw2, &hb2, &hlb, &h_hw, cfg, moh_cfg,
                )
                .unwrap();
            let exp_hw = dl(&host, &h_hw);

            let g_hw = gpu.alloc_zeroed::<f32>(rows * moh_cfg.n_heads).unwrap();
            WgpuSparseRouterMlpOps
                .moh_router_mlp_weights_into(
                    &gpu, &gx, &gn, &gw1, &gb1, &gw2, &gb2, &glb, &g_hw, cfg, moh_cfg,
                )
                .unwrap();
            assert_close(&dl(&gpu, &g_hw), &exp_hw, 1e-4, &format!("{lbl} moh_f32"));

            if has_f16 {
                let x16 = f16_vec(&x);
                let norm16 = f16_vec(&norm);
                let hx16 = host.upload(&x16).unwrap();
                let hn16 = host.upload(&norm16).unwrap();
                let hi16_ref = host.alloc_zeroed::<u32>(rows * top_k).unwrap();
                let hw16_ref = host.alloc_zeroed::<f32>(rows * top_k).unwrap();
                HostSparseRouterMlpOps
                    .sparse_router_mlp_topk_into(
                        &host, &hx16, &hn16, &hw1, &hb1, &hw2, &hb2, &hlb, &hi16_ref, &hw16_ref,
                        cfg,
                    )
                    .unwrap();
                let exp_idx16 = dl(&host, &hi16_ref);
                let exp_w16 = dl(&host, &hw16_ref);

                let h_hw16_ref = host.alloc_zeroed::<F16>(rows * moh_cfg.n_heads).unwrap();
                HostSparseRouterMlpOps
                    .moh_router_mlp_weights_into(
                        &host,
                        &hx16,
                        &hn16,
                        &hw1,
                        &hb1,
                        &hw2,
                        &hb2,
                        &hlb,
                        &h_hw16_ref,
                        cfg,
                        moh_cfg,
                    )
                    .unwrap();
                let exp_hw16 = f32_from_f16(&dl(&host, &h_hw16_ref));

                let gx16 = gpu.upload(&x16).unwrap();
                let gn16 = gpu.upload(&norm16).unwrap();
                let gi16 = gpu.alloc_zeroed::<u32>(rows * top_k).unwrap();
                let gw16 = gpu.alloc_zeroed::<f32>(rows * top_k).unwrap();
                WgpuSparseRouterMlpOps
                    .sparse_router_mlp_topk_into(
                        &gpu, &gx16, &gn16, &gw1, &gb1, &gw2, &gb2, &glb, &gi16, &gw16, cfg,
                    )
                    .unwrap();
                assert_eq!(dl(&gpu, &gi16), exp_idx16, "{lbl} f16_topk_idx");
                assert_close(
                    &dl(&gpu, &gw16),
                    &exp_w16,
                    1e-3,
                    &format!("{lbl} f16_topk_w"),
                );

                let g_hw16 = gpu.alloc_zeroed::<F16>(rows * moh_cfg.n_heads).unwrap();
                WgpuSparseRouterMlpOps
                    .moh_router_mlp_weights_into(
                        &gpu, &gx16, &gn16, &gw1, &gb1, &gw2, &gb2, &glb, &g_hw16, cfg, moh_cfg,
                    )
                    .unwrap();
                assert_close(
                    &f32_from_f16(&dl(&gpu, &g_hw16)),
                    &exp_hw16,
                    5e-3,
                    &format!("{lbl} f16_moh_w"),
                );
            }
        }
    }
}

#[test]
#[ignore = "Apple M4 Max hardware microbenchmark for Cycle 18 4D shader fixes"]
fn bench_mlp_router_and_row_indexed_fd_m4_max() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let iters = 100usize;
    let warmup = 10usize;

    // 1. MLP Router (rows=8, hidden=1024, mlp_hidden=64, num_slots=8, top_k=2)
    let rows = 8usize;
    let hidden = 1024usize;
    let mlp_hidden = 64usize;
    let num_slots = 8usize;
    let top_k = 2usize;
    let x = det_vec(rows * hidden, 1.3, 0.5);
    let norm = vec![1.0_f32; hidden];
    let w1 = det_vec(mlp_hidden * hidden, 2.1, 0.05);
    let b1 = vec![0.0_f32; mlp_hidden];
    let w2 = det_vec(num_slots * mlp_hidden, 3.3, 0.1);
    let b2 = vec![0.0_f32; num_slots];
    let lb = vec![0.0_f32; num_slots];
    let gw1 = gpu.upload(&w1).unwrap();
    let gb1 = gpu.upload(&b1).unwrap();
    let gw2 = gpu.upload(&w2).unwrap();
    let gb2 = gpu.upload(&b2).unwrap();
    let glb = gpu.upload(&lb).unwrap();
    let gi = gpu.alloc_zeroed::<u32>(rows * top_k).unwrap();
    let gw = gpu.alloc_zeroed::<f32>(rows * top_k).unwrap();
    let cfg = SparseRouterMlpConfig {
        base: SparseRouterConfig {
            rows,
            hidden,
            num_slots,
            top_k,
            score_kind: SparseRouterScoreKind::Softmax,
            norm_eps: 1e-5,
            logit_softcap: None,
            norm_topk_prob: true,
            routed_scale: 1.0,
            has_pre_norm: true,
        },
        mlp_hidden,
        has_bias: true,
        norm_feature_weight: 0.0,
    };
    if gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        let gx16 = gpu.upload(&f16_vec(&x)).unwrap();
        let gn16 = gpu.upload(&f16_vec(&norm)).unwrap();
        for _ in 0..warmup {
            WgpuSparseRouterMlpOps
                .sparse_router_mlp_topk_into(
                    &gpu, &gx16, &gn16, &gw1, &gb1, &gw2, &gb2, &glb, &gi, &gw, cfg,
                )
                .unwrap();
        }
        gpu.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        gpu.with_batch(|d| {
            for _ in 0..iters {
                WgpuSparseRouterMlpOps.sparse_router_mlp_topk_into(
                    d, &gx16, &gn16, &gw1, &gb1, &gw2, &gb2, &glb, &gi, &gw, cfg,
                )?;
            }
            Ok(())
        })
        .unwrap();
        gpu.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("MLP_ROUTER_F16 (B=8, 1024->64->8): {us:.2} us/dispatch");
    }

    // 2. flash_decode_row_indexed (B=8, n_q=16, n_kv=8, d_head=128, kv_len=256)
    let n_q = 16usize;
    let n_kv = 8usize;
    let d_head = 128usize;
    let kv_stride = 256usize;
    let kv_len = 256usize;
    let q_all = det_vec(rows * n_q * d_head, 1.1, 0.3);
    let k_cache = det_vec(rows * n_kv * kv_stride * d_head, 2.2, 0.3);
    let v_cache = det_vec(rows * n_kv * kv_stride * d_head, 3.3, 0.3);
    let hw_all = (0..rows * n_q)
        .map(|i| if i % 4 == 0 { 0.0 } else { 0.5 })
        .collect::<Vec<_>>();
    let ids: Vec<u32> = (0..rows as u32).collect();
    let ac = [rows as u32, 1, 1, 0];
    let hm_cfg = HeadMaskedFlashDecodeConfig {
        base: FlashDecodeConfig {
            batch: rows,
            n_q,
            n_kv,
            d_head,
            kv_stride,
            kv_len,
            scale: 1.0 / (d_head as f32).sqrt(),
            window_size: None,
            num_sink_tokens: 0,
        },
        num_shared_kv_heads: 2,
        routed_window_size: Some(128),
        routed_sink_tokens: 4,
    };
    if gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        let gq16 = gpu.upload(&f16_vec(&q_all)).unwrap();
        let gk16 = gpu.upload(&f16_vec(&k_cache)).unwrap();
        let gv16 = gpu.upload(&f16_vec(&v_cache)).unwrap();
        let ghw16 = gpu.upload(&f16_vec(&hw_all)).unwrap();
        let gids = gpu.upload(&ids).unwrap();
        let gac = gpu.upload(&ac).unwrap();
        let gout16 = gpu.alloc_zeroed::<F16>(rows * n_q * d_head).unwrap();
        for _ in 0..warmup {
            WgpuRowIndexedDecodeOps
                .flash_decode_row_indexed_into(
                    &gpu, &gq16, &gk16, &gv16, &ghw16, &gids, &gac, &gout16, rows, hm_cfg, true,
                )
                .unwrap();
        }
        gpu.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        gpu.with_batch(|d| {
            for _ in 0..iters {
                WgpuRowIndexedDecodeOps.flash_decode_row_indexed_into(
                    d, &gq16, &gk16, &gv16, &ghw16, &gids, &gac, &gout16, rows, hm_cfg, true,
                )?;
            }
            Ok(())
        })
        .unwrap();
        gpu.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "FLASH_DECODE_ROW_INDEXED_F16 (B=8, n_q=16, n_kv=8, d=128, kv=256): {us:.2} us/dispatch"
        );
    }
}

#[test]
fn init_mol_state_scatter_scaled_and_q_norm_rope_parity() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);

    // 1. init_mol_state_into across batch sizes (including > workgroup size 64).
    for batch in [1usize, 8, 70] {
        let g_rem = gpu.upload(&vec![-1.0_f32; batch]).unwrap();
        let g_cum = gpu.upload(&vec![9.0_f32; batch]).unwrap();
        let g_mask = gpu.upload(&vec![0_u32; batch]).unwrap();
        let g_rows = gpu.upload(&vec![99_u32; batch]).unwrap();
        let g_cnt = gpu.upload(&[0_u32, 9, 9, 9]).unwrap();
        <WgpuSparseDepthLoopOps as SparseDepthLoopOps<WgpuDevice, f32>>::init_mol_state_into(
            &WgpuSparseDepthLoopOps,
            &gpu,
            &g_rem,
            &g_cum,
            &g_mask,
            &g_rows,
            &g_cnt,
            batch,
        )
        .unwrap();
        assert_eq!(dl(&gpu, &g_rem), vec![1.0_f32; batch]);
        assert_eq!(dl(&gpu, &g_cum), vec![0.0_f32; batch]);
        assert_eq!(dl(&gpu, &g_mask), vec![1_u32; batch]);
        assert_eq!(dl(&gpu, &g_rows), (0..batch as u32).collect::<Vec<_>>());
        assert_eq!(dl(&gpu, &g_cnt), vec![batch as u32, 1, 1, 0]);
    }

    // 2. scatter_add_weighted_scaled_rows_into with non-unit scale and n_act in {0, 3, 8}.
    let max_rows = 8usize;
    let hidden = 64usize;
    let src = det_vec(max_rows * hidden, 2.3, 0.7);
    let dst_init = det_vec(max_rows * hidden, 4.1, 0.5);
    let row_ids = vec![7_u32, 2, 5, 0, 4, 1, 6, 3];
    let row_w = vec![0.9_f32, 0.4, 0.7, 0.2, 0.5, 0.8, 0.3, 0.6];
    let scale = 0.25_f32;
    for n_act in [0usize, 3, 8] {
        let ac = [n_act as u32, 1, 1, 0];
        let h_src = host.upload(&src).unwrap();
        let h_dst = host.upload(&dst_init).unwrap();
        let h_ids = host.upload(&row_ids).unwrap();
        let h_w = host.upload(&row_w).unwrap();
        let h_ac = host.upload(&ac).unwrap();
        HostSparseDepthLoopOps
            .scatter_add_weighted_scaled_rows_into(
                &host, &h_src, &h_ids, &h_w, &h_ac, &h_dst, max_rows, hidden, scale,
            )
            .unwrap();
        let exp = dl(&host, &h_dst);

        let g_src = gpu.upload(&src).unwrap();
        let g_dst = gpu.upload(&dst_init).unwrap();
        let g_ids = gpu.upload(&row_ids).unwrap();
        let g_w = gpu.upload(&row_w).unwrap();
        let g_ac = gpu.upload(&ac).unwrap();
        WgpuSparseDepthLoopOps
            .scatter_add_weighted_scaled_rows_into(
                &gpu, &g_src, &g_ids, &g_w, &g_ac, &g_dst, max_rows, hidden, scale,
            )
            .unwrap();
        assert_close(
            &dl(&gpu, &g_dst),
            &exp,
            1e-5,
            &format!("scatter_scaled_f32_n{n_act}"),
        );

        if has_f16 {
            let g_src16 = gpu.upload(&f16_vec(&src)).unwrap();
            let g_dst16 = gpu.upload(&f16_vec(&dst_init)).unwrap();
            WgpuSparseDepthLoopOps
                .scatter_add_weighted_scaled_rows_into(
                    &gpu, &g_src16, &g_ids, &g_w, &g_ac, &g_dst16, max_rows, hidden, scale,
                )
                .unwrap();
            assert_close(
                &f32_from_f16(&dl(&gpu, &g_dst16)),
                &exp,
                5e-3,
                &format!("scatter_scaled_f16_n{n_act}"),
            );
        }
    }

    // 3. q_norm_rope_into (in-place and out-of-place, apply_q_norm true/false, d_head 64/128).
    for d_head in [64usize, 128] {
        let batch = 3usize;
        let n_q = 4usize;
        let seq_len = 2usize;
        let pos_offset = 5usize;
        let q = det_vec(batch * n_q * seq_len * d_head, 1.7, 0.6);
        let nw: Vec<f32> = (0..d_head)
            .map(|i| 0.7 + 0.5 * (i as f32 * 0.23).sin())
            .collect();
        let cos = det_vec((pos_offset + seq_len) * (d_head / 2), 3.1, 0.9);
        let sin = det_vec((pos_offset + seq_len) * (d_head / 2), 5.3, 0.9);
        for apply_norm in [false, true] {
            for in_place in [false, true] {
                let h_q = host.upload(&q).unwrap();
                let h_nw = host.upload(&nw).unwrap();
                let h_c = host.upload(&cos).unwrap();
                let h_s = host.upload(&sin).unwrap();
                let h_out = if in_place {
                    h_q.clone()
                } else {
                    host.alloc_zeroed::<f32>(q.len()).unwrap()
                };
                HostRotaryEmbeddingOps
                    .q_norm_rope_into(
                        &host, &h_q, &h_nw, &h_c, &h_s, &h_out, batch, n_q, seq_len, d_head,
                        pos_offset, 1e-5, apply_norm,
                    )
                    .unwrap();
                let exp = dl(&host, &h_out);

                let g_q = gpu.upload(&q).unwrap();
                let g_nw = gpu.upload(&nw).unwrap();
                let g_c = gpu.upload(&cos).unwrap();
                let g_s = gpu.upload(&sin).unwrap();
                let g_out = if in_place {
                    g_q.clone()
                } else {
                    gpu.alloc_zeroed::<f32>(q.len()).unwrap()
                };
                WgpuRotaryEmbeddingOps
                    .q_norm_rope_into(
                        &gpu, &g_q, &g_nw, &g_c, &g_s, &g_out, batch, n_q, seq_len, d_head,
                        pos_offset, 1e-5, apply_norm,
                    )
                    .unwrap();
                assert_close(
                    &dl(&gpu, &g_out),
                    &exp,
                    1e-4,
                    &format!("qnr_f32_d{d_head}_n{apply_norm}_ip{in_place}"),
                );

                if has_f16 {
                    let g_q16 = gpu.upload(&f16_vec(&q)).unwrap();
                    let g_nw16 = gpu.upload(&f16_vec(&nw)).unwrap();
                    let g_c16 = gpu.upload(&f16_vec(&cos)).unwrap();
                    let g_s16 = gpu.upload(&f16_vec(&sin)).unwrap();
                    let g_out16 = if in_place {
                        g_q16.clone()
                    } else {
                        gpu.alloc_zeroed::<F16>(q.len()).unwrap()
                    };
                    WgpuRotaryEmbeddingOps
                        .q_norm_rope_into(
                            &gpu, &g_q16, &g_nw16, &g_c16, &g_s16, &g_out16, batch, n_q, seq_len,
                            d_head, pos_offset, 1e-5, apply_norm,
                        )
                        .unwrap();
                    assert_close(
                        &f32_from_f16(&dl(&gpu, &g_out16)),
                        &exp,
                        5e-3,
                        &format!("qnr_f16_d{d_head}_n{apply_norm}_ip{in_place}"),
                    );
                }
            }
        }
    }
}

#[test]
fn direct_active_row_q4_q8_moh_tile_and_sentinel_parity() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let n = 128usize;
    let k = 128usize;
    let n_heads = 2usize;
    let d_head = 64usize;
    let w = det_vec(n * k, 1.1, 0.2);
    let wg = det_vec(n * k, 2.2, 0.2);
    let wu = det_vec(n * k, 3.3, 0.2);

    for is_q8 in [false, true] {
        let (q, sb) = quant_pair(&w, n, k, is_q8);
        let (gq_w, gsb_w) = quant_pair(&wg, n, k, is_q8);
        let (uq_w, usb_w) = quant_pair(&wu, n, k, is_q8);
        let h_q = host.upload(&q).unwrap();
        let h_sb = host.upload(&sb).unwrap();
        let h_gqw = host.upload(&gq_w).unwrap();
        let h_gsbw = host.upload(&gsb_w).unwrap();
        let h_uqw = host.upload(&uq_w).unwrap();
        let h_usbw = host.upload(&usb_w).unwrap();
        let g_q = gpu.upload(&q).unwrap();
        let g_sb = gpu.upload(&sb).unwrap();
        let g_gqw = gpu.upload(&gq_w).unwrap();
        let g_gsbw = gpu.upload(&gsb_w).unwrap();
        let g_uqw = gpu.upload(&uq_w).unwrap();
        let g_usbw = gpu.upload(&usb_w).unwrap();

        for m in [1usize, 2, 3, 4, 5, 7, 8] {
            let a = det_vec(m * k, 4.4, 0.5);
            let hw: Vec<f32> = (0..m * n_heads)
                .map(|i| if i % 3 == 0 { 0.0 } else { 0.75 })
                .collect();
            let h_a = host.upload(&a).unwrap();
            let h_hw = host.upload(&hw).unwrap();
            let g_a = gpu.upload(&a).unwrap();
            let g_hw = gpu.upload(&hw).unwrap();

            for n_act in [0usize, 1, 2, 3, 4, 5, 8] {
                if n_act > m {
                    continue;
                }
                let sentinel = vec![-9.0_f32; m * n];
                let ac = [n_act as u32, 1, 1, 0];
                let h_ac = host.upload(&ac).unwrap();
                let g_ac = gpu.upload(&ac).unwrap();

                // Matmul
                let h_out = host.upload(&sentinel).unwrap();
                let g_out = gpu.upload(&sentinel).unwrap();
                HostRowIndexedDecodeOps
                    .quant_matmul_active_rows_into(
                        &host, &h_a, &h_q, &h_sb, &h_ac, &h_out, m, n, k, is_q8,
                    )
                    .unwrap();
                WgpuRowIndexedDecodeOps
                    .quant_matmul_active_rows_into(
                        &gpu, &g_a, &g_q, &g_sb, &g_ac, &g_out, m, n, k, is_q8,
                    )
                    .unwrap();
                let exp = dl(&host, &h_out);
                let got = dl(&gpu, &g_out);
                assert_close(&got, &exp, 1e-3, &format!("mm_q8{is_q8}_m{m}_n{n_act}"));
                assert!(got[n_act * n..].iter().all(|&v| v == -9.0));

                // Gate+Up+SwiGLU
                let h_sg = host.upload(&sentinel).unwrap();
                let g_sg = gpu.upload(&sentinel).unwrap();
                HostRowIndexedDecodeOps
                    .quant_gate_up_swiglu_active_rows_into(
                        &host, &h_a, &h_gqw, &h_gsbw, &h_uqw, &h_usbw, &h_ac, &h_sg, m, n, k, is_q8,
                    )
                    .unwrap();
                WgpuRowIndexedDecodeOps
                    .quant_gate_up_swiglu_active_rows_into(
                        &gpu, &g_a, &g_gqw, &g_gsbw, &g_uqw, &g_usbw, &g_ac, &g_sg, m, n, k, is_q8,
                    )
                    .unwrap();
                let exp_sg = dl(&host, &h_sg);
                let got_sg = dl(&gpu, &g_sg);
                assert_close(
                    &got_sg,
                    &exp_sg,
                    1e-3,
                    &format!("sg_q8{is_q8}_m{m}_n{n_act}"),
                );
                assert!(got_sg[n_act * n..].iter().all(|&v| v == -9.0));

                // Head-masked MoH (both mask_output_heads = false and true)
                for mask_out in [false, true] {
                    let h_hm = host.upload(&sentinel).unwrap();
                    let g_hm = gpu.upload(&sentinel).unwrap();
                    HostRowIndexedDecodeOps
                        .quant_matmul_head_masked_active_rows_into(
                            &host, &h_a, &h_q, &h_sb, &h_hw, &h_ac, &h_hm, m, n, k, n_heads,
                            d_head, mask_out, is_q8,
                        )
                        .unwrap();
                    WgpuRowIndexedDecodeOps
                        .quant_matmul_head_masked_active_rows_into(
                            &gpu, &g_a, &g_q, &g_sb, &g_hw, &g_ac, &g_hm, m, n, k, n_heads, d_head,
                            mask_out, is_q8,
                        )
                        .unwrap();
                    let exp_hm = dl(&host, &h_hm);
                    let got_hm = dl(&gpu, &g_hm);
                    assert_close(
                        &got_hm,
                        &exp_hm,
                        1e-3,
                        &format!("hm_q8{is_q8}_m{m}_n{n_act}_out{mask_out}"),
                    );
                    assert!(got_hm[n_act * n..].iter().all(|&v| v == -9.0));
                }
            }
        }
    }
}

#[test]
fn grouped_moe_unused_experts_accumulate_and_fallback_parity() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let has_f16 = gpu.supports_device_feature(DeviceFeature::ShaderF16);
    let n = 64usize;
    let k = 64usize;

    for &(m, num_experts, top_k) in &[
        (1usize, 4usize, 2usize), // general fallback (m == 1)
        (4, 8, 1),                // grouped, many unused experts, top_k == 1
        (8, 4, 2),                // grouped, full batch, top_k == 2
        (9, 4, 2),                // general fallback (m > 8)
    ] {
        for is_q8 in [false, true] {
            let mut gq_parts = Vec::new();
            let mut gsb_parts = Vec::new();
            let mut uq_parts = Vec::new();
            let mut usb_parts = Vec::new();
            let mut dq_parts = Vec::new();
            let mut dsb_parts = Vec::new();
            for e in 0..num_experts {
                let (gq, gsb) = quant_pair(&det_vec(n * k, 1.0 + e as f32, 0.15), n, k, is_q8);
                let (uq, usb) = quant_pair(&det_vec(n * k, 5.0 + e as f32, 0.15), n, k, is_q8);
                let (dq, dsb) = quant_pair(&det_vec(n * k, 9.0 + e as f32, 0.15), n, k, is_q8);
                gq_parts.push(gq);
                gsb_parts.push(gsb);
                uq_parts.push(uq);
                usb_parts.push(usb);
                dq_parts.push(dq);
                dsb_parts.push(dsb);
            }
            let a = det_vec(m * k, 3.7, 0.5);
            // Force experts 2.. to be unused in some cases and zero some weights.
            let eidx: Vec<u32> = (0..m * top_k)
                .map(|i| ((i * 2) % (num_experts.min(3))) as u32)
                .collect();
            let ewts: Vec<f32> = (0..m * top_k)
                .map(|i| {
                    if i % 5 == 0 {
                        0.0
                    } else {
                        0.35 + 0.1 * (i % 4) as f32
                    }
                })
                .collect();
            let out_init = det_vec(m * n, 7.1, 0.4);

            let h_gq = host.upload(&pack_slab(&gq_parts)).unwrap();
            let h_gsb = host.upload(&pack_slab(&gsb_parts)).unwrap();
            let h_uq = host.upload(&pack_slab(&uq_parts)).unwrap();
            let h_usb = host.upload(&pack_slab(&usb_parts)).unwrap();
            let h_dq = host.upload(&pack_slab(&dq_parts)).unwrap();
            let h_dsb = host.upload(&pack_slab(&dsb_parts)).unwrap();
            let h_a = host.upload(&a).unwrap();
            let h_eidx = host.upload(&eidx).unwrap();
            let h_ewts = host.upload(&ewts).unwrap();

            let g_gq = gpu.upload(&pack_slab(&gq_parts)).unwrap();
            let g_gsb = gpu.upload(&pack_slab(&gsb_parts)).unwrap();
            let g_uq = gpu.upload(&pack_slab(&uq_parts)).unwrap();
            let g_usb = gpu.upload(&pack_slab(&usb_parts)).unwrap();
            let g_dq = gpu.upload(&pack_slab(&dq_parts)).unwrap();
            let g_dsb = gpu.upload(&pack_slab(&dsb_parts)).unwrap();
            let g_a = gpu.upload(&a).unwrap();
            let g_eidx = gpu.upload(&eidx).unwrap();
            let g_ewts = gpu.upload(&ewts).unwrap();

            let n_acts: &[usize] = if m == 8 { &[0, 3, 8] } else { &[m] };
            for &n_act in n_acts {
                let ac = [n_act as u32, 1, 1, 0];
                let h_ac = host.upload(&ac).unwrap();
                let g_ac = gpu.upload(&ac).unwrap();
                let sentinel_mid = vec![-9.0_f32; m * top_k * n];
                let h_mid = host.upload(&sentinel_mid).unwrap();
                let g_mid = gpu.upload(&sentinel_mid).unwrap();
                HostRowIndexedDecodeOps
                    .quant_moe_gate_up_swiglu_active_rows_into(
                        &host,
                        &h_a,
                        &h_eidx,
                        &h_gq,
                        &h_gsb,
                        &h_uq,
                        &h_usb,
                        &h_ac,
                        &h_mid,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                        is_q8,
                    )
                    .unwrap();
                WgpuRowIndexedDecodeOps
                    .quant_moe_gate_up_swiglu_active_rows_into(
                        &gpu,
                        &g_a,
                        &g_eidx,
                        &g_gq,
                        &g_gsb,
                        &g_uq,
                        &g_usb,
                        &g_ac,
                        &g_mid,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                        is_q8,
                    )
                    .unwrap();
                let exp_mid = dl(&host, &h_mid);
                let got_mid = dl(&gpu, &g_mid);
                assert_close(
                    &got_mid,
                    &exp_mid,
                    1e-3,
                    &format!("moe_gu_m{m}_e{num_experts}_k{top_k}_q8{is_q8}_n{n_act}"),
                );
                assert!(got_mid[n_act * top_k * n..].iter().all(|&v| v == -9.0));

                for accumulate in [false, true] {
                    let h_out = host.upload(&out_init).unwrap();
                    let g_out = gpu.upload(&out_init).unwrap();
                    HostRowIndexedDecodeOps
                        .quant_moe_down_reduce_active_rows_into(
                            &host,
                            &h_mid,
                            &h_eidx,
                            &h_ewts,
                            &h_dq,
                            &h_dsb,
                            &h_ac,
                            &h_out,
                            m,
                            num_experts,
                            top_k,
                            n,
                            k,
                            accumulate,
                            is_q8,
                        )
                        .unwrap();
                    WgpuRowIndexedDecodeOps
                        .quant_moe_down_reduce_active_rows_into(
                            &gpu,
                            &g_mid,
                            &g_eidx,
                            &g_ewts,
                            &g_dq,
                            &g_dsb,
                            &g_ac,
                            &g_out,
                            m,
                            num_experts,
                            top_k,
                            n,
                            k,
                            accumulate,
                            is_q8,
                        )
                        .unwrap();
                    let exp_out = dl(&host, &h_out);
                    let got_out = dl(&gpu, &g_out);
                    assert_close(
                        &got_out,
                        &exp_out,
                        1e-3,
                        &format!(
                            "moe_dn_m{m}_e{num_experts}_k{top_k}_q8{is_q8}_n{n_act}_acc{accumulate}"
                        ),
                    );
                    assert_close(
                        &got_out[n_act * n..],
                        &out_init[n_act * n..],
                        0.0,
                        "moe_dn_sentinel",
                    );

                    if has_f16 && m == 8 && n_act == 3 && !is_q8 {
                        let g_a16 = gpu.upload(&f16_vec(&a)).unwrap();
                        let g_mid16 = gpu.upload(&f16_vec(&sentinel_mid)).unwrap();
                        let g_out16 = gpu.upload(&f16_vec(&out_init)).unwrap();
                        WgpuRowIndexedDecodeOps
                            .quant_moe_gate_up_swiglu_active_rows_into(
                                &gpu,
                                &g_a16,
                                &g_eidx,
                                &g_gq,
                                &g_gsb,
                                &g_uq,
                                &g_usb,
                                &g_ac,
                                &g_mid16,
                                m,
                                num_experts,
                                top_k,
                                n,
                                k,
                                false,
                            )
                            .unwrap();
                        WgpuRowIndexedDecodeOps
                            .quant_moe_down_reduce_active_rows_into(
                                &gpu,
                                &g_mid16,
                                &g_eidx,
                                &g_ewts,
                                &g_dq,
                                &g_dsb,
                                &g_ac,
                                &g_out16,
                                m,
                                num_experts,
                                top_k,
                                n,
                                k,
                                accumulate,
                                false,
                            )
                            .unwrap();
                        assert_close(
                            &f32_from_f16(&dl(&gpu, &g_out16))[..n_act * n],
                            &exp_out[..n_act * n],
                            2e-2,
                            "moe_grouped_f16_active",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn topk_zero_active_rows_preserves_sentinel_and_guards_aliasing() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    let host = HostDevice::new();
    let max_rows = 4usize;
    let n = 64usize;
    let k = 64usize;
    let (dq, dsb) = quant_pair(&det_vec(2 * n * k, 1.0, 0.1), 2 * n, k, false);
    let g_dq = gpu.upload(&dq).unwrap();
    let g_dsb = gpu.upload(&dsb).unwrap();
    let g_mid = gpu.alloc_zeroed::<f32>(1).unwrap();
    let g_eidx = gpu.alloc_zeroed::<u32>(1).unwrap();
    let g_ewts = gpu.alloc_zeroed::<f32>(1).unwrap();
    let g_ac = gpu.upload(&[2_u32, 1, 1, 0]).unwrap();
    let g_out = gpu.upload(&vec![-9.0_f32; max_rows * n]).unwrap();
    WgpuRowIndexedDecodeOps
        .quant_moe_down_reduce_active_rows_into(
            &gpu, &g_mid, &g_eidx, &g_ewts, &g_dq, &g_dsb, &g_ac, &g_out, max_rows, 2, 0, n, k,
            false, false,
        )
        .unwrap();
    let got = dl(&gpu, &g_out);
    assert!(got[..2 * n].iter().all(|&v| v == 0.0));
    assert!(got[2 * n..].iter().all(|&v| v == -9.0));

    // Host init_mol_state aliasing guard.
    let h_a = host.upload(&[1.0_f32; 4]).unwrap();
    let h_m = host.upload(&[1_u32; 4]).unwrap();
    let h_r = host.upload(&[0_u32; 4]).unwrap();
    let h_ac = host.upload(&[0_u32; 4]).unwrap();
    assert!(
        <HostSparseDepthLoopOps as SparseDepthLoopOps<HostDevice, f32>>::init_mol_state_into(
            &HostSparseDepthLoopOps,
            &host,
            &h_a,
            &h_a,
            &h_m,
            &h_r,
            &h_ac,
            4,
        )
        .is_err()
    );
    // Distinct empty buffers with batch == 0 must NOT trigger false-positive aliasing.
    let h_e0 = host.alloc_zeroed::<f32>(0).unwrap();
    let h_e1 = host.alloc_zeroed::<f32>(0).unwrap();
    let h_u0 = host.alloc_zeroed::<u32>(0).unwrap();
    let h_u1 = host.alloc_zeroed::<u32>(0).unwrap();
    assert!(
        <HostSparseDepthLoopOps as SparseDepthLoopOps<HostDevice, f32>>::init_mol_state_into(
            &HostSparseDepthLoopOps,
            &host,
            &h_e0,
            &h_e1,
            &h_u0,
            &h_u1,
            &h_ac,
            0,
        )
        .is_ok()
    );
    // GPU active_count len < 4 rejected.
    let g_ac_short = gpu.upload(&[1_u32]).unwrap();
    assert!(
        WgpuRowIndexedDecodeOps
            .quant_matmul_active_rows_into(
                &gpu,
                &g_out,
                &g_dq,
                &g_dsb,
                &g_ac_short,
                &g_mid,
                1,
                n,
                k,
                false,
            )
            .is_err()
    );
    // GPU q_norm_rope rejects empty q_norm_weight even when apply_q_norm == false.
    let g_empty = gpu.alloc_zeroed::<f32>(0).unwrap();
    let g_q = gpu.alloc_zeroed::<f32>(64).unwrap();
    let g_c = gpu.alloc_zeroed::<f32>(32).unwrap();
    let g_s = gpu.alloc_zeroed::<f32>(32).unwrap();
    assert!(
        WgpuRotaryEmbeddingOps
            .q_norm_rope_into(
                &gpu, &g_q, &g_empty, &g_c, &g_s, &g_q, 1, 1, 1, 64, 0, 1e-5, false,
            )
            .is_err()
    );
}

#[test]
#[ignore = "Apple M4 Max hardware microbenchmark for Cycle 20 zero-pass-split 4D sparse active-row kernels"]
fn bench_4d_sparse_active_rows_m4_max() {
    let Some(gpu) = gpu_device() else {
        return;
    };
    if !gpu.supports_device_feature(DeviceFeature::ShaderF16) {
        return;
    }
    let hidden = 1024usize;
    let q_n = 2048usize;
    let inter = 512usize;
    let num_experts = 4usize;
    let top_k = 2usize;
    let n_heads = 16usize;
    let d_head = 128usize;
    let iters = 50usize;
    let warmup = 8usize;

    for is_q8 in [false, true] {
        let (wq, wsb) = quant_pair(&det_vec(q_n * hidden, 1.1, 0.05), q_n, hidden, is_q8);
        let (dq, dsb) = quant_pair(&det_vec(hidden * q_n, 1.3, 0.05), hidden, q_n, is_q8);
        let mut gq_p = Vec::new();
        let mut gsb_p = Vec::new();
        let mut uq_p = Vec::new();
        let mut usb_p = Vec::new();
        let mut mdq_p = Vec::new();
        let mut mdsb_p = Vec::new();
        for e in 0..num_experts {
            let (gq, gsb) = quant_pair(
                &det_vec(inter * hidden, 2.0 + e as f32, 0.05),
                inter,
                hidden,
                is_q8,
            );
            let (uq, usb) = quant_pair(
                &det_vec(inter * hidden, 6.0 + e as f32, 0.05),
                inter,
                hidden,
                is_q8,
            );
            let (mdq, mdsb) = quant_pair(
                &det_vec(hidden * inter, 10.0 + e as f32, 0.05),
                hidden,
                inter,
                is_q8,
            );
            gq_p.push(gq);
            gsb_p.push(gsb);
            uq_p.push(uq);
            usb_p.push(usb);
            mdq_p.push(mdq);
            mdsb_p.push(mdsb);
        }
        let g_wq = gpu.upload(&wq).unwrap();
        let g_wsb = gpu.upload(&wsb).unwrap();
        let g_dq = gpu.upload(&dq).unwrap();
        let g_dsb = gpu.upload(&dsb).unwrap();
        let g_gq = gpu.upload(&pack_slab(&gq_p)).unwrap();
        let g_gsb = gpu.upload(&pack_slab(&gsb_p)).unwrap();
        let g_uq = gpu.upload(&pack_slab(&uq_p)).unwrap();
        let g_usb = gpu.upload(&pack_slab(&usb_p)).unwrap();
        let g_mdq = gpu.upload(&pack_slab(&mdq_p)).unwrap();
        let g_mdsb = gpu.upload(&pack_slab(&mdsb_p)).unwrap();

        for b in [1usize, 4, 8] {
            let g_x = gpu
                .upload(&f16_vec(&det_vec(b * hidden, 2.1, 0.4)))
                .unwrap();
            let g_qout = gpu.alloc_zeroed::<F16>(b * q_n).unwrap();
            let g_oout = gpu.alloc_zeroed::<F16>(b * hidden).unwrap();
            let g_hw = gpu
                .upload(&f16_vec(
                    &(0..b * n_heads)
                        .map(|i| if i % 4 == 0 { 0.0 } else { 0.5 })
                        .collect::<Vec<_>>(),
                ))
                .unwrap();
            let g_eidx = gpu
                .upload(
                    &(0..b * top_k)
                        .map(|i| (i % num_experts) as u32)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let g_ewts = gpu.upload(&vec![0.5_f32; b * top_k]).unwrap();
            let g_mid = gpu.alloc_zeroed::<F16>(b * top_k * inter).unwrap();
            let g_ac = gpu.upload(&[b as u32, 1, 1, 0]).unwrap();

            let run_one = |d: &WgpuDevice| -> hephaestus_core::Result<()> {
                WgpuRowIndexedDecodeOps.quant_matmul_head_masked_active_rows_into(
                    d, &g_x, &g_wq, &g_wsb, &g_hw, &g_ac, &g_qout, b, q_n, hidden, n_heads, d_head,
                    true, is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_matmul_head_masked_active_rows_into(
                    d, &g_qout, &g_dq, &g_dsb, &g_hw, &g_ac, &g_oout, b, hidden, q_n, n_heads,
                    d_head, false, is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_moe_gate_up_swiglu_active_rows_into(
                    d,
                    &g_x,
                    &g_eidx,
                    &g_gq,
                    &g_gsb,
                    &g_uq,
                    &g_usb,
                    &g_ac,
                    &g_mid,
                    b,
                    num_experts,
                    top_k,
                    inter,
                    hidden,
                    is_q8,
                )?;
                WgpuRowIndexedDecodeOps.quant_moe_down_reduce_active_rows_into(
                    d,
                    &g_mid,
                    &g_eidx,
                    &g_ewts,
                    &g_mdq,
                    &g_mdsb,
                    &g_ac,
                    &g_oout,
                    b,
                    num_experts,
                    top_k,
                    hidden,
                    inter,
                    false,
                    is_q8,
                )
            };
            for _ in 0..warmup {
                gpu.with_batch(run_one).unwrap();
            }
            gpu.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            gpu.with_batch(|d| {
                for _ in 0..iters {
                    run_one(d)?;
                }
                Ok(())
            })
            .unwrap();
            gpu.synchronize().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!(
                "4D_SPARSE_ACTIVE_{} B={b}: {us:.2} us/layer ({:.2} us/tok-layer)",
                if is_q8 { "Q8" } else { "Q4" },
                us / b as f64
            );
        }
    }
}
