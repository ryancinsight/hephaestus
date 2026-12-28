//! Host reference implementations for [`hephaestus_core::SparseRouterOps`], head-masked SparseMoH
//! Flash-Decoding, indexed Q4/Q8 MoE kernels, and head-masked Q4/Q8 matmul.

use hephaestus_core::{
    HeadMaskedFlashDecodeConfig, HephaestusError, MohHeadExpandConfig, Q4_GROUP_SIZE,
    Q4_WEIGHTS_PER_U32, Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, Result, SparseRouterConfig,
    SparseRouterOps, SparseRouterScoreKind, validate_head_masked_flash_decode_config,
    validate_head_masked_flash_decode_multi_query_config, validate_head_masked_quant_matmul_shapes,
    validate_moe_down_reduce_indexed_shapes, validate_moe_gate_up_swiglu_indexed_shapes,
    validate_moh_router_config, validate_sparse_router_config,
};

use crate::llm_ops::{HostLlmFloat, q4_dot_row, q8_dot_row};
use crate::{HostBuffer, HostDevice};

/// Host reference implementation of [`SparseRouterOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostSparseRouterOps;

fn eval_router_host_f64<T: HostLlmFloat>(
    x: &[T],
    pre_norm: &[T],
    gate_w: &[f32],
    lb_bias: &[f32],
    cfg: SparseRouterConfig,
) -> (Vec<u32>, Vec<f64>) {
    let mut out_idx = vec![0_u32; cfg.rows * cfg.top_k];
    let mut out_w = vec![0.0_f64; cfg.rows * cfg.top_k];
    let mut normed = vec![0.0_f64; cfg.hidden];
    let mut logits = vec![0.0_f64; cfg.num_slots];
    let mut probs = vec![0.0_f64; cfg.num_slots];
    let mut picked = vec![false; cfg.num_slots];
    let r_scale = f64::from(cfg.routed_scale);

    for row in 0..cfg.rows {
        let xr = &x[row * cfg.hidden..(row + 1) * cfg.hidden];
        if cfg.has_pre_norm {
            let mut sum_sq = 0.0_f64;
            for &v in xr {
                let vf = f64::from(v.to_f32_val());
                sum_sq += vf * vf;
            }
            let inv_rms = 1.0 / (sum_sq / (cfg.hidden as f64) + f64::from(cfg.norm_eps)).sqrt();
            for c in 0..cfg.hidden {
                normed[c] =
                    f64::from(xr[c].to_f32_val()) * inv_rms * f64::from(pre_norm[c].to_f32_val());
            }
        } else {
            for c in 0..cfg.hidden {
                normed[c] = f64::from(xr[c].to_f32_val());
            }
        }

        let mut max_l = f64::NEG_INFINITY;
        for s in 0..cfg.num_slots {
            let wr = &gate_w[s * cfg.hidden..(s + 1) * cfg.hidden];
            let mut acc = 0.0_f64;
            for c in 0..cfg.hidden {
                acc += normed[c] * f64::from(wr[c]);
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

        match cfg.score_kind {
            SparseRouterScoreKind::Softmax => {
                let mut sum_e = 0.0_f64;
                for s in 0..cfg.num_slots {
                    let e = (logits[s] - max_l).exp();
                    probs[s] = e;
                    sum_e += e;
                }
                let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                for p in &mut probs {
                    *p *= inv;
                }
            }
            SparseRouterScoreKind::Sigmoid => {
                for s in 0..cfg.num_slots {
                    probs[s] = 1.0 / (1.0 + (-logits[s]).exp());
                }
            }
        }

        picked.fill(false);
        let mut sum_sel = 0.0_f64;
        let base = row * cfg.top_k;
        for k_i in 0..cfg.top_k {
            let mut best_s = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            let mut found = false;
            for s in 0..cfg.num_slots {
                if picked[s] {
                    continue;
                }
                let sc = probs[s] + f64::from(lb_bias[s]);
                if !found || sc > best_score {
                    best_score = sc;
                    best_s = s;
                    found = true;
                }
            }
            picked[best_s] = true;
            #[allow(clippy::cast_possible_truncation)]
            {
                out_idx[base + k_i] = best_s as u32;
            }
            out_w[base + k_i] = probs[best_s];
            sum_sel += probs[best_s];
        }
        let inv_sel = if cfg.norm_topk_prob {
            if sum_sel > 0.0 { 1.0 / sum_sel } else { 0.0 }
        } else {
            1.0
        };
        for k_i in 0..cfg.top_k {
            out_w[base + k_i] *= inv_sel * r_scale;
        }
    }
    (out_idx, out_w)
}

fn check_alias(cond: bool, msg: &str) -> Result<()> {
    if cond {
        Err(HephaestusError::InvalidConfiguration {
            message: msg.to_owned(),
        })
    } else {
        Ok(())
    }
}

macro_rules! impl_host_sparse_router {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SparseRouterOps<HostDevice, $ty> for HostSparseRouterOps {
                fn sparse_router_topk_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    pre_norm_weight: &HostBuffer<$ty>,
                    gate_w: &HostBuffer<f32>,
                    load_balance_bias: &HostBuffer<f32>,
                    out_indices: &HostBuffer<u32>,
                    out_weights: &HostBuffer<f32>,
                    cfg: SparseRouterConfig,
                ) -> Result<()> {
                    check_alias(
                        out_weights.aliases(gate_w) || out_weights.aliases(load_balance_bias),
                        "sparse_router_topk out_weights must not alias gate_w or load_balance_bias",
                    )?;
                    let xv = x.read().to_vec();
                    let nv = pre_norm_weight.read().to_vec();
                    let gv = gate_w.read().to_vec();
                    let bv = load_balance_bias.read().to_vec();
                    validate_sparse_router_config(
                        xv.len(),
                        nv.len(),
                        gv.len(),
                        bv.len(),
                        out_indices.read().len(),
                        out_weights.read().len(),
                        cfg,
                    )?;
                    if cfg.rows == 0 || cfg.top_k == 0 {
                        return Ok(());
                    }
                    let (idx, wt) = eval_router_host_f64(&xv, &nv, &gv, &bv, cfg);
                    out_indices.write().copy_from_slice(&idx);
                    let mut wf = out_weights.write();
                    for (dst, &w) in wf.iter_mut().zip(wt.iter()) {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *dst = w as f32;
                        }
                    }
                    Ok(())
                }

                fn moh_router_weights_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    pre_norm_weight: &HostBuffer<$ty>,
                    gate_w: &HostBuffer<f32>,
                    load_balance_bias: &HostBuffer<f32>,
                    out_head_weights: &HostBuffer<$ty>,
                    router_cfg: SparseRouterConfig,
                    moh_cfg: MohHeadExpandConfig,
                ) -> Result<()> {
                    check_alias(
                        out_head_weights.aliases(x) || out_head_weights.aliases(pre_norm_weight),
                        "moh_router_weights output must not alias x or pre_norm_weight",
                    )?;
                    let xv = x.read().to_vec();
                    let nv = pre_norm_weight.read().to_vec();
                    let gv = gate_w.read().to_vec();
                    let bv = load_balance_bias.read().to_vec();
                    validate_moh_router_config(
                        xv.len(),
                        nv.len(),
                        gv.len(),
                        bv.len(),
                        out_head_weights.read().len(),
                        router_cfg,
                        moh_cfg,
                    )?;
                    if router_cfg.rows == 0 {
                        return Ok(());
                    }
                    let (idx, wt) = eval_router_host_f64(&xv, &nv, &gv, &bv, router_cfg);
                    let mut out = vec![<$ty as HostLlmFloat>::from_f32_val(0.0); router_cfg.rows * moh_cfg.n_heads];
                    let s_val = <$ty as HostLlmFloat>::from_f32_val(moh_cfg.shared_weight_scale);
                    let n_rep = moh_cfg.n_heads / moh_cfg.n_kv_heads;
                    for row in 0..router_cfg.rows {
                        let hw_base = row * moh_cfg.n_heads;
                        let r_base = row * router_cfg.top_k;
                        if moh_cfg.route_by_kv_group {
                            for g in 0..moh_cfg.num_shared_heads {
                                for r in 0..n_rep {
                                    out[hw_base + g * n_rep + r] = s_val;
                                }
                            }
                            for k_i in 0..router_cfg.top_k {
                                let g = moh_cfg.num_shared_heads + idx[r_base + k_i] as usize;
                                #[allow(clippy::cast_possible_truncation)]
                                let w = <$ty as HostLlmFloat>::from_f32_val(wt[r_base + k_i] as f32);
                                for r in 0..n_rep {
                                    out[hw_base + g * n_rep + r] = w;
                                }
                            }
                        } else {
                            for h in 0..moh_cfg.num_shared_heads {
                                out[hw_base + h] = s_val;
                            }
                            for k_i in 0..router_cfg.top_k {
                                let h = moh_cfg.num_shared_heads + idx[r_base + k_i] as usize;
                                #[allow(clippy::cast_possible_truncation)]
                                {
                                    out[hw_base + h] = <$ty as HostLlmFloat>::from_f32_val(wt[r_base + k_i] as f32);
                                }
                            }
                        }
                    }
                    out_head_weights.write().copy_from_slice(&out);
                    Ok(())
                }
            }
        )+
    };
}

impl_host_sparse_router!(f32, eunomia::F16);

fn head_window_bounds(
    cfg: HeadMaskedFlashDecodeConfig,
    kv_head: usize,
    end_pos: usize,
) -> (usize, usize, usize) {
    let is_shared = kv_head < cfg.num_shared_kv_heads;
    let (win, sink) = if is_shared {
        (cfg.base.window_size, cfg.base.num_sink_tokens)
    } else if cfg.routed_window_size.is_some() {
        (cfg.routed_window_size, cfg.routed_sink_tokens)
    } else {
        (cfg.base.window_size, cfg.base.num_sink_tokens)
    };
    let sink_end = sink.min(end_pos);
    let win_start = match win {
        Some(w) => end_pos.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + end_pos.saturating_sub(win_start);
    (sink_end, win_start, total_visible)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_decode_head_masked_host<T: HostLlmFloat>(
    q: &HostBuffer<T>,
    k: &HostBuffer<T>,
    v: &HostBuffer<T>,
    head_weights: &HostBuffer<T>,
    out: &HostBuffer<T>,
    cfg: HeadMaskedFlashDecodeConfig,
    seq_q: usize,
    is_mq: bool,
    bidirectional_block: bool,
) -> Result<()> {
    if is_mq {
        validate_head_masked_flash_decode_multi_query_config(
            q.read().len(),
            k.read().len(),
            v.read().len(),
            head_weights.read().len(),
            out.read().len(),
            cfg,
            seq_q,
        )?;
    } else {
        validate_head_masked_flash_decode_config(
            q.read().len(),
            k.read().len(),
            v.read().len(),
            head_weights.read().len(),
            out.read().len(),
            cfg,
        )?;
    }
    check_alias(
        out.aliases(q) || out.aliases(k) || out.aliases(v) || out.aliases(head_weights),
        "flash_decode_head_masked output must not alias inputs",
    )?;
    if cfg.base.batch == 0
        || cfg.base.n_q == 0
        || cfg.base.n_kv == 0
        || cfg.base.d_head == 0
        || seq_q == 0
    {
        return Ok(());
    }
    let q_v: Vec<f64> = q
        .read()
        .iter()
        .map(|&x| f64::from(x.to_f32_val()))
        .collect();
    let k_v: Vec<f64> = k
        .read()
        .iter()
        .map(|&x| f64::from(x.to_f32_val()))
        .collect();
    let v_v: Vec<f64> = v
        .read()
        .iter()
        .map(|&x| f64::from(x.to_f32_val()))
        .collect();
    let hw_v: Vec<f64> = head_weights
        .read()
        .iter()
        .map(|&x| f64::from(x.to_f32_val()))
        .collect();
    let mut res = vec![T::from_f32_val(0.0); out.read().len()];
    let n_rep = cfg.base.n_q / cfg.base.n_kv;
    let d_h = cfg.base.d_head;
    let scale = f64::from(cfg.base.scale);
    let mut scores = Vec::new();
    let mut acc = vec![0.0_f64; d_h];

    for b in 0..cfg.base.batch {
        for q_head in 0..cfg.base.n_q {
            let kv_head = q_head / n_rep;
            let kv_base = (b * cfg.base.n_kv + kv_head) * cfg.base.kv_stride * d_h;
            for qi in 0..seq_q {
                let hw_idx = if is_mq {
                    (b * seq_q + qi) * cfg.base.n_q + q_head
                } else {
                    b * cfg.base.n_q + q_head
                };
                let hw = hw_v[hw_idx];
                if hw == 0.0 {
                    continue;
                }
                let end_pos = if is_mq && !bidirectional_block {
                    cfg.base.kv_len - seq_q + 1 + qi
                } else {
                    cfg.base.kv_len
                };
                let (sink_end, win_start, total_visible) =
                    head_window_bounds(cfg, kv_head, end_pos);
                if total_visible == 0 {
                    continue;
                }
                let qo_base = ((b * cfg.base.n_q + q_head) * seq_q + qi) * d_h;
                scores.clear();
                let mut max_s = f64::NEG_INFINITY;
                for vi in 0..total_visible {
                    let pos = if vi < sink_end {
                        vi
                    } else {
                        win_start + (vi - sink_end)
                    };
                    let kr = kv_base + pos * d_h;
                    let mut dot = 0.0_f64;
                    for d in 0..d_h {
                        dot += q_v[qo_base + d] * k_v[kr + d];
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((kr, s));
                }
                acc.fill(0.0);
                let mut sum_w = 0.0_f64;
                for &(kr, s) in &scores {
                    let w = (s - max_s).exp();
                    sum_w += w;
                    for d in 0..d_h {
                        acc[d] += w * v_v[kr + d];
                    }
                }
                let mul = if sum_w > 0.0 { hw / sum_w } else { 0.0 };
                for d in 0..d_h {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        res[qo_base + d] = T::from_f32_val((acc[d] * mul) as f32);
                    }
                }
            }
        }
    }
    out.write().copy_from_slice(&res);
    Ok(())
}

fn dot_row_q(is_q8: bool, a_row: &[f32], q_row: &[u32], sb_row: &[u32], k: usize) -> f64 {
    if is_q8 {
        q8_dot_row(a_row, q_row, sb_row, k)
    } else {
        q4_dot_row(a_row, q_row, sb_row, k)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gate_up_swiglu_indexed_host<T: HostLlmFloat>(
    is_q8: bool,
    a: &HostBuffer<T>,
    expert_indices: &HostBuffer<u32>,
    gate_q: &HostBuffer<u32>,
    gate_sb: &HostBuffer<u32>,
    up_q: &HostBuffer<u32>,
    up_sb: &HostBuffer<u32>,
    out: &HostBuffer<T>,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    check_alias(
        out.aliases(a),
        "moe_gate_up_swiglu output must not alias activation input",
    )?;
    let a_v: Vec<f32> = a.read().iter().map(|&v| v.to_f32_val()).collect();
    let idx_v = expert_indices.read().to_vec();
    let gq = gate_q.read().to_vec();
    let gsb = gate_sb.read().to_vec();
    let uq = up_q.read().to_vec();
    let usb = up_sb.read().to_vec();
    validate_moe_gate_up_swiglu_indexed_shapes(
        is_q8,
        a_v.len(),
        idx_v.len(),
        gq.len(),
        gsb.len(),
        uq.len(),
        usb.len(),
        out.read().len(),
        m,
        num_experts,
        top_k,
        n,
        k,
    )?;
    if m == 0 || top_k == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (gs, wpu) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32)
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32)
    };
    let wpr = k / wpu;
    let gpr = k / gs;
    let mut res = vec![T::from_f32_val(0.0); m * top_k * n];
    for row in 0..m {
        let ar = &a_v[row * k..(row + 1) * k];
        for ks in 0..top_k {
            let e = (idx_v[row * top_k + ks] as usize).min(num_experts - 1);
            for col in 0..n {
                let qr = (e * n + col) * wpr;
                let sr = (e * n + col) * gpr;
                let g = dot_row_q(is_q8, ar, &gq[qr..qr + wpr], &gsb[sr..sr + gpr], k);
                let u = dot_row_q(is_q8, ar, &uq[qr..qr + wpr], &usb[sr..sr + gpr], k);
                let silu = if g < -80.0 {
                    0.0
                } else {
                    g / (1.0 + (-g).exp())
                };
                #[allow(clippy::cast_possible_truncation)]
                {
                    res[(row * top_k + ks) * n + col] = T::from_f32_val((silu * u) as f32);
                }
            }
        }
    }
    out.write().copy_from_slice(&res);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_down_reduce_indexed_host<T: HostLlmFloat>(
    is_q8: bool,
    mlp_in: &HostBuffer<T>,
    expert_indices: &HostBuffer<u32>,
    expert_weights: &HostBuffer<f32>,
    down_q: &HostBuffer<u32>,
    down_sb: &HostBuffer<u32>,
    out: &HostBuffer<T>,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
    accumulate: bool,
) -> Result<()> {
    check_alias(
        out.aliases(mlp_in),
        "moe_down_reduce output must not alias mlp_in",
    )?;
    let mlp_v: Vec<f32> = mlp_in.read().iter().map(|&v| v.to_f32_val()).collect();
    let idx_v = expert_indices.read().to_vec();
    let w_v = expert_weights.read().to_vec();
    let dq = down_q.read().to_vec();
    let dsb = down_sb.read().to_vec();
    let prev: Vec<f32> = if accumulate {
        out.read().iter().map(|&v| v.to_f32_val()).collect()
    } else {
        vec![0.0; out.read().len()]
    };
    validate_moe_down_reduce_indexed_shapes(
        is_q8,
        mlp_v.len(),
        idx_v.len(),
        w_v.len(),
        dq.len(),
        dsb.len(),
        prev.len(),
        m,
        num_experts,
        top_k,
        n,
        k,
    )?;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if top_k == 0 {
        if !accumulate {
            out.write().fill(T::from_f32_val(0.0));
        }
        return Ok(());
    }
    let (gs, wpu) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32)
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32)
    };
    let wpr = k / wpu;
    let gpr = k / gs;
    let mut res = vec![T::from_f32_val(0.0); m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = f64::from(prev[row * n + col]);
            for ks in 0..top_k {
                let pos = row * top_k + ks;
                let w = f64::from(w_v[pos]);
                if w == 0.0 {
                    continue;
                }
                let e = (idx_v[pos] as usize).min(num_experts - 1);
                let ar = &mlp_v[pos * k..(pos + 1) * k];
                let qr = (e * n + col) * wpr;
                let sr = (e * n + col) * gpr;
                acc += w * dot_row_q(is_q8, ar, &dq[qr..qr + wpr], &dsb[sr..sr + gpr], k);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                res[row * n + col] = T::from_f32_val(acc as f32);
            }
        }
    }
    out.write().copy_from_slice(&res);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_head_masked_host<T: HostLlmFloat>(
    is_q8: bool,
    a: &HostBuffer<T>,
    q_weights: &HostBuffer<u32>,
    scales_biases: &HostBuffer<u32>,
    head_weights: &HostBuffer<T>,
    out: &HostBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    n_heads: usize,
    d_head: usize,
    mask_output_heads: bool,
) -> Result<()> {
    check_alias(
        out.aliases(a) || out.aliases(head_weights),
        "matmul_head_masked output must not alias a or head_weights",
    )?;
    let a_v: Vec<f32> = a.read().iter().map(|&v| v.to_f32_val()).collect();
    let q_v = q_weights.read().to_vec();
    let sb_v = scales_biases.read().to_vec();
    let hw_v: Vec<f32> = head_weights
        .read()
        .iter()
        .map(|&v| v.to_f32_val())
        .collect();
    validate_head_masked_quant_matmul_shapes(
        is_q8,
        a_v.len(),
        q_v.len(),
        sb_v.len(),
        hw_v.len(),
        out.read().len(),
        m,
        n,
        k,
        n_heads,
        d_head,
        mask_output_heads,
    )?;
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (gs, wpu) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32)
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32)
    };
    let wpr = k / wpu;
    let gpr = k / gs;
    let mut masked_a = vec![0.0_f32; k];
    let mut res = vec![T::from_f32_val(0.0); m * n];
    for row in 0..m {
        let ar = if mask_output_heads {
            &a_v[row * k..(row + 1) * k]
        } else {
            for h in 0..n_heads {
                let keep = hw_v[row * n_heads + h] != 0.0;
                let s = h * d_head;
                if keep {
                    masked_a[s..s + d_head]
                        .copy_from_slice(&a_v[row * k + s..row * k + s + d_head]);
                } else {
                    masked_a[s..s + d_head].fill(0.0);
                }
            }
            &masked_a[..]
        };
        for col in 0..n {
            if mask_output_heads && hw_v[row * n_heads + (col / d_head)] == 0.0 {
                continue;
            }
            let val = dot_row_q(
                is_q8,
                ar,
                &q_v[col * wpr..(col + 1) * wpr],
                &sb_v[col * gpr..(col + 1) * gpr],
                k,
            );
            #[allow(clippy::cast_possible_truncation)]
            {
                res[row * n + col] = T::from_f32_val(val as f32);
            }
        }
    }
    out.write().copy_from_slice(&res);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HostFlashAttentionDecodeOps, HostQuantizedMatmulOps};
    use hephaestus_core::{
        ComputeDevice, FlashAttentionDecodeOps, FlashDecodeConfig, QuantizedMatmulOps,
        quantize_q4_group64_f32, quantize_q8_group64_f32,
    };

    #[test]
    fn host_sparse_router_moh_and_moe_smoke() {
        let dev = HostDevice;
        let x = dev.upload(&vec![0.5_f32; 64]).expect("x");
        let n_w = dev.upload(&vec![1.0_f32; 64]).expect("n_w");
        let gate = dev
            .upload(
                &(0..4 * 64)
                    .map(|i| (i / 64) as f32 * 0.1)
                    .collect::<Vec<_>>(),
            )
            .expect("gate");
        let bias = dev.upload(&[0.0_f32; 4]).expect("bias");
        let idx = dev.alloc_zeroed::<u32>(2).expect("idx");
        let wts = dev.alloc_zeroed::<f32>(2).expect("wts");
        let rcfg = SparseRouterConfig {
            rows: 1,
            hidden: 64,
            num_slots: 4,
            top_k: 2,
            score_kind: SparseRouterScoreKind::Softmax,
            norm_eps: 1e-5,
            has_pre_norm: true,
            logit_softcap: Some(5.0),
            norm_topk_prob: true,
            routed_scale: 1.0,
        };
        HostSparseRouterOps
            .sparse_router_topk_into(&dev, &x, &n_w, &gate, &bias, &idx, &wts, rcfg)
            .expect("router");
        assert_eq!(idx.read().as_slice(), &[3, 2]);
        let ws: f32 = wts.read().iter().sum();
        assert!((ws - 1.0).abs() < 1e-5);

        let hw = dev.alloc_zeroed::<f32>(6).expect("hw");
        let moh = MohHeadExpandConfig {
            n_heads: 6,
            n_kv_heads: 6,
            num_shared_heads: 2,
            shared_weight_scale: 1.0,
            route_by_kv_group: false,
        };
        HostSparseRouterOps
            .moh_router_weights_into(&dev, &x, &n_w, &gate, &bias, &hw, rcfg, moh)
            .expect("moh");
        assert_eq!(hw.read()[0], 1.0);
        assert_eq!(hw.read()[1], 1.0);
        assert_eq!(hw.read()[2], 0.0);
        assert_eq!(hw.read()[3], 0.0);

        let q = dev.upload(&vec![0.1_f32; 6 * 64]).expect("q");
        let k = dev.upload(&vec![0.2_f32; 6 * 8 * 64]).expect("k");
        let v = dev.upload(&vec![0.3_f32; 6 * 8 * 64]).expect("v");
        let fo = dev.alloc_zeroed::<f32>(6 * 64).expect("fo");
        let fd_cfg = HeadMaskedFlashDecodeConfig {
            base: FlashDecodeConfig {
                batch: 1,
                n_q: 6,
                n_kv: 6,
                d_head: 64,
                kv_stride: 8,
                kv_len: 8,
                scale: 0.125,
                window_size: None,
                num_sink_tokens: 0,
            },
            num_shared_kv_heads: 2,
            routed_window_size: Some(4),
            routed_sink_tokens: 1,
        };
        HostFlashAttentionDecodeOps
            .flash_decode_head_masked_into(&dev, &q, &k, &v, &hw, &fo, fd_cfg)
            .expect("fd hm");
        assert!(fo.read()[2 * 64..4 * 64].iter().all(|&z| z == 0.0));
        assert!(fo.read()[0] > 0.0);

        // Q4 & Q8 indexed MoE + head-masked matmul
        let wg = vec![0.1_f32; 2 * 64 * 64];
        let p4 = quantize_q4_group64_f32(&wg, 2 * 64, 64).expect("p4");
        let p8 = quantize_q8_group64_f32(&wg, 2 * 64, 64).expect("p8");
        let a = dev.upload(&vec![0.5_f32; 64]).expect("a");
        let eidx = dev.upload(&[0_u32, 1]).expect("eidx");
        let ew = dev.upload(&[0.6_f32, 0.4]).expect("ew");
        let mlp = dev.alloc_zeroed::<f32>(2 * 64).expect("mlp");
        let mout = dev.alloc_zeroed::<f32>(64).expect("mout");
        let q4b = dev.upload(&p4.q_weights).expect("q4b");
        let sb4b = dev.upload(&p4.scales_biases).expect("sb4b");
        HostQuantizedMatmulOps
            .q4_moe_gate_up_swiglu_indexed_into(
                &dev, &a, &eidx, &q4b, &sb4b, &q4b, &sb4b, &mlp, 1, 2, 2, 64, 64,
            )
            .expect("q4 gu");
        HostQuantizedMatmulOps
            .q4_moe_down_reduce_indexed_into(
                &dev, &mlp, &eidx, &ew, &q4b, &sb4b, &mout, 1, 2, 2, 64, 64, false,
            )
            .expect("q4 dr");
        let q8b = dev.upload(&p8.q_weights).expect("q8b");
        let sb8b = dev.upload(&p8.scales_biases).expect("sb8b");
        HostQuantizedMatmulOps
            .q8_moe_gate_up_swiglu_indexed_into(
                &dev, &a, &eidx, &q8b, &sb8b, &q8b, &sb8b, &mlp, 1, 2, 2, 64, 64,
            )
            .expect("q8 gu");
        HostQuantizedMatmulOps
            .q8_moe_down_reduce_indexed_into(
                &dev, &mlp, &eidx, &ew, &q8b, &sb8b, &mout, 1, 2, 2, 64, 64, false,
            )
            .expect("q8 dr");
        let hm_hw = dev.upload(&[1.0_f32, 0.0]).expect("hm_hw");
        let hm_a = dev.upload(&vec![0.2_f32; 128]).expect("hm_a");
        let hm_p4 = quantize_q4_group64_f32(&vec![0.1_f32; 64 * 128], 64, 128).expect("hm_p4");
        let hm_p8 = quantize_q8_group64_f32(&vec![0.1_f32; 64 * 128], 64, 128).expect("hm_p8");
        let hm_q4 = dev.upload(&hm_p4.q_weights).expect("hm_q4");
        let hm_sb4 = dev.upload(&hm_p4.scales_biases).expect("hm_sb4");
        let hm_q8 = dev.upload(&hm_p8.q_weights).expect("hm_q8");
        let hm_sb8 = dev.upload(&hm_p8.scales_biases).expect("hm_sb8");
        HostQuantizedMatmulOps
            .q4_matmul_head_masked_into(
                &dev, &hm_a, &hm_q4, &hm_sb4, &hm_hw, &mout, 1, 64, 128, 2, 64, false,
            )
            .expect("hm q4");
        HostQuantizedMatmulOps
            .q8_matmul_head_masked_into(
                &dev, &hm_a, &hm_q8, &hm_sb8, &hm_hw, &mout, 1, 64, 128, 2, 64, false,
            )
            .expect("hm q8");
    }
}
