//! Host reference implementation for [`hephaestus_core::SparseRouterMlpOps`].

use hephaestus_core::{
    MohHeadExpandConfig, Result, SparseRouterMlpConfig, SparseRouterMlpOps, SparseRouterScoreKind,
    validate_moh_router_mlp_config, validate_sparse_router_mlp_config,
};

use crate::llm_ops::HostLlmFloat;
use crate::{HostBuffer, HostDevice};

/// Host reference implementation of [`SparseRouterMlpOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostSparseRouterMlpOps;

#[allow(clippy::too_many_arguments)]
fn eval_mlp_router_host_f64<T: HostLlmFloat>(
    x: &[T],
    pre_norm: &[T],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    lb_bias: &[f32],
    cfg: SparseRouterMlpConfig,
) -> (Vec<u32>, Vec<f64>) {
    let base = cfg.base;
    let mut out_idx = vec![0_u32; base.rows * base.top_k];
    let mut out_w = vec![0.0_f64; base.rows * base.top_k];
    let mut normed = vec![0.0_f64; base.hidden];
    let mut hid = vec![0.0_f64; cfg.mlp_hidden];
    let mut logits = vec![0.0_f64; base.num_slots];
    let mut probs = vec![0.0_f64; base.num_slots];
    let mut picked = vec![false; base.num_slots];
    let r_scale = f64::from(base.routed_scale);

    for row in 0..base.rows {
        let xr = &x[row * base.hidden..(row + 1) * base.hidden];
        let mut sum_sq = 0.0_f64;
        for &v in xr {
            let vf = f64::from(v.to_f32_val());
            sum_sq += vf * vf;
        }
        let rms = (sum_sq / (base.hidden as f64) + f64::from(base.norm_eps)).sqrt();
        let inv_rms = if rms > 0.0 { 1.0 / rms } else { 0.0 };
        for c in 0..base.hidden {
            let vf = f64::from(xr[c].to_f32_val());
            normed[c] = if base.has_pre_norm {
                vf * inv_rms * f64::from(pre_norm[c].to_f32_val())
            } else {
                vf
            };
        }
        let norm_feat = if cfg.norm_feature_weight != 0.0 {
            f64::from(cfg.norm_feature_weight) * (rms + f64::from(base.norm_eps)).ln()
        } else {
            0.0
        };

        for h in 0..cfg.mlp_hidden {
            let wr = &w1[h * base.hidden..(h + 1) * base.hidden];
            let mut acc = if cfg.has_bias { f64::from(b1[h]) } else { 0.0 };
            for c in 0..base.hidden {
                acc += normed[c] * f64::from(wr[c]);
            }
            let sig = if acc >= 0.0 {
                1.0 / (1.0 + (-acc).exp())
            } else {
                let e = acc.exp();
                e / (1.0 + e)
            };
            hid[h] = acc * sig;
        }

        let mut max_l = f64::NEG_INFINITY;
        for s in 0..base.num_slots {
            let wr = &w2[s * cfg.mlp_hidden..(s + 1) * cfg.mlp_hidden];
            let mut acc = if cfg.has_bias { f64::from(b2[s]) } else { 0.0 } + norm_feat;
            for h in 0..cfg.mlp_hidden {
                acc += hid[h] * f64::from(wr[h]);
            }
            if let Some(cap) = base.logit_softcap {
                let c64 = f64::from(cap);
                acc = c64 * (acc / c64).tanh();
            }
            logits[s] = acc;
            if acc > max_l {
                max_l = acc;
            }
        }

        match base.score_kind {
            SparseRouterScoreKind::Softmax => {
                let mut sum_e = 0.0_f64;
                for s in 0..base.num_slots {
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
                for s in 0..base.num_slots {
                    probs[s] = 1.0 / (1.0 + (-logits[s]).exp());
                }
            }
        }

        picked.fill(false);
        let mut sum_sel = 0.0_f64;
        let rbase = row * base.top_k;
        for k_i in 0..base.top_k {
            let mut best_s = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            let mut found = false;
            for s in 0..base.num_slots {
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
                out_idx[rbase + k_i] = best_s as u32;
            }
            out_w[rbase + k_i] = probs[best_s];
            sum_sel += probs[best_s];
        }
        let inv_sel = if base.norm_topk_prob {
            if sum_sel > 0.0 { 1.0 / sum_sel } else { 0.0 }
        } else {
            1.0
        };
        for k_i in 0..base.top_k {
            out_w[rbase + k_i] *= inv_sel * r_scale;
        }
    }
    (out_idx, out_w)
}

macro_rules! impl_host_sparse_router_mlp {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SparseRouterMlpOps<HostDevice, $ty> for HostSparseRouterMlpOps {
                fn sparse_router_mlp_topk_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    pre_norm_weight: &HostBuffer<$ty>,
                    w1: &HostBuffer<f32>,
                    b1: &HostBuffer<f32>,
                    w2: &HostBuffer<f32>,
                    b2: &HostBuffer<f32>,
                    load_balance_bias: &HostBuffer<f32>,
                    out_indices: &HostBuffer<u32>,
                    out_weights: &HostBuffer<f32>,
                    cfg: SparseRouterMlpConfig,
                ) -> Result<()> {
                    let xv = x.read().to_vec();
                    let nv = pre_norm_weight.read().to_vec();
                    let w1v = w1.read().to_vec();
                    let b1v = b1.read().to_vec();
                    let w2v = w2.read().to_vec();
                    let b2v = b2.read().to_vec();
                    let bv = load_balance_bias.read().to_vec();
                    validate_sparse_router_mlp_config(
                        xv.len(), nv.len(), w1v.len(), b1v.len(), w2v.len(), b2v.len(),
                        bv.len(), out_indices.read().len(), out_weights.read().len(), cfg,
                    )?;
                    if cfg.base.rows == 0 || cfg.base.top_k == 0 {
                        return Ok(());
                    }
                    let (idx, wt) = eval_mlp_router_host_f64(&xv, &nv, &w1v, &b1v, &w2v, &b2v, &bv, cfg);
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

                fn moh_router_mlp_weights_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    pre_norm_weight: &HostBuffer<$ty>,
                    w1: &HostBuffer<f32>,
                    b1: &HostBuffer<f32>,
                    w2: &HostBuffer<f32>,
                    b2: &HostBuffer<f32>,
                    load_balance_bias: &HostBuffer<f32>,
                    out_head_weights: &HostBuffer<$ty>,
                    cfg: SparseRouterMlpConfig,
                    moh_cfg: MohHeadExpandConfig,
                ) -> Result<()> {
                    let xv = x.read().to_vec();
                    let nv = pre_norm_weight.read().to_vec();
                    let w1v = w1.read().to_vec();
                    let b1v = b1.read().to_vec();
                    let w2v = w2.read().to_vec();
                    let b2v = b2.read().to_vec();
                    let bv = load_balance_bias.read().to_vec();
                    validate_moh_router_mlp_config(
                        xv.len(), nv.len(), w1v.len(), b1v.len(), w2v.len(), b2v.len(),
                        bv.len(), out_head_weights.read().len(), cfg, moh_cfg,
                    )?;
                    if cfg.base.rows == 0 {
                        return Ok(());
                    }
                    let (idx, wt) = eval_mlp_router_host_f64(&xv, &nv, &w1v, &b1v, &w2v, &b2v, &bv, cfg);
                    let mut out = vec![<$ty as HostLlmFloat>::from_f32_val(0.0); cfg.base.rows * moh_cfg.n_heads];
                    let s_val = <$ty as HostLlmFloat>::from_f32_val(moh_cfg.shared_weight_scale);
                    let n_rep = moh_cfg.n_heads / moh_cfg.n_kv_heads;
                    for row in 0..cfg.base.rows {
                        let hw_base = row * moh_cfg.n_heads;
                        let r_base = row * cfg.base.top_k;
                        if moh_cfg.route_by_kv_group {
                            for g in 0..moh_cfg.num_shared_heads {
                                for r in 0..n_rep {
                                    out[hw_base + g * n_rep + r] = s_val;
                                }
                            }
                            for k_i in 0..cfg.base.top_k {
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
                            for k_i in 0..cfg.base.top_k {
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

impl_host_sparse_router_mlp!(f32, eunomia::F16);
