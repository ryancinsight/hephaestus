//! Device-neutral bottleneck-MLP sparse router seam (optional 2-layer SiLU MLP,
//! bias, and `log(rms + eps)` difficulty feature for MoH/MoE routing).

use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};
use crate::domain::sparse_routing_ops::{
    MohHeadExpandConfig, SPARSE_ROUTER_MAX_SLOTS, SparseRouterConfig, validate_moh_router_config,
    validate_sparse_router_config,
};
use eunomia::Pod;

/// Configuration for [`SparseRouterMlpOps`] 2-layer bottleneck-MLP gating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseRouterMlpConfig {
    /// Base sparse router config (`rows`, `hidden`, `num_slots`, `top_k`, norm, soft-cap, scale).
    pub base: SparseRouterConfig,
    /// Bottleneck hidden width (`r >= 1`, `r <= SPARSE_ROUTER_MAX_SLOTS`).
    pub mlp_hidden: usize,
    /// Whether `b1` (`[mlp_hidden]`) and `b2` (`[num_slots]`) biases are applied.
    pub has_bias: bool,
    /// Weight multiplying `ln(rms(x) + base.norm_eps)` added to every slot logit.
    pub norm_feature_weight: f32,
}

/// Device-neutral seam for 2-layer bottleneck-MLP sparse top-K and MoH routing.
pub trait SparseRouterMlpOps<D: ComputeDevice, T: Pod> {
    /// Compute deterministic top-K routed slot indices `[rows, top_k]` (`u32`) and
    /// scaled weights `[rows, top_k]` (`f32`) using a 2-layer SiLU bottleneck MLP gate.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or params.
    #[allow(clippy::too_many_arguments)]
    fn sparse_router_mlp_topk_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        pre_norm_weight: &D::Buffer<T>,
        w1: &D::Buffer<f32>,
        b1: &D::Buffer<f32>,
        w2: &D::Buffer<f32>,
        b2: &D::Buffer<f32>,
        load_balance_bias: &D::Buffer<f32>,
        out_indices: &D::Buffer<u32>,
        out_weights: &D::Buffer<f32>,
        cfg: SparseRouterMlpConfig,
    ) -> Result<()>;

    /// Compute MoH per-query-head weights `[rows, n_heads]` (`T`) using a 2-layer
    /// SiLU bottleneck MLP gate.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or params.
    #[allow(clippy::too_many_arguments)]
    fn moh_router_mlp_weights_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        pre_norm_weight: &D::Buffer<T>,
        w1: &D::Buffer<f32>,
        b1: &D::Buffer<f32>,
        w2: &D::Buffer<f32>,
        b2: &D::Buffer<f32>,
        load_balance_bias: &D::Buffer<f32>,
        out_head_weights: &D::Buffer<T>,
        cfg: SparseRouterMlpConfig,
        moh_cfg: MohHeadExpandConfig,
    ) -> Result<()>;
}

fn cfg_err(message: impl Into<String>) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: message.into(),
    }
}

fn validate_mlp_weights(
    w1_len: usize,
    b1_len: usize,
    w2_len: usize,
    b2_len: usize,
    cfg: SparseRouterMlpConfig,
) -> Result<()> {
    if !cfg.norm_feature_weight.is_finite() {
        return Err(cfg_err(
            "sparse_router_mlp norm_feature_weight must be finite",
        ));
    }
    if cfg.norm_feature_weight != 0.0 && cfg.base.norm_eps <= 0.0 {
        return Err(cfg_err(
            "sparse_router_mlp norm_eps must be > 0 when norm_feature_weight != 0",
        ));
    }
    if cfg.mlp_hidden == 0 || cfg.mlp_hidden > SPARSE_ROUTER_MAX_SLOTS {
        return Err(cfg_err(format!(
            "sparse_router_mlp mlp_hidden ({}) must be in 1..={SPARSE_ROUTER_MAX_SLOTS}",
            cfg.mlp_hidden
        )));
    }
    if cfg.base.rows == 0 {
        return Ok(());
    }
    let exp_w1 = cfg
        .mlp_hidden
        .checked_mul(cfg.base.hidden)
        .ok_or_else(|| cfg_err("sparse_router_mlp w1 overflow"))?;
    let exp_w2 = cfg
        .base
        .num_slots
        .checked_mul(cfg.mlp_hidden)
        .ok_or_else(|| cfg_err("sparse_router_mlp w2 overflow"))?;
    if w1_len != exp_w1 || w2_len != exp_w2 {
        return Err(cfg_err(format!(
            "sparse_router_mlp weight mismatch: w1={w1_len}/{exp_w1}, w2={w2_len}/{exp_w2}"
        )));
    }
    if cfg.has_bias && (b1_len != cfg.mlp_hidden || b2_len != cfg.base.num_slots) {
        return Err(cfg_err("sparse_router_mlp bias length mismatch"));
    }
    if !cfg.has_bias && (b1_len < 1 || b2_len < 1) {
        return Err(cfg_err(
            "sparse_router_mlp dummy bias buffers must have len >= 1",
        ));
    }
    Ok(())
}

/// Validate [`SparseRouterMlpOps::sparse_router_mlp_topk_into`].
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or params.
#[allow(clippy::too_many_arguments)]
pub fn validate_sparse_router_mlp_config(
    x_len: usize,
    pre_norm_len: usize,
    w1_len: usize,
    b1_len: usize,
    w2_len: usize,
    b2_len: usize,
    bias_len: usize,
    out_indices_len: usize,
    out_weights_len: usize,
    cfg: SparseRouterMlpConfig,
) -> Result<()> {
    validate_mlp_weights(w1_len, b1_len, w2_len, b2_len, cfg)?;
    let exp_gate = cfg.base.num_slots.checked_mul(cfg.base.hidden).unwrap_or(0);
    validate_sparse_router_config(
        x_len,
        pre_norm_len,
        exp_gate,
        bias_len,
        out_indices_len,
        out_weights_len,
        cfg.base,
    )
}

/// Validate [`SparseRouterMlpOps::moh_router_mlp_weights_into`].
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or params.
#[allow(clippy::too_many_arguments)]
pub fn validate_moh_router_mlp_config(
    x_len: usize,
    pre_norm_len: usize,
    w1_len: usize,
    b1_len: usize,
    w2_len: usize,
    b2_len: usize,
    bias_len: usize,
    out_hw_len: usize,
    cfg: SparseRouterMlpConfig,
    moh_cfg: MohHeadExpandConfig,
) -> Result<()> {
    validate_mlp_weights(w1_len, b1_len, w2_len, b2_len, cfg)?;
    let exp_gate = cfg.base.num_slots.checked_mul(cfg.base.hidden).unwrap_or(0);
    validate_moh_router_config(
        x_len,
        pre_norm_len,
        exp_gate,
        bias_len,
        out_hw_len,
        cfg.base,
        moh_cfg,
    )
}
