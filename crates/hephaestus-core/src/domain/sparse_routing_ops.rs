//! Device-neutral sparse routing, Mixture-of-Heads (MoH), and indexed MoE contracts.
//!
//! These seams allow fused on-device top-K gating, zero-KV-bandwidth head-masked
//! Flash-Decoding, and indirect quantized Mixture-of-Experts execution with zero
//! host synchronization inside decode loops.

use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};
use crate::domain::llm_ops::{
    FlashDecodeConfig, Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32,
    validate_flash_decode_config, validate_flash_decode_multi_query_config,
};
use eunomia::Pod;

/// Maximum number of routed slots supported by GPU workgroup shared-memory routers.
pub const SPARSE_ROUTER_MAX_SLOTS: usize = 256;

/// Scoring activation applied to router logits before top-K selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SparseRouterScoreKind {
    /// Softmax probability distribution across all `num_slots` logits.
    Softmax = 0,
    /// Independent elementwise logistic sigmoid scores per slot.
    Sigmoid = 1,
}

/// Configuration for [`SparseRouterOps`] fused gating and deterministic top-K selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseRouterConfig {
    /// Number of token rows (`M`).
    pub rows: usize,
    /// Hidden width (`D`) of input activations `x` and `gate_w` rows.
    pub hidden: usize,
    /// Number of candidate routed slots (`S <= 256`).
    pub num_slots: usize,
    /// Number of top slots selected per token row (`1 <= top_k <= num_slots`).
    pub top_k: usize,
    /// Scoring nonlinearity applied to router logits.
    pub score_kind: SparseRouterScoreKind,
    /// Epsilon for optional pre-RMSNorm (`>= 0.0`, finite).
    pub norm_eps: f32,
    /// When `true`, apply RMSNorm using `pre_norm_weight` (`[hidden]`) before gating.
    pub has_pre_norm: bool,
    /// Optional Gemma/Grok-style soft-cap `cap * tanh(logit / cap)` (`cap > 0.0`).
    pub logit_softcap: Option<f32>,
    /// When `true`, renormalize selected top-K probabilities to sum to `1.0`.
    pub norm_topk_prob: bool,
    /// Multiplier applied to every emitted routed slot weight (e.g., ReZero scale).
    pub routed_scale: f32,
}

/// Configuration expanding routed MoH slot weights into per-query-head weights `[rows, n_heads]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MohHeadExpandConfig {
    /// Total query heads (`n_q`).
    pub n_heads: usize,
    /// Total key/value head groups (`n_kv`, positive divisor of `n_heads`).
    pub n_kv_heads: usize,
    /// Number of leading always-active shared heads (or KV groups if `route_by_kv_group`).
    pub num_shared_heads: usize,
    /// Constant weight assigned to always-active shared heads.
    pub shared_weight_scale: f32,
    /// When `true`, route over KV groups (`num_shared_heads + num_slots == n_kv_heads`)
    /// and replicate each group's weight across all `n_heads / n_kv_heads` query heads.
    /// When `false`, route over individual query heads (`num_shared_heads + num_slots == n_heads`).
    pub route_by_kv_group: bool,
}

/// Configuration for head-masked SparseMoH Flash-Decoding with optional head-tiered KV windows.
///
/// Shared KV groups (`kv_head < num_shared_kv_heads`) use `base.window_size` and
/// `base.num_sink_tokens`. Routed KV groups (`kv_head >= num_shared_kv_heads`) use
/// `routed_window_size` and `routed_sink_tokens` when `routed_window_size.is_some()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadMaskedFlashDecodeConfig {
    /// Standard Flash-Decode dimensions, KV stride, scale, and shared-head window/sink.
    pub base: FlashDecodeConfig,
    /// Number of leading KV groups treated as shared/global heads (`<= base.n_kv`).
    pub num_shared_kv_heads: usize,
    /// Optional tighter sliding window applied only to routed KV groups.
    ///
    /// When `Some`, must be positive (use `None` to inherit `base.window_size`
    /// and `base.num_sink_tokens`).
    pub routed_window_size: Option<usize>,
    /// Number of leading sink tokens retained by routed KV groups when `routed_window_size` is set.
    pub routed_sink_tokens: usize,
}

/// Device-neutral fused GPU sparse router and MoH head-weight expansion seam.
pub trait SparseRouterOps<D: ComputeDevice, T: Pod> {
    /// Compute deterministic top-K routed slot indices `[rows, top_k]` (`u32`) and
    /// scaled weights `[rows, top_k]` (`f32`) from activations `x` (`[rows, hidden]`).
    ///
    /// Tie-breaking on equal biased selection scores (`prob + bias`) picks the lower
    /// slot index deterministically, matching CPU reference routing.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes,
    /// out-of-range parameters, overflow, or output aliasing.
    #[allow(clippy::too_many_arguments)]
    fn sparse_router_topk_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        pre_norm_weight: &D::Buffer<T>,
        gate_w: &D::Buffer<f32>,
        load_balance_bias: &D::Buffer<f32>,
        out_indices: &D::Buffer<u32>,
        out_weights: &D::Buffer<f32>,
        cfg: SparseRouterConfig,
    ) -> Result<()>;

    /// Compute MoH per-query-head weights `[rows, n_heads]` (`T`) directly on device.
    ///
    /// Shared heads receive `shared_weight_scale`, active top-K routed heads receive
    /// `routed_weight * router_cfg.routed_scale`, and inactive heads receive exact `0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes,
    /// out-of-range parameters, overflow, or output aliasing.
    #[allow(clippy::too_many_arguments)]
    fn moh_router_weights_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        pre_norm_weight: &D::Buffer<T>,
        gate_w: &D::Buffer<f32>,
        load_balance_bias: &D::Buffer<f32>,
        out_head_weights: &D::Buffer<T>,
        router_cfg: SparseRouterConfig,
        moh_cfg: MohHeadExpandConfig,
    ) -> Result<()>;
}

fn cfg_err(message: impl Into<String>) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: message.into(),
    }
}

fn validate_router_common(
    x_len: usize,
    pre_norm_len: usize,
    gate_w_len: usize,
    bias_len: usize,
    cfg: SparseRouterConfig,
) -> Result<()> {
    if !cfg.norm_eps.is_finite() || cfg.norm_eps < 0.0 {
        return Err(cfg_err(format!(
            "sparse_router norm_eps must be finite and >= 0, got {}",
            cfg.norm_eps
        )));
    }
    if !cfg.routed_scale.is_finite() {
        return Err(cfg_err(format!(
            "sparse_router routed_scale must be finite, got {}",
            cfg.routed_scale
        )));
    }
    if let Some(cap) = cfg.logit_softcap
        && (!cap.is_finite() || cap <= 0.0)
    {
        return Err(cfg_err(format!(
            "sparse_router logit_softcap must be finite and > 0, got {cap}"
        )));
    }
    if cfg.num_slots > SPARSE_ROUTER_MAX_SLOTS {
        return Err(cfg_err(format!(
            "sparse_router num_slots ({}) exceeds maximum {SPARSE_ROUTER_MAX_SLOTS}",
            cfg.num_slots
        )));
    }
    if cfg.rows == 0 {
        return Ok(());
    }
    if cfg.hidden == 0 {
        return Err(cfg_err("sparse_router hidden must be > 0 when rows > 0"));
    }
    if cfg.top_k > cfg.num_slots {
        return Err(cfg_err(format!(
            "sparse_router top_k ({}) exceeds num_slots ({})",
            cfg.top_k, cfg.num_slots
        )));
    }
    let expected_x = cfg
        .rows
        .checked_mul(cfg.hidden)
        .ok_or_else(|| cfg_err("sparse_router rows * hidden overflows usize"))?;
    let expected_gate = cfg
        .num_slots
        .checked_mul(cfg.hidden)
        .ok_or_else(|| cfg_err("sparse_router num_slots * hidden overflows usize"))?;
    if x_len != expected_x {
        return Err(cfg_err(format!(
            "sparse_router x length mismatch: expected {expected_x}, got {x_len}"
        )));
    }
    let min_norm = if cfg.has_pre_norm { cfg.hidden } else { 1 };
    if cfg.has_pre_norm && pre_norm_len != cfg.hidden {
        return Err(cfg_err(format!(
            "sparse_router pre_norm length mismatch: expected {}, got {pre_norm_len}",
            cfg.hidden
        )));
    }
    if !cfg.has_pre_norm && pre_norm_len < min_norm {
        return Err(cfg_err(
            "sparse_router requires non-empty dummy pre_norm buffer when has_pre_norm=false",
        ));
    }
    if cfg.num_slots > 0 && gate_w_len != expected_gate {
        return Err(cfg_err(format!(
            "sparse_router gate_w length mismatch: expected {expected_gate}, got {gate_w_len}"
        )));
    }
    if cfg.num_slots == 0 && gate_w_len < 1 {
        return Err(cfg_err(
            "sparse_router requires non-empty dummy gate_w buffer when num_slots=0",
        ));
    }
    if cfg.num_slots > 0 && bias_len != cfg.num_slots {
        return Err(cfg_err(format!(
            "sparse_router load_balance_bias length mismatch: expected {}, got {bias_len}",
            cfg.num_slots
        )));
    }
    if cfg.num_slots == 0 && bias_len < 1 {
        return Err(cfg_err(
            "sparse_router requires non-empty dummy load_balance_bias buffer when num_slots=0",
        ));
    }
    Ok(())
}

/// Validate [`SparseRouterOps::sparse_router_topk_into`] dimensions and buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid parameters or buffer mismatches.
#[allow(clippy::too_many_arguments)]
pub fn validate_sparse_router_config(
    x_len: usize,
    pre_norm_len: usize,
    gate_w_len: usize,
    bias_len: usize,
    out_indices_len: usize,
    out_weights_len: usize,
    cfg: SparseRouterConfig,
) -> Result<()> {
    validate_router_common(x_len, pre_norm_len, gate_w_len, bias_len, cfg)?;
    if cfg.rows == 0 || cfg.top_k == 0 {
        return Ok(());
    }
    if cfg.num_slots == 0 {
        return Err(cfg_err(
            "sparse_router num_slots must be > 0 when top_k > 0",
        ));
    }
    let expected_out = cfg
        .rows
        .checked_mul(cfg.top_k)
        .ok_or_else(|| cfg_err("sparse_router rows * top_k overflows usize"))?;
    if out_indices_len != expected_out || out_weights_len != expected_out {
        return Err(cfg_err(format!(
            "sparse_router output length mismatch: expected {expected_out}, got indices={out_indices_len}, weights={out_weights_len}"
        )));
    }
    Ok(())
}

/// Validate [`SparseRouterOps::moh_router_weights_into`] dimensions and buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid parameters or buffer mismatches.
#[allow(clippy::too_many_arguments)]
pub fn validate_moh_router_config(
    x_len: usize,
    pre_norm_len: usize,
    gate_w_len: usize,
    bias_len: usize,
    out_head_weights_len: usize,
    router_cfg: SparseRouterConfig,
    moh_cfg: MohHeadExpandConfig,
) -> Result<()> {
    if !moh_cfg.shared_weight_scale.is_finite() {
        return Err(cfg_err(format!(
            "moh_router shared_weight_scale must be finite, got {}",
            moh_cfg.shared_weight_scale
        )));
    }
    validate_router_common(x_len, pre_norm_len, gate_w_len, bias_len, router_cfg)?;
    if router_cfg.rows == 0 {
        return Ok(());
    }
    if moh_cfg.n_heads == 0
        || moh_cfg.n_kv_heads == 0
        || !moh_cfg.n_heads.is_multiple_of(moh_cfg.n_kv_heads)
    {
        return Err(cfg_err(format!(
            "moh_router requires positive n_heads ({}) divisible by positive n_kv_heads ({})",
            moh_cfg.n_heads, moh_cfg.n_kv_heads
        )));
    }
    let total_slots = if moh_cfg.route_by_kv_group {
        moh_cfg.n_kv_heads
    } else {
        moh_cfg.n_heads
    };
    let expected_slots = moh_cfg
        .num_shared_heads
        .checked_add(router_cfg.num_slots)
        .ok_or_else(|| cfg_err("moh_router num_shared_heads + num_slots overflows usize"))?;
    if expected_slots != total_slots {
        return Err(cfg_err(format!(
            "moh_router slot count mismatch: shared ({}) + routed ({}) != {total_slots}",
            moh_cfg.num_shared_heads, router_cfg.num_slots
        )));
    }
    let expected_out = router_cfg
        .rows
        .checked_mul(moh_cfg.n_heads)
        .ok_or_else(|| cfg_err("moh_router rows * n_heads overflows usize"))?;
    if out_head_weights_len != expected_out {
        return Err(cfg_err(format!(
            "moh_router out_head_weights mismatch: expected {expected_out}, got {out_head_weights_len}"
        )));
    }
    Ok(())
}

/// Validate head-masked single-token Flash-Decode buffer lengths and config.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or head-tier config.
pub fn validate_head_masked_flash_decode_config(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    head_weights_len: usize,
    out_len: usize,
    cfg: HeadMaskedFlashDecodeConfig,
) -> Result<()> {
    validate_flash_decode_config(q_len, k_len, v_len, out_len, cfg.base)?;
    if cfg.routed_window_size == Some(0) {
        return Err(cfg_err(
            "flash_decode_head_masked routed_window_size must be positive when Some",
        ));
    }
    if cfg.base.batch == 0 || cfg.base.n_q == 0 || cfg.base.n_kv == 0 || cfg.base.d_head == 0 {
        return Ok(());
    }
    if cfg.num_shared_kv_heads > cfg.base.n_kv {
        return Err(cfg_err(format!(
            "flash_decode_head_masked num_shared_kv_heads ({}) exceeds n_kv ({})",
            cfg.num_shared_kv_heads, cfg.base.n_kv
        )));
    }
    let expected_hw = cfg
        .base
        .batch
        .checked_mul(cfg.base.n_q)
        .ok_or_else(|| cfg_err("flash_decode_head_masked batch * n_q overflows usize"))?;
    if head_weights_len != expected_hw {
        return Err(cfg_err(format!(
            "flash_decode_head_masked head_weights mismatch: expected {expected_hw}, got {head_weights_len}"
        )));
    }
    Ok(())
}

/// Validate head-masked multi-query Flash-Decode buffer lengths and config.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or head-tier config.
#[allow(clippy::too_many_arguments)]
pub fn validate_head_masked_flash_decode_multi_query_config(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    head_weights_len: usize,
    out_len: usize,
    cfg: HeadMaskedFlashDecodeConfig,
    seq_q: usize,
) -> Result<()> {
    validate_flash_decode_multi_query_config(q_len, k_len, v_len, out_len, cfg.base, seq_q)?;
    if cfg.routed_window_size == Some(0) {
        return Err(cfg_err(
            "flash_decode_mq_head_masked routed_window_size must be positive when Some",
        ));
    }
    if cfg.base.batch == 0
        || cfg.base.n_q == 0
        || cfg.base.n_kv == 0
        || cfg.base.d_head == 0
        || seq_q == 0
    {
        return Ok(());
    }
    if cfg.num_shared_kv_heads > cfg.base.n_kv {
        return Err(cfg_err(format!(
            "flash_decode_mq_head_masked num_shared_kv_heads ({}) exceeds n_kv ({})",
            cfg.num_shared_kv_heads, cfg.base.n_kv
        )));
    }
    let expected_hw = cfg
        .base
        .batch
        .checked_mul(seq_q)
        .and_then(|v| v.checked_mul(cfg.base.n_q))
        .ok_or_else(|| {
            cfg_err("flash_decode_mq_head_masked head_weights length overflows usize")
        })?;
    if head_weights_len != expected_hw {
        return Err(cfg_err(format!(
            "flash_decode_mq_head_masked head_weights mismatch: expected {expected_hw}, got {head_weights_len}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_moe_common(
    group_size: usize,
    weights_per_u32: usize,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
    label: &str,
) -> Result<(usize, usize, usize)> {
    if m == 0 || top_k == 0 || n == 0 || k == 0 {
        return Ok((0, 0, 0));
    }
    if num_experts == 0 {
        return Err(cfg_err(format!("{label} num_experts must be > 0")));
    }
    if !k.is_multiple_of(group_size) {
        return Err(cfg_err(format!(
            "{label} k ({k}) must be a multiple of {group_size}"
        )));
    }
    let expected_idx = m
        .checked_mul(top_k)
        .ok_or_else(|| cfg_err(format!("{label} m * top_k overflows usize")))?;
    let expected_q = num_experts
        .checked_mul(n)
        .and_then(|v| v.checked_mul(k / weights_per_u32))
        .ok_or_else(|| cfg_err(format!("{label} q_weights length overflows usize")))?;
    let expected_sb = num_experts
        .checked_mul(n)
        .and_then(|v| v.checked_mul(k / group_size))
        .ok_or_else(|| cfg_err(format!("{label} scales_biases length overflows usize")))?;
    Ok((expected_idx, expected_q, expected_sb))
}

/// Validate indexed quantized MoE fused Gate+Up+SwiGLU buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on shape mismatches or overflow.
#[allow(clippy::too_many_arguments)]
pub fn validate_moe_gate_up_swiglu_indexed_shapes(
    is_q8: bool,
    a_len: usize,
    indices_len: usize,
    gate_q_len: usize,
    gate_sb_len: usize,
    up_q_len: usize,
    up_sb_len: usize,
    out_len: usize,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (gs, wpu, label) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, "q8_moe_gate_up_swiglu")
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, "q4_moe_gate_up_swiglu")
    };
    let (expected_idx, expected_q, expected_sb) =
        validate_moe_common(gs, wpu, m, num_experts, top_k, n, k, label)?;
    if expected_idx == 0 {
        return Ok(());
    }
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| cfg_err(format!("{label} m * k overflows usize")))?;
    let expected_out = expected_idx
        .checked_mul(n)
        .ok_or_else(|| cfg_err(format!("{label} m * top_k * n overflows usize")))?;
    if a_len != expected_a
        || indices_len != expected_idx
        || gate_q_len != expected_q
        || gate_sb_len != expected_sb
        || up_q_len != expected_q
        || up_sb_len != expected_sb
        || out_len != expected_out
    {
        return Err(cfg_err(format!(
            "{label} shape mismatch: m={m} E={num_experts} top_k={top_k} n={n} k={k} (a={a_len}/{expected_a}, idx={indices_len}/{expected_idx}, gq={gate_q_len}/{expected_q}, gsb={gate_sb_len}/{expected_sb}, uq={up_q_len}/{expected_q}, usb={up_sb_len}/{expected_sb}, out={out_len}/{expected_out})"
        )));
    }
    Ok(())
}

/// Validate indexed quantized MoE down-projection + weighted reduction buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on shape mismatches or overflow.
#[allow(clippy::too_many_arguments)]
pub fn validate_moe_down_reduce_indexed_shapes(
    is_q8: bool,
    mlp_in_len: usize,
    indices_len: usize,
    weights_len: usize,
    down_q_len: usize,
    down_sb_len: usize,
    out_len: usize,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (gs, wpu, label) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, "q8_moe_down_reduce")
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, "q4_moe_down_reduce")
    };
    let (expected_idx, expected_q, expected_sb) =
        validate_moe_common(gs, wpu, m, num_experts, top_k, n, k, label)?;
    if expected_idx == 0 {
        return Ok(());
    }
    let expected_mlp = expected_idx
        .checked_mul(k)
        .ok_or_else(|| cfg_err(format!("{label} m * top_k * k overflows usize")))?;
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| cfg_err(format!("{label} m * n overflows usize")))?;
    if mlp_in_len != expected_mlp
        || indices_len != expected_idx
        || weights_len != expected_idx
        || down_q_len != expected_q
        || down_sb_len != expected_sb
        || out_len != expected_out
    {
        return Err(cfg_err(format!(
            "{label} shape mismatch: m={m} E={num_experts} top_k={top_k} n={n} k={k} (mlp={mlp_in_len}/{expected_mlp}, idx={indices_len}/{expected_idx}, w={weights_len}/{expected_idx}, dq={down_q_len}/{expected_q}, dsb={down_sb_len}/{expected_sb}, out={out_len}/{expected_out})"
        )));
    }
    Ok(())
}

/// Validate head-masked quantized matmul buffer lengths and head alignment.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on shape mismatches, unaligned
/// head dimensions, or overflow.
#[allow(clippy::too_many_arguments)]
pub fn validate_head_masked_quant_matmul_shapes(
    is_q8: bool,
    a_len: usize,
    q_len: usize,
    sb_len: usize,
    head_weights_len: usize,
    out_len: usize,
    m: usize,
    n: usize,
    k: usize,
    n_heads: usize,
    d_head: usize,
    mask_output_heads: bool,
) -> Result<()> {
    let (gs, wpu, label) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, "q8_matmul_head_masked")
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, "q4_matmul_head_masked")
    };
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if !k.is_multiple_of(gs) {
        return Err(cfg_err(format!(
            "{label} k ({k}) must be a multiple of {gs}"
        )));
    }
    let q_dim = n_heads
        .checked_mul(d_head)
        .ok_or_else(|| cfg_err(format!("{label} n_heads * d_head overflows usize")))?;
    if n_heads == 0 || d_head == 0 {
        return Err(cfg_err(format!(
            "{label} requires positive n_heads and d_head"
        )));
    }
    if mask_output_heads {
        if n != q_dim {
            return Err(cfg_err(format!(
                "{label} mask_output_heads=true requires n ({n}) == n_heads * d_head ({q_dim})"
            )));
        }
    } else {
        if k != q_dim {
            return Err(cfg_err(format!(
                "{label} mask_output_heads=false requires k ({k}) == n_heads * d_head ({q_dim})"
            )));
        }
        if !d_head.is_multiple_of(gs) {
            return Err(cfg_err(format!(
                "{label} mask_output_heads=false requires d_head ({d_head}) to be a multiple of {gs}"
            )));
        }
    }
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| cfg_err(format!("{label} m * k overflows usize")))?;
    let expected_q = n
        .checked_mul(k / wpu)
        .ok_or_else(|| cfg_err(format!("{label} q_weights overflows usize")))?;
    let expected_sb = n
        .checked_mul(k / gs)
        .ok_or_else(|| cfg_err(format!("{label} scales_biases overflows usize")))?;
    let expected_hw = m
        .checked_mul(n_heads)
        .ok_or_else(|| cfg_err(format!("{label} head_weights overflows usize")))?;
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| cfg_err(format!("{label} m * n overflows usize")))?;
    if a_len != expected_a
        || q_len != expected_q
        || sb_len != expected_sb
        || head_weights_len != expected_hw
        || out_len != expected_out
    {
        return Err(cfg_err(format!(
            "{label} shape mismatch: m={m} n={n} k={k} heads={n_heads} d_head={d_head} (a={a_len}/{expected_a}, q={q_len}/{expected_q}, sb={sb_len}/{expected_sb}, hw={head_weights_len}/{expected_hw}, out={out_len}/{expected_out})"
        )));
    }
    Ok(())
}
