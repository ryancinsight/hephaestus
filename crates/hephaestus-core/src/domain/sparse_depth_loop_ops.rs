//! Device-neutral contracts for zero-D2H SparseMoL halting, SparseMoD depth
//! routing, row gather/scatter compaction, and indirectly-dispatched row-indexed
//! Flash-Decode and quantized matmul/MoE kernels.

use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};
use crate::domain::llm_ops::{
    Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32,
};
use crate::domain::sparse_routing_ops::{
    HeadMaskedFlashDecodeConfig, validate_head_masked_flash_decode_config,
};
use eunomia::Pod;

/// Configuration for [`SparseDepthLoopOps::mol_halt_step_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MolHaltStepConfig {
    /// Maximum number of token/sequence rows (`M`).
    pub rows: usize,
    /// Hidden width (`D`).
    pub hidden: usize,
    /// `true` on the final recurrent loop (`r + 1 == num_loops`), forcing all remaining
    /// mass into `mol_weighted` and clearing `active_mask`.
    pub is_last_loop: bool,
    /// `true` for hard early-exit halting (`cum_halt >= exit_threshold`); `false` for
    /// soft PonderNet-style weighted accumulation.
    pub hard_exit: bool,
    /// `true` when `r + 1 >= min_loops` (hard exit is allowed to fire).
    pub allow_exit: bool,
    /// `true` on loop `0` so `mol_weighted` is overwritten instead of accumulated.
    pub is_first_accum: bool,
    /// Cumulative halting probability threshold for hard early exit in `(0.0, 1.0]`.
    pub exit_threshold: f32,
    /// RMSNorm epsilon when `has_pre_norm` is `true` (and guard inside `ln(rms + eps)`).
    pub norm_eps: f32,
    /// Apply RMSNorm with `pre_norm_weight` (`[hidden]`) before projecting `gate_w`.
    pub has_pre_norm: bool,
    /// Learnable weight multiplying `ln(rms(h) + norm_eps)` added to the gate logit.
    pub norm_feature_weight: f32,
}

/// Configuration for [`SparseDepthLoopOps::mod_route_tokens_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModRouteConfig {
    /// Batch dimension (`B`).
    pub batch: usize,
    /// Tokens per sequence (`S`). Total rows `M = batch * seq_len`.
    pub seq_len: usize,
    /// Hidden width (`D`).
    pub hidden: usize,
    /// Per-sequence top-`C` capacity (`1 <= capacity <= seq_len`) used when
    /// `use_threshold == false` (prefill). Ignored for filtering when `use_threshold == true`.
    pub capacity: usize,
    /// Sigmoid probability threshold used when `use_threshold == true` (causal decode).
    pub threshold: f32,
    /// `false` for deterministic per-batch top-`C` prefill routing; `true` for causal
    /// threshold filtering (`p >= threshold`).
    pub use_threshold: bool,
    /// When `true`, skip rows where `parent_active_mask[row] == 0` (e.g., halted MoL rows).
    pub has_parent_active: bool,
    /// RMSNorm epsilon (`>= 0.0`, finite).
    pub norm_eps: f32,
    /// Apply RMSNorm with `pre_norm_weight` (`[hidden]`) before projecting `router_w`.
    pub has_pre_norm: bool,
    /// Learnable weight multiplying `ln(rms(x) + norm_eps)` added to the router logit.
    pub norm_feature_weight: f32,
}

/// Device-neutral zero-D2H SparseMoL halting, SparseMoD token routing, and
/// indirect row gather/scatter compaction seam.
pub trait SparseDepthLoopOps<D: ComputeDevice, T: Pod> {
    /// Evaluate one Mixture-of-Loops halting step on device, updating `(remain, cum_halt,
    /// active_mask, mol_weighted)` in-place and compacting surviving row indices into
    /// `out_active_rows[0..n_active]` and `out_active_count = [n_active, 1, 1, 0]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes, params, or aliasing.
    #[allow(clippy::too_many_arguments)]
    fn mol_halt_step_into(
        &self,
        device: &D,
        h_in: &D::Buffer<T>,
        pre_norm_weight: &D::Buffer<T>,
        gate_w: &D::Buffer<f32>,
        gate_b: f32,
        remain: &D::Buffer<f32>,
        cum_halt: &D::Buffer<f32>,
        active_mask: &D::Buffer<u32>,
        mol_weighted: &D::Buffer<T>,
        out_active_rows: &D::Buffer<u32>,
        out_active_count: &D::Buffer<u32>,
        cfg: MolHaltStepConfig,
    ) -> Result<()>;

    /// Route tokens for one Mixture-of-Depths block on device, writing compacted
    /// `out_selected_rows[0..n_active]`, `out_selected_weights[0..n_active]`, and
    /// `out_active_count = [n_active, 1, 1, 0]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes, params, or aliasing.
    #[allow(clippy::too_many_arguments)]
    fn mod_route_tokens_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        pre_norm_weight: &D::Buffer<T>,
        router_w: &D::Buffer<f32>,
        router_b: f32,
        parent_active_mask: &D::Buffer<u32>,
        out_selected_rows: &D::Buffer<u32>,
        out_selected_weights: &D::Buffer<f32>,
        out_active_count: &D::Buffer<u32>,
        cfg: ModRouteConfig,
    ) -> Result<()>;

    /// Compact `row_ids[0..active_count[0]]` from `src` (`[max_rows, hidden]`) into
    /// `dst` (`[max_rows, hidden]`) via indirect GPU dispatch (zero work when `active_count[0] == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on shape/aliasing errors.
    #[allow(clippy::too_many_arguments)]
    fn gather_rows_into(
        &self,
        device: &D,
        src: &D::Buffer<T>,
        row_ids: &D::Buffer<u32>,
        active_count: &D::Buffer<u32>,
        dst: &D::Buffer<T>,
        max_rows: usize,
        hidden: usize,
    ) -> Result<()>;

    /// Scatter-add `row_weights[i] * src_delta[i]` into `dst[row_ids[i]]` for
    /// `i < active_count[0]` via indirect GPU dispatch (zero work when `active_count[0] == 0`).
    ///
    /// Callers must ensure `row_ids[0..min(active_count[0], max_rows)]` contains unique indices
    /// (guaranteed by `mol_halt_step_into` and `mod_route_tokens_into`); duplicate destination
    /// rows race on parallel GPU execution.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on shape/aliasing errors.
    #[allow(clippy::too_many_arguments)]
    fn scatter_add_weighted_rows_into(
        &self,
        device: &D,
        src_delta: &D::Buffer<T>,
        row_ids: &D::Buffer<u32>,
        row_weights: &D::Buffer<f32>,
        active_count: &D::Buffer<u32>,
        dst: &D::Buffer<T>,
        max_rows: usize,
        hidden: usize,
    ) -> Result<()>;

    /// Initialize MoL halting state buffers (`remain = 1.0`, `cum_halt = 0.0`,
    /// `active_mask = 1`, `active_rows = 0..batch`, `active_count = [batch, 1, 1, 0]`)
    /// directly on device with zero host allocations or mid-step readbacks.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on shape/aliasing errors or
    /// [`HephaestusError::Unsupported`] if the backend does not override this method.
    #[allow(clippy::too_many_arguments)]
    fn init_mol_state_into(
        &self,
        _device: &D,
        _remain: &D::Buffer<f32>,
        _cum_halt: &D::Buffer<f32>,
        _active_mask: &D::Buffer<u32>,
        _active_rows: &D::Buffer<u32>,
        _active_count: &D::Buffer<u32>,
        _batch: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement init_mol_state_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Scatter-add `(row_weights[i] * scale) * src_delta[i]` into `dst[row_ids[i]]`
    /// for `i < active_count[0]`, fusing a constant residual multiplier (`scale`).
    ///
    /// Callers must ensure `row_ids[0..min(active_count[0], max_rows)]` contains unique indices.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on non-finite `scale`, shape, or
    /// aliasing errors; returns [`HephaestusError::Unsupported`] if the backend does not
    /// override this method.
    #[allow(clippy::too_many_arguments)]
    fn scatter_add_weighted_scaled_rows_into(
        &self,
        device: &D,
        src_delta: &D::Buffer<T>,
        row_ids: &D::Buffer<u32>,
        row_weights: &D::Buffer<f32>,
        active_count: &D::Buffer<u32>,
        dst: &D::Buffer<T>,
        max_rows: usize,
        hidden: usize,
        scale: f32,
    ) -> Result<()> {
        if !scale.is_finite() {
            return Err(cfg_err(format!(
                "scatter_add_weighted_scaled_rows_into scale must be finite, got {scale}"
            )));
        }
        if (scale - 1.0).abs() == 0.0 {
            return self.scatter_add_weighted_rows_into(
                device,
                src_delta,
                row_ids,
                row_weights,
                active_count,
                dst,
                max_rows,
                hidden,
            );
        }
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement scatter_add_weighted_scaled_rows_into for scale={scale}",
                core::any::type_name::<Self>()
            ),
        })
    }
}

/// Companion seam for indirectly-dispatched row-indexed Flash-Decode and quantized
/// `Q4Group64`/`Q8Group64` matmul/SwiGLU/MoE kernels driven by an on-device `active_count`
/// buffer (`[n_active, 1, 1, 0]`).
///
/// When `active_count[0] == 0`, GPU implementations dispatch zero workgroups and read
/// zero weight/KV bytes.
pub trait RowIndexedDecodeOps<D: ComputeDevice, T: Pod> {
    /// Indirectly-dispatched single-query-per-row Flash-Decode reading KV caches at
    /// `row_ids[i]` for `i in 0..active_count[0]`. When `head_masked` is `true`, skips
    /// KV heads where `head_weights[i * n_q + q_head] == 0.0`, scales active heads by
    /// `head_weights[i * n_q + q_head]` in-register (matching `flash_decode_head_masked_into`),
    /// and applies `hm_cfg`'s head-tiered routed KV window. When `head_masked` is `false`,
    /// `head_weights` is ignored (effective scale `1.0`).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or params.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_row_indexed_into(
        &self,
        device: &D,
        q: &D::Buffer<T>,
        k_cache: &D::Buffer<T>,
        v_cache: &D::Buffer<T>,
        head_weights: &D::Buffer<T>,
        row_ids: &D::Buffer<u32>,
        active_count: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        max_rows: usize,
        hm_cfg: HeadMaskedFlashDecodeConfig,
        head_masked: bool,
    ) -> Result<()>;

    /// Indirectly-dispatched quantized matmul over rows `0..active_count[0]`
    /// (`out[i, n] = sum_k a[i, k] * dequant(w[n, k])`).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
    #[allow(clippy::too_many_arguments)]
    fn quant_matmul_active_rows_into(
        &self,
        device: &D,
        a: &D::Buffer<T>,
        q_weights: &D::Buffer<u32>,
        scales_biases: &D::Buffer<u32>,
        active_count: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        max_rows: usize,
        n: usize,
        k: usize,
        is_q8: bool,
    ) -> Result<()>;

    /// Indirectly-dispatched head-masked quantized matmul over rows `0..active_count[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
    #[allow(clippy::too_many_arguments)]
    fn quant_matmul_head_masked_active_rows_into(
        &self,
        device: &D,
        a: &D::Buffer<T>,
        q_weights: &D::Buffer<u32>,
        scales_biases: &D::Buffer<u32>,
        head_weights: &D::Buffer<T>,
        active_count: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        max_rows: usize,
        n: usize,
        k: usize,
        n_heads: usize,
        d_head: usize,
        mask_output_heads: bool,
        is_q8: bool,
    ) -> Result<()>;

    /// Indirectly-dispatched fused quantized SwiGLU `silu(a @ Wg^T) * (a @ Wu^T)`
    /// over rows `0..active_count[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
    #[allow(clippy::too_many_arguments)]
    fn quant_gate_up_swiglu_active_rows_into(
        &self,
        device: &D,
        a: &D::Buffer<T>,
        gate_q: &D::Buffer<u32>,
        gate_sb: &D::Buffer<u32>,
        up_q: &D::Buffer<u32>,
        up_sb: &D::Buffer<u32>,
        active_count: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        max_rows: usize,
        inter: usize,
        hidden: usize,
        is_q8: bool,
    ) -> Result<()>;

    /// Indirectly-dispatched indexed quantized MoE gate+up+SwiGLU over rows `0..active_count[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
    #[allow(clippy::too_many_arguments)]
    fn quant_moe_gate_up_swiglu_active_rows_into(
        &self,
        device: &D,
        a: &D::Buffer<T>,
        expert_indices: &D::Buffer<u32>,
        gate_q: &D::Buffer<u32>,
        gate_sb: &D::Buffer<u32>,
        up_q: &D::Buffer<u32>,
        up_sb: &D::Buffer<u32>,
        active_count: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        max_rows: usize,
        num_experts: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
        is_q8: bool,
    ) -> Result<()>;

    /// Indirectly-dispatched indexed quantized MoE down-projection + weighted reduction
    /// over rows `0..active_count[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
    #[allow(clippy::too_many_arguments)]
    fn quant_moe_down_reduce_active_rows_into(
        &self,
        device: &D,
        mlp_in: &D::Buffer<T>,
        expert_indices: &D::Buffer<u32>,
        expert_weights: &D::Buffer<f32>,
        down_q: &D::Buffer<u32>,
        down_sb: &D::Buffer<u32>,
        active_count: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        max_rows: usize,
        num_experts: usize,
        top_k: usize,
        hidden: usize,
        inter: usize,
        accumulate: bool,
        is_q8: bool,
    ) -> Result<()>;
}

fn cfg_err(message: impl Into<String>) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: message.into(),
    }
}

/// Validate [`SparseDepthLoopOps::mol_halt_step_into`] shapes and parameters.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid parameters or lengths.
#[allow(clippy::too_many_arguments)]
pub fn validate_mol_halt_step(
    h_len: usize,
    pre_norm_len: usize,
    gate_w_len: usize,
    remain_len: usize,
    cum_halt_len: usize,
    active_mask_len: usize,
    weighted_len: usize,
    active_rows_len: usize,
    active_count_len: usize,
    gate_b: f32,
    cfg: MolHaltStepConfig,
) -> Result<()> {
    if !cfg.norm_eps.is_finite() || cfg.norm_eps < 0.0 {
        return Err(cfg_err(format!(
            "mol_halt_step norm_eps invalid: {}",
            cfg.norm_eps
        )));
    }
    if cfg.norm_feature_weight != 0.0 && cfg.norm_eps <= 0.0 {
        return Err(cfg_err(
            "mol_halt_step norm_eps must be > 0 when norm_feature_weight != 0",
        ));
    }
    if !cfg.exit_threshold.is_finite() || cfg.exit_threshold <= 0.0 || cfg.exit_threshold > 1.0 {
        return Err(cfg_err(format!(
            "mol_halt_step exit_threshold must be in (0, 1], got {}",
            cfg.exit_threshold
        )));
    }
    if !gate_b.is_finite() || !cfg.norm_feature_weight.is_finite() {
        return Err(cfg_err(
            "mol_halt_step gate_b and norm_feature_weight must be finite",
        ));
    }
    if active_count_len < 4 {
        return Err(cfg_err(
            "mol_halt_step out_active_count length must be >= 4",
        ));
    }
    if cfg.rows == 0 {
        return Ok(());
    }
    if cfg.hidden == 0 {
        return Err(cfg_err("mol_halt_step hidden must be > 0 when rows > 0"));
    }
    let hd = cfg
        .rows
        .checked_mul(cfg.hidden)
        .ok_or_else(|| cfg_err("mol_halt_step rows * hidden overflows usize"))?;
    if h_len != hd || weighted_len != hd {
        return Err(cfg_err(format!(
            "mol_halt_step h/weighted length mismatch: expected {hd}, got h={h_len} weighted={weighted_len}"
        )));
    }
    if cfg.has_pre_norm && pre_norm_len != cfg.hidden {
        return Err(cfg_err(format!(
            "mol_halt_step pre_norm length mismatch: expected {}, got {pre_norm_len}",
            cfg.hidden
        )));
    }
    if !cfg.has_pre_norm && pre_norm_len < 1 {
        return Err(cfg_err(
            "mol_halt_step dummy pre_norm buffer must have len >= 1",
        ));
    }
    if gate_w_len != cfg.hidden {
        return Err(cfg_err(format!(
            "mol_halt_step gate_w length mismatch: expected {}, got {gate_w_len}",
            cfg.hidden
        )));
    }
    if remain_len != cfg.rows
        || cum_halt_len != cfg.rows
        || active_mask_len != cfg.rows
        || active_rows_len != cfg.rows
    {
        return Err(cfg_err(format!(
            "mol_halt_step row-state length mismatch: expected {}",
            cfg.rows
        )));
    }
    Ok(())
}

/// Validate [`SparseDepthLoopOps::mod_route_tokens_into`] shapes and parameters.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid parameters or lengths.
#[allow(clippy::too_many_arguments)]
pub fn validate_mod_route_tokens(
    x_len: usize,
    pre_norm_len: usize,
    router_w_len: usize,
    parent_mask_len: usize,
    out_rows_len: usize,
    out_weights_len: usize,
    out_count_len: usize,
    router_b: f32,
    cfg: ModRouteConfig,
) -> Result<()> {
    if !cfg.norm_eps.is_finite() || cfg.norm_eps < 0.0 {
        return Err(cfg_err(format!(
            "mod_route norm_eps invalid: {}",
            cfg.norm_eps
        )));
    }
    if cfg.norm_feature_weight != 0.0 && cfg.norm_eps <= 0.0 {
        return Err(cfg_err(
            "mod_route norm_eps must be > 0 when norm_feature_weight != 0",
        ));
    }
    if !router_b.is_finite() || !cfg.norm_feature_weight.is_finite() || !cfg.threshold.is_finite() {
        return Err(cfg_err("mod_route scalar params must be finite"));
    }
    if out_count_len < 4 {
        return Err(cfg_err("mod_route out_active_count length must be >= 4"));
    }
    let rows = cfg
        .batch
        .checked_mul(cfg.seq_len)
        .ok_or_else(|| cfg_err("mod_route batch * seq_len overflows usize"))?;
    if rows == 0 {
        return Ok(());
    }
    if cfg.hidden == 0 {
        return Err(cfg_err("mod_route hidden must be > 0 when rows > 0"));
    }
    if !cfg.use_threshold && (cfg.capacity == 0 || cfg.capacity > cfg.seq_len) {
        return Err(cfg_err(format!(
            "mod_route capacity ({}) must be in 1..={}",
            cfg.capacity, cfg.seq_len
        )));
    }
    let hd = rows
        .checked_mul(cfg.hidden)
        .ok_or_else(|| cfg_err("mod_route rows * hidden overflows usize"))?;
    if x_len != hd || router_w_len != cfg.hidden {
        return Err(cfg_err("mod_route x or router_w length mismatch"));
    }
    if cfg.has_pre_norm && pre_norm_len != cfg.hidden {
        return Err(cfg_err("mod_route pre_norm length mismatch"));
    }
    if !cfg.has_pre_norm && pre_norm_len < 1 {
        return Err(cfg_err(
            "mod_route dummy pre_norm buffer must have len >= 1",
        ));
    }
    if cfg.has_parent_active && parent_mask_len < rows {
        return Err(cfg_err("mod_route parent_active_mask too short"));
    }
    if !cfg.has_parent_active && parent_mask_len < 1 {
        return Err(cfg_err(
            "mod_route dummy parent_active_mask must have len >= 1",
        ));
    }
    let max_out = if cfg.use_threshold {
        rows
    } else {
        cfg.batch
            .checked_mul(cfg.capacity)
            .ok_or_else(|| cfg_err("mod_route batch*capacity overflow"))?
    };
    if out_rows_len < max_out || out_weights_len < max_out {
        return Err(cfg_err(format!(
            "mod_route output buffer too short: need {max_out}, got rows={out_rows_len} w={out_weights_len}"
        )));
    }
    Ok(())
}

/// Validate [`SparseDepthLoopOps::gather_rows_into`] and scatter lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
#[allow(clippy::too_many_arguments)]
pub fn validate_gather_scatter_rows(
    src_len: usize,
    row_ids_len: usize,
    weights_len: Option<usize>,
    active_count_len: usize,
    dst_len: usize,
    max_rows: usize,
    hidden: usize,
    label: &str,
) -> Result<()> {
    if active_count_len < 4 {
        return Err(cfg_err(format!("{label} active_count length must be >= 4")));
    }
    if max_rows == 0 || hidden == 0 {
        return Ok(());
    }
    let hd = max_rows
        .checked_mul(hidden)
        .ok_or_else(|| cfg_err(format!("{label} max_rows * hidden overflows usize")))?;
    if src_len < hd || dst_len < hd || row_ids_len < max_rows {
        return Err(cfg_err(format!(
            "{label} buffer too short: max_rows={max_rows}, hidden={hidden}"
        )));
    }
    if let Some(wl) = weights_len
        && wl < max_rows
    {
        return Err(cfg_err(format!(
            "{label} row_weights too short: {wl} < {max_rows}"
        )));
    }
    Ok(())
}

/// Validate [`RowIndexedDecodeOps::flash_decode_row_indexed_into`].
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or params.
#[allow(clippy::too_many_arguments)]
pub fn validate_flash_decode_row_indexed(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    hw_len: usize,
    row_ids_len: usize,
    active_count_len: usize,
    out_len: usize,
    max_rows: usize,
    hm_cfg: HeadMaskedFlashDecodeConfig,
    head_masked: bool,
) -> Result<()> {
    if active_count_len < 4 {
        return Err(cfg_err(
            "flash_decode_row_indexed active_count length must be >= 4",
        ));
    }
    if max_rows == 0 {
        return Ok(());
    }
    if max_rows > hm_cfg.base.batch {
        return Err(cfg_err(format!(
            "flash_decode_row_indexed max_rows ({max_rows}) > base.batch ({})",
            hm_cfg.base.batch
        )));
    }
    if row_ids_len < max_rows {
        return Err(cfg_err("flash_decode_row_indexed row_ids too short"));
    }
    let q_need = max_rows
        .checked_mul(hm_cfg.base.n_q)
        .and_then(|v| v.checked_mul(hm_cfg.base.d_head))
        .ok_or_else(|| cfg_err("flash_decode_row_indexed q overflow"))?;
    let hw_need = if head_masked {
        max_rows
            .checked_mul(hm_cfg.base.n_q)
            .ok_or_else(|| cfg_err("flash_decode_row_indexed hw overflow"))?
    } else {
        1
    };
    if q_len < q_need || out_len < q_need || hw_len < hw_need {
        return Err(cfg_err(
            "flash_decode_row_indexed q/out/hw buffer too short",
        ));
    }
    // Validate KV cache geometry against full `base.batch`.
    let full_q = hm_cfg
        .base
        .batch
        .checked_mul(hm_cfg.base.n_q)
        .and_then(|v| v.checked_mul(hm_cfg.base.d_head))
        .ok_or_else(|| cfg_err("flash_decode_row_indexed full_q overflow"))?;
    let full_hw = hm_cfg
        .base
        .batch
        .checked_mul(hm_cfg.base.n_q)
        .ok_or_else(|| cfg_err("flash_decode_row_indexed full_hw overflow"))?;
    validate_head_masked_flash_decode_config(full_q, k_len, v_len, full_hw, full_q, hm_cfg)
}

/// Re-exported shape validators for quantized active-row dispatches.
#[allow(clippy::too_many_arguments)]
pub fn validate_quant_matmul_active_rows(
    a_len: usize,
    q_len: usize,
    sb_len: usize,
    out_len: usize,
    active_count_len: usize,
    max_rows: usize,
    n: usize,
    k: usize,
    is_q8: bool,
) -> Result<()> {
    let (gs, wpu, label) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, "q8_matmul_active_rows")
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, "q4_matmul_active_rows")
    };
    if active_count_len < 4 {
        return Err(cfg_err(format!("{label} active_count length must be >= 4")));
    }
    if max_rows == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if !k.is_multiple_of(gs) {
        return Err(cfg_err(format!("{label} k ({k}) must be multiple of {gs}")));
    }
    let exp_a = max_rows.checked_mul(k).ok_or_else(|| cfg_err("overflow"))?;
    let exp_q = n.checked_mul(k / wpu).ok_or_else(|| cfg_err("overflow"))?;
    let exp_sb = n.checked_mul(k / gs).ok_or_else(|| cfg_err("overflow"))?;
    let exp_out = max_rows.checked_mul(n).ok_or_else(|| cfg_err("overflow"))?;
    if a_len != exp_a || q_len != exp_q || sb_len != exp_sb || out_len != exp_out {
        return Err(cfg_err(format!("{label} shape mismatch")));
    }
    Ok(())
}

/// Validate [`RowIndexedDecodeOps::quant_gate_up_swiglu_active_rows_into`].
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes.
#[allow(clippy::too_many_arguments)]
pub fn validate_quant_gate_up_active_rows(
    a_len: usize,
    gate_q_len: usize,
    gate_sb_len: usize,
    up_q_len: usize,
    up_sb_len: usize,
    out_len: usize,
    active_count_len: usize,
    max_rows: usize,
    inter: usize,
    hidden: usize,
    is_q8: bool,
) -> Result<()> {
    validate_quant_matmul_active_rows(
        a_len,
        gate_q_len,
        gate_sb_len,
        out_len,
        active_count_len,
        max_rows,
        inter,
        hidden,
        is_q8,
    )?;
    if max_rows == 0 || inter == 0 || hidden == 0 {
        return Ok(());
    }
    let (gs, wpu, label) = if is_q8 {
        (Q8_GROUP_SIZE, Q8_WEIGHTS_PER_U32, "q8_gate_up_active_rows")
    } else {
        (Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, "q4_gate_up_active_rows")
    };
    let exp_q = inter
        .checked_mul(hidden / wpu)
        .ok_or_else(|| cfg_err("overflow"))?;
    let exp_sb = inter
        .checked_mul(hidden / gs)
        .ok_or_else(|| cfg_err("overflow"))?;
    if up_q_len != exp_q || up_sb_len != exp_sb {
        return Err(cfg_err(format!("{label} up weight shape mismatch")));
    }
    Ok(())
}

/// Re-export helper checking head-masked quantized active-row shapes.
pub use crate::domain::sparse_routing_ops::validate_head_masked_quant_matmul_shapes as validate_quant_head_masked_active_rows;
/// Re-export helper checking indexed MoE down-reduce active-row shapes.
pub use crate::domain::sparse_routing_ops::validate_moe_down_reduce_indexed_shapes as validate_moe_down_active_rows;
/// Re-export helper checking indexed MoE gate+up+SwiGLU active-row shapes.
pub use crate::domain::sparse_routing_ops::validate_moe_gate_up_swiglu_indexed_shapes as validate_moe_gate_up_active_rows;
