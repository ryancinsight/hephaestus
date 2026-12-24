//! Device-neutral fused LLM kernel seams: RMS normalization, NeoX
//! half-rotated rotary positional embeddings (RoPE), and SwiGLU.
//!
//! All three seams accept `f32` and `eunomia::F16` on GPU backends with `f32`
//! internal accumulation and math so precision matches host references without
//! `f16` overflow.

use eunomia::Pod;

use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};

/// Device-neutral fused RMS normalization seam.
///
/// Computes `out[r, d] = x[r, d] * rsqrt(mean(x[r, :]^2) + eps) * weight[d]`
/// for every row `r in 0..rows` and column `d in 0..hidden`.
pub trait RmsNormOps<D: ComputeDevice, T: Pod> {
    /// Normalize rows of `x` (`[rows, hidden]`) using `weight` (`[hidden]`)
    /// into `out` (`[rows, hidden]`). In-place execution (`x` aliasing `out`)
    /// is supported.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when buffer lengths
    /// disagree with `(rows, hidden)` or when `eps` is negative or non-finite,
    /// or a backend dispatch error on submission failure.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        weight: &D::Buffer<T>,
        out: &D::Buffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()>;

    /// Normalize `rows` contiguous rows of `x` starting at element offset
    /// `x_offset` using `weight` (`[hidden]`) into `out` (`[rows, hidden]`).
    ///
    /// Useful for normalizing a row sliced directly out of an embedding table
    /// without an intermediate copy.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `x_offset` plus
    /// `rows * hidden` exceeds `x.len()`, when `weight`/`out` lengths disagree,
    /// or when `eps` is negative or non-finite. Backends that do not override
    /// this method delegate `x_offset == 0` to [`Self::rms_norm_into`] and
    /// return [`HephaestusError::Unsupported`] for `x_offset > 0`.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_offset_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        x_offset: usize,
        weight: &D::Buffer<T>,
        out: &D::Buffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        if x_offset == 0 {
            return self.rms_norm_into(device, x, weight, out, rows, hidden, eps);
        }
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement rms_norm_offset_into for non-zero x_offset={x_offset}",
                core::any::type_name::<Self>()
            ),
        })
    }
}

/// Configuration for single-token fused Split-K Flash-Decoding with native GQA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashDecodeConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Number of query heads `n_q` (must be a positive multiple of `n_kv`).
    pub n_q: usize,
    /// Number of key/value heads `n_kv` for grouped-query attention.
    pub n_kv: usize,
    /// Head dimension `d_head` (`<= 256`; typical values 64 or 128).
    pub d_head: usize,
    /// Allocated stride along the sequence axis in `k` and `v` (`[B, n_kv, kv_stride, d_head]`).
    pub kv_stride: usize,
    /// Number of valid cached tokens per `(batch, kv_head)` (`<= kv_stride`).
    pub kv_len: usize,
    /// Softmax attention scale (typically `1.0 / sqrt(d_head)`).
    pub scale: f32,
    /// Optional sliding window retaining only the most recent `w` tokens.
    ///
    /// Combined with [`Self::num_sink_tokens`], visible tokens are the disjoint
    /// union `[0..min(num_sink_tokens, len)] ∪ [len.saturating_sub(w)..len]`.
    pub window_size: Option<usize>,
    /// Number of leading attention sink tokens always kept visible.
    pub num_sink_tokens: usize,
}

/// Configuration for GPU Quest sparse KV-block selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuestSelectConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Number of query heads `n_q` (must be a positive multiple of `n_kv`).
    pub n_q: usize,
    /// Number of key/value heads `n_kv`.
    pub n_kv: usize,
    /// Head dimension `d_head` (`<= 256`).
    pub d_head: usize,
    /// Total number of logical KV blocks per `(batch, kv_head)`.
    pub num_blocks: usize,
    /// Maximum number of non-pinned middle blocks to select.
    pub top_k_blocks: usize,
    /// Number of leading sink blocks always retained.
    pub num_sink_blocks: usize,
    /// Number of trailing recent blocks always retained.
    pub num_recent_blocks: usize,
    /// When `true`, select blocks independently for each `(batch, kv_head)`.
    /// When `false`, sum per-KV-head block scores across all `batch * n_kv`
    /// heads and replicate the winning sorted block indices to every row.
    pub per_kv_head: bool,
}

impl QuestSelectConfig {
    /// Total number of block indices written per `(batch, kv_head)` row:
    /// `sink_end + top_k_blocks.min(recent_start - sink_end) + (num_blocks - recent_start)`.
    #[must_use]
    pub fn blocks_per_head(&self) -> usize {
        let sink_end = self.num_sink_blocks.min(self.num_blocks);
        let recent_start = self
            .num_blocks
            .saturating_sub(self.num_recent_blocks)
            .max(sink_end);
        let middle_avail = recent_start - sink_end;
        sink_end + self.top_k_blocks.min(middle_avail) + (self.num_blocks - recent_start)
    }
}

/// Device-neutral fused Split-K Flash-Decoding seam with native GQA.
///
/// Supports contiguous caches (full, sliding-window, and sink+window) via
/// [`Self::flash_decode_into`] and block-table sparse/paged caches via
/// [`Self::flash_decode_paged_into`]. Implementations accept `f32` and
/// `eunomia::F16` with `f32` online-softmax accumulation and zero host
/// synchronization.
pub trait FlashAttentionDecodeOps<D: ComputeDevice, T: Pod> {
    /// Compute single-token decode attention over contiguous
    /// `[B, n_kv, kv_stride, d_head]` KV caches into `out` (`[B, n_q, d_head]`).
    ///
    /// `q` has layout `[B, n_q, d_head]`. When `cfg.kv_len == 0` or no tokens
    /// are visible under the sink/window policy, writes zeros to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when buffer lengths or
    /// config dimensions are invalid, or a backend error on dispatch failure.
    fn flash_decode_into(
        &self,
        device: &D,
        q: &D::Buffer<T>,
        k: &D::Buffer<T>,
        v: &D::Buffer<T>,
        out: &D::Buffer<T>,
        cfg: FlashDecodeConfig,
    ) -> Result<()>;

    /// Compute single-token decode attention over block-table sparse/paged KV
    /// caches.
    ///
    /// `k_blocks` and `v_blocks` hold `[B, n_kv, kv_stride, d_head]` physical
    /// token slots addressed in contiguous blocks of `block_size` tokens.
    /// `block_indices` holds `[B, n_kv, blocks_per_head]` physical block IDs
    /// (`u32`). The first `total_valid_tokens` logical tokens (from block 0
    /// onward) are visible before applying `cfg.window_size` and
    /// `cfg.num_sink_tokens`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when buffer lengths or
    /// config dimensions are invalid, or a backend error on dispatch failure.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_paged_into(
        &self,
        device: &D,
        q: &D::Buffer<T>,
        k_blocks: &D::Buffer<T>,
        v_blocks: &D::Buffer<T>,
        block_indices: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        cfg: FlashDecodeConfig,
        blocks_per_head: usize,
        block_size: usize,
        total_valid_tokens: usize,
    ) -> Result<()>;

    /// Compute single-token decode attention over two contiguous KV cache tiers:
    /// Tier 1 (`k1`, `v1`, layout `[B, n_kv, cfg.kv_stride, d_head]`, valid
    /// prefix `[0..cfg.kv_len)`) followed by Tier 2 (`k2`, `v2`, layout
    /// `[B, n_kv, kv2_stride, d_head]`, valid prefix `[0..kv2_len)`).
    ///
    /// `cfg.window_size` and `cfg.num_sink_tokens` are evaluated over the
    /// unified logical timeline `[0..cfg.kv_len + kv2_len)`.
    ///
    /// # Aliasing
    ///
    /// GPU backends (`wgpu`, `metal`) reject `out` aliasing any input buffer
    /// with [`HephaestusError::InvalidConfiguration`]. Snapshot fallbacks
    /// (`host`, `cuda`, `rocm`) copy inputs before writing `out`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes,
    /// overflow, or output aliasing; [`HephaestusError::Unsupported`] when a
    /// backend does not override this method.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_two_tier_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _k1: &D::Buffer<T>,
        _v1: &D::Buffer<T>,
        _k2: &D::Buffer<T>,
        _v2: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _cfg: FlashDecodeConfig,
        _kv2_stride: usize,
        _kv2_len: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_two_tier_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute single-token decode attention over a block-table paged Tier 1 KV
    /// cache (`k_blocks`, `v_blocks`, `block_indices`, logical length
    /// `total_paged_tokens`) followed by a contiguous Tier 2 tail KV cache
    /// (`k_tail`, `v_tail`, layout `[B, n_kv, tail_stride, d_head]`, valid
    /// prefix `tail_len`).
    ///
    /// `cfg.window_size` and `cfg.num_sink_tokens` are evaluated over the
    /// unified logical timeline `[0..total_paged_tokens + tail_len)`.
    ///
    /// # Aliasing
    ///
    /// GPU backends (`wgpu`, `metal`) reject `out` aliasing any input buffer
    /// (including `block_indices`) with
    /// [`HephaestusError::InvalidConfiguration`]. Snapshot fallbacks
    /// (`host`, `cuda`, `rocm`) copy inputs before writing `out`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes,
    /// overflow, or output aliasing; [`HephaestusError::Unsupported`] when a
    /// backend does not override this method.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_paged_two_tier_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _k_blocks: &D::Buffer<T>,
        _v_blocks: &D::Buffer<T>,
        _block_indices: &D::Buffer<u32>,
        _k_tail: &D::Buffer<T>,
        _v_tail: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _cfg: FlashDecodeConfig,
        _blocks_per_head: usize,
        _block_size: usize,
        _total_paged_tokens: usize,
        _tail_stride: usize,
        _tail_len: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_paged_two_tier_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Select top-`k` middle KV blocks under the Quest upper-bound score and
    /// write sorted block indices into `out_indices` (`[B, n_kv, blocks_per_head]`).
    ///
    /// For each `(b, kv_head, block)` and query head `q_head = kv_head * n_rep + r`:
    /// `rep_score = sum_d max(q[b, q_head, d] * k_min[b, kv_head, block, d],
    ///                        q[b, q_head, d] * k_max[b, kv_head, block, d])`.
    /// Per-head block score is `max_r rep_score` (propagating `NaN`). When
    /// `cfg.per_kv_head` is `false`, scores are summed across all `B * n_kv`
    /// heads and the resulting sorted index list is replicated to every row.
    ///
    /// Middle blocks `[sink_end..recent_start)` are ranked in strict descending
    /// score order with ascending block-index tie-breaking; `NaN` scores rank
    /// strictly below `-inf` and `-0.0` compares equal to `+0.0`. Each output
    /// row is emitted sorted ascending as
    /// `[0..sink_end) ++ sorted_middle ++ [recent_start..num_blocks)`.
    ///
    /// Accumulation uses `f32` on GPU backends (`wgpu`, `metal`) and `f64` on
    /// snapshot backends (`host`, `cuda`, `rocm`).
    ///
    /// # Aliasing
    ///
    /// GPU backends (`wgpu`, `metal`) reject `out_indices` aliasing `q`,
    /// `k_min`, or `k_max` with [`HephaestusError::InvalidConfiguration`].
    /// Snapshot fallbacks (`host`, `cuda`, `rocm`) compute all indices into a
    /// temporary host buffer before writing `out_indices`, so aliasing is
    /// allowed.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes,
    /// overflow, or unsupported output aliasing; [`HephaestusError::Unsupported`]
    /// when a backend does not override this method.
    fn quest_select_blocks_into(
        &self,
        device: &D,
        q: &D::Buffer<T>,
        k_min: &D::Buffer<T>,
        k_max: &D::Buffer<T>,
        out_indices: &D::Buffer<u32>,
        cfg: QuestSelectConfig,
    ) -> Result<()> {
        let _ = (device, q, k_min, k_max, out_indices, cfg);
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement quest_select_blocks_into",
                core::any::type_name::<Self>()
            ),
        })
    }
}

/// Device-neutral NeoX half-rotated rotary positional embedding seam.
///
/// For `[batch, heads, seq_len, head_dim]` with `half = head_dim / 2`, pairs
/// `(d, d + half)` at sequence position `pos = pos_offset + s` are rotated by
/// `(cos[pos, d], sin[pos, d])`.
pub trait RotaryEmbeddingOps<D: ComputeDevice, T: Pod> {
    /// Apply NeoX half-rotated RoPE to `x` (`[batch, heads, seq_len, head_dim]`)
    /// writing into `out` of the same shape. In-place execution (`x` aliasing
    /// `out`) is supported.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `head_dim` is odd
    /// or when buffer lengths disagree with the declared shape, or a backend
    /// dispatch error on submission failure.
    #[allow(clippy::too_many_arguments)]
    fn rope_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        cos: &D::Buffer<T>,
        sin: &D::Buffer<T>,
        out: &D::Buffer<T>,
        batch: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Result<()>;
}

/// Device-neutral fused SwiGLU activation seam.
///
/// Computes `out[i] = silu(gate[i]) * up[i]` for `i in 0..len`.
pub trait SwiGluOps<D: ComputeDevice, T: Pod> {
    /// Compute fused SwiGLU over `len` elements of `gate` and `up`, writing
    /// into `out`. In-place execution (`out` aliasing `gate` or `up`) is
    /// supported.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when any buffer length
    /// does not match `len`, or a backend dispatch error on submission failure.
    fn swiglu_into(
        &self,
        device: &D,
        gate: &D::Buffer<T>,
        up: &D::Buffer<T>,
        out: &D::Buffer<T>,
        len: usize,
    ) -> Result<()>;
}

/// Validate [`RmsNormOps::rms_norm_into`] buffer lengths and `eps`.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on shape overflow,
/// length mismatch, or invalid `eps`.
pub fn validate_rms_norm_shape(
    x_len: usize,
    weight_len: usize,
    out_len: usize,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("rms_norm eps must be finite and non-negative, got {eps}"),
        });
    }
    let expected =
        rows.checked_mul(hidden)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm rows * hidden overflows usize".to_string(),
            })?;
    if x_len != expected || out_len != expected || weight_len != hidden {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rms_norm shape mismatch: rows={rows}, hidden={hidden}, \
                 x_len={x_len}, weight_len={weight_len}, out_len={out_len}"
            ),
        });
    }
    Ok(())
}

/// Validate [`RotaryEmbeddingOps::rope_into`] buffer lengths and dimensions,
/// returning total `(b, h, s, d)` rotation pairs.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `head_dim` is odd,
/// sizes overflow, or any buffer length is incompatible.
#[allow(clippy::too_many_arguments)]
pub fn validate_rope_shape(
    x_len: usize,
    cos_len: usize,
    sin_len: usize,
    out_len: usize,
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<usize> {
    if !head_dim.is_multiple_of(2) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("rope head_dim must be even, got {head_dim}"),
        });
    }
    let half = head_dim / 2;
    let total_pairs = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .and_then(|v| v.checked_mul(half))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "rope tensor dimensions overflow usize".to_string(),
        })?;
    let expected_x =
        total_pairs
            .checked_mul(2)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rope element count overflows usize".to_string(),
            })?;
    if x_len != expected_x || out_len != expected_x {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rope x/out length mismatch: expected {expected_x}, got x={x_len}, out={out_len}"
            ),
        });
    }
    let min_table = pos_offset
        .checked_add(seq_len)
        .and_then(|end| end.checked_mul(half))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "rope cos/sin table extent overflows usize".to_string(),
        })?;
    if cos_len != sin_len || cos_len < min_table {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rope cos/sin length mismatch: require equal lengths >= {min_table}, \
                 got cos={cos_len}, sin={sin_len}"
            ),
        });
    }
    Ok(total_pairs)
}

/// Validate [`RmsNormOps::rms_norm_offset_into`] buffer lengths, offset, and `eps`.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on overflow, out-of-bounds
/// slice, length mismatch, or invalid `eps`.
#[allow(clippy::too_many_arguments)]
pub fn validate_rms_norm_offset_shape(
    x_len: usize,
    x_offset: usize,
    weight_len: usize,
    out_len: usize,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("rms_norm eps must be finite and non-negative, got {eps}"),
        });
    }
    let expected =
        rows.checked_mul(hidden)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm rows * hidden overflows usize".to_string(),
            })?;
    let end =
        x_offset
            .checked_add(expected)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm x_offset + rows * hidden overflows usize".to_string(),
            })?;
    if end > x_len || out_len != expected || weight_len != hidden {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rms_norm offset shape mismatch: rows={rows}, hidden={hidden}, \
                 x_offset={x_offset}, x_len={x_len}, weight_len={weight_len}, out_len={out_len}"
            ),
        });
    }
    Ok(())
}

fn validate_flash_decode_common(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    out_len: usize,
    cfg: FlashDecodeConfig,
) -> Result<()> {
    if !cfg.scale.is_finite() {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("flash_decode scale must be finite, got {}", cfg.scale),
        });
    }
    if cfg.batch == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    if cfg.n_q == 0 && cfg.n_kv == 0 {
        return Ok(());
    }
    if cfg.n_kv == 0 || cfg.n_q == 0 || !cfg.n_q.is_multiple_of(cfg.n_kv) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode requires positive n_q ({}) divisible by positive n_kv ({})",
                cfg.n_q, cfg.n_kv
            ),
        });
    }
    if cfg.d_head > 256 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("flash_decode d_head ({}) exceeds maximum 256", cfg.d_head),
        });
    }
    let expected_qo = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode q/out element count overflows usize".to_string(),
        })?;
    let expected_kv = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(cfg.kv_stride))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode k/v element count overflows usize".to_string(),
        })?;
    if q_len != expected_qo || out_len != expected_qo {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode q/out mismatch: expected {expected_qo}, got q={q_len}, out={out_len}"
            ),
        });
    }
    if k_len != expected_kv || v_len != expected_kv {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode k/v mismatch: expected {expected_kv}, got k={k_len}, v={v_len}"
            ),
        });
    }
    Ok(())
}

/// Validate [`FlashAttentionDecodeOps::flash_decode_into`] buffer lengths and config.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid head counts,
/// head dimension, non-finite scale, `kv_len > kv_stride`, or buffer mismatch.
pub fn validate_flash_decode_config(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    out_len: usize,
    cfg: FlashDecodeConfig,
) -> Result<()> {
    validate_flash_decode_common(q_len, k_len, v_len, out_len, cfg)?;
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    if cfg.kv_len > cfg.kv_stride {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode kv_len ({}) exceeds kv_stride ({})",
                cfg.kv_len, cfg.kv_stride
            ),
        });
    }
    Ok(())
}

/// Validate [`FlashAttentionDecodeOps::flash_decode_paged_into`] buffer lengths and config.
///
/// Uses `total_valid_tokens` (rather than `cfg.kv_len`) to bound the logical
/// prefix addressed through `block_indices`.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when any dimension,
/// block-table length, or `total_valid_tokens` bound is invalid.
#[allow(clippy::too_many_arguments)]
pub fn validate_flash_decode_paged_config(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    block_indices_len: usize,
    out_len: usize,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    total_valid_tokens: usize,
) -> Result<()> {
    validate_flash_decode_common(q_len, k_len, v_len, out_len, cfg)?;
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    if block_size == 0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged block_size must be positive".to_string(),
        });
    }
    let expected_indices = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(blocks_per_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged block_indices length overflows usize".to_string(),
        })?;
    if block_indices_len != expected_indices {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_paged block_indices mismatch: expected {expected_indices}, got {block_indices_len}"
            ),
        });
    }
    let max_tokens = blocks_per_head.checked_mul(block_size).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged blocks_per_head * block_size overflows usize".to_string(),
        }
    })?;
    if total_valid_tokens > max_tokens {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_paged total_valid_tokens ({total_valid_tokens}) exceeds table capacity ({max_tokens})"
            ),
        });
    }
    Ok(())
}

/// Validate [`FlashAttentionDecodeOps::flash_decode_two_tier_into`] buffer
/// lengths and config.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid head counts,
/// head dimension, non-finite scale, `kv_len > kv_stride`, `kv2_len > kv2_stride`,
/// combined length overflow, or buffer length mismatch.
#[allow(clippy::too_many_arguments)]
pub fn validate_flash_decode_two_tier_config(
    q_len: usize,
    k1_len: usize,
    v1_len: usize,
    k2_len: usize,
    v2_len: usize,
    out_len: usize,
    cfg: FlashDecodeConfig,
    kv2_stride: usize,
    kv2_len: usize,
) -> Result<()> {
    validate_flash_decode_config(q_len, k1_len, v1_len, out_len, cfg)?;
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    if kv2_len > kv2_stride {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_two_tier kv2_len ({kv2_len}) exceeds kv2_stride ({kv2_stride})"
            ),
        });
    }
    let expected_k2 = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(kv2_stride))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_two_tier k2/v2 element count overflows usize".to_string(),
        })?;
    if k2_len != expected_k2 || v2_len != expected_k2 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_two_tier k2/v2 mismatch: expected {expected_k2}, got k2={k2_len}, v2={v2_len}"
            ),
        });
    }
    let _total =
        cfg.kv_len
            .checked_add(kv2_len)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "flash_decode_two_tier kv1_len + kv2_len overflows usize".to_string(),
            })?;
    Ok(())
}

/// Validate [`FlashAttentionDecodeOps::flash_decode_paged_two_tier_into`]
/// buffer lengths and config.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when Tier 1 paged bounds,
/// Tier 2 tail bounds, combined token count, or buffer lengths are invalid.
#[allow(clippy::too_many_arguments)]
pub fn validate_flash_decode_paged_two_tier_config(
    q_len: usize,
    k_blocks_len: usize,
    v_blocks_len: usize,
    block_indices_len: usize,
    k_tail_len: usize,
    v_tail_len: usize,
    out_len: usize,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    total_paged_tokens: usize,
    tail_stride: usize,
    tail_len: usize,
) -> Result<()> {
    validate_flash_decode_paged_config(
        q_len,
        k_blocks_len,
        v_blocks_len,
        block_indices_len,
        out_len,
        cfg,
        blocks_per_head,
        block_size,
        total_paged_tokens,
    )?;
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    if tail_len > tail_stride {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_paged_two_tier tail_len ({tail_len}) exceeds tail_stride ({tail_stride})"
            ),
        });
    }
    let expected_tail = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(tail_stride))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged_two_tier k_tail/v_tail element count overflows usize"
                .to_string(),
        })?;
    if k_tail_len != expected_tail || v_tail_len != expected_tail {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_paged_two_tier k_tail/v_tail mismatch: expected {expected_tail}, got k_tail={k_tail_len}, v_tail={v_tail_len}"
            ),
        });
    }
    let _total = total_paged_tokens.checked_add(tail_len).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "flash_decode_paged_two_tier total_paged_tokens + tail_len overflows usize"
                .to_string(),
        }
    })?;
    Ok(())
}

/// Validate [`FlashAttentionDecodeOps::quest_select_blocks_into`] buffer
/// lengths and config, returning `cfg.blocks_per_head()`.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid head counts,
/// head dimension `> 256`, element count overflow, or buffer length mismatch.
pub fn validate_quest_select_config(
    q_len: usize,
    k_min_len: usize,
    k_max_len: usize,
    out_len: usize,
    cfg: QuestSelectConfig,
) -> Result<usize> {
    let blocks_per_head = cfg.blocks_per_head();
    if cfg.batch == 0 || cfg.d_head == 0 {
        return Ok(blocks_per_head);
    }
    if cfg.n_q == 0 && cfg.n_kv == 0 {
        return Ok(blocks_per_head);
    }
    if cfg.n_kv == 0 || cfg.n_q == 0 || !cfg.n_q.is_multiple_of(cfg.n_kv) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quest_select requires positive n_q ({}) divisible by positive n_kv ({})",
                cfg.n_q, cfg.n_kv
            ),
        });
    }
    if cfg.d_head > 256 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("quest_select d_head ({}) exceeds maximum 256", cfg.d_head),
        });
    }
    let expected_q = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quest_select q element count overflows usize".to_string(),
        })?;
    let expected_k = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(cfg.num_blocks))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quest_select k_min/k_max element count overflows usize".to_string(),
        })?;
    let expected_out = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(blocks_per_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quest_select out_indices element count overflows usize".to_string(),
        })?;
    if q_len != expected_q {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("quest_select q length mismatch: expected {expected_q}, got {q_len}"),
        });
    }
    if k_min_len != expected_k || k_max_len != expected_k {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quest_select k_min/k_max length mismatch: expected {expected_k}, got k_min={k_min_len}, k_max={k_max_len}"
            ),
        });
    }
    if out_len != expected_out {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quest_select out_indices length mismatch: expected {expected_out}, got {out_len}"
            ),
        });
    }
    Ok(blocks_per_head)
}

/// Device-neutral fused linear-attention kernel seam (chunked Gated DeltaNet /
/// WY-representation primitives).
pub trait LinearAttentionOps<D: ComputeDevice, T: Pod> {
    /// Invert a batch of `n × n` row-major unit lower-triangular matrices.
    ///
    /// For each batch matrix `b in 0..batch`, let `L` be the unit
    /// lower-triangular matrix formed by ignoring the diagonal and strict upper
    /// triangle of `a[b]` (setting diagonal entries to `1.0` and strict upper
    /// entries to `0.0`). Computes `T = L^{-1}` (also unit lower-triangular)
    /// and writes `T` to `out[b]`.
    ///
    /// Output must not alias input (checked before any zero-dimension early
    /// return). Requires `n <= 64`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `n > 64`,
    /// `batch * n * n` overflows `usize`, buffer lengths disagree with
    /// `batch * n * n`, or `out` aliases `a`, or a backend dispatch error on
    /// submission failure.
    fn invert_unit_lower_tri_into(
        &self,
        device: &D,
        a: &D::Buffer<T>,
        out: &D::Buffer<T>,
        batch: usize,
        n: usize,
    ) -> Result<()>;
}

/// Validate [`LinearAttentionOps::invert_unit_lower_tri_into`] dimensions and
/// buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `n > 64`,
/// `batch * n * n` overflows `usize`, or either buffer length disagrees with
/// `batch * n * n`.
pub fn validate_unit_lower_tri_shape(
    a_len: usize,
    out_len: usize,
    batch: usize,
    n: usize,
) -> Result<()> {
    if n > 64 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("invert_unit_lower_tri n ({n}) exceeds maximum 64"),
        });
    }
    let expected = n
        .checked_mul(n)
        .and_then(|nn| batch.checked_mul(nn))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "invert_unit_lower_tri batch * n * n overflows usize".to_string(),
        })?;
    if a_len != expected || out_len != expected {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "invert_unit_lower_tri length mismatch: expected {expected} (batch={batch}, n={n}), got a={a_len}, out={out_len}"
            ),
        });
    }
    Ok(())
}

/// Execute a batched unit lower-triangular inversion on host slices using `f64`
/// forward substitution.
///
/// Diagonal and strict upper-triangular entries of `a` are strictly ignored.
/// Shared by host reference and GPU host-snapshot fallback implementations.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `n > 64`,
/// `batch * n * n` overflows `usize`, or slice lengths disagree with
/// `batch * n * n`.
pub fn invert_unit_lower_tri_f64_slice<T: Pod>(
    a: &[T],
    out: &mut [T],
    batch: usize,
    n: usize,
    to_f64: fn(T) -> f64,
    from_f64: fn(f64) -> T,
) -> Result<()> {
    validate_unit_lower_tri_shape(a.len(), out.len(), batch, n)?;
    if batch == 0 || n == 0 {
        return Ok(());
    }
    let nn = n * n;
    let mut col_buf = vec![0.0_f64; n];
    for b in 0..batch {
        let base = b * nn;
        for col in 0..n {
            for item in col_buf.iter_mut().take(col) {
                *item = 0.0;
            }
            col_buf[col] = 1.0;
            for r in (col + 1)..n {
                let mut acc = 0.0_f64;
                let row_base = base + r * n;
                for (k, &tk) in col_buf.iter().enumerate().take(r).skip(col) {
                    acc += to_f64(a[row_base + k]) * tk;
                }
                col_buf[r] = -acc;
            }
            for (r, &val) in col_buf.iter().enumerate() {
                out[base + r * n + col] = from_f64(val);
            }
        }
    }
    Ok(())
}

/// Validate [`SwiGluOps::swiglu_into`] buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when any buffer length
/// disagrees with `len`.
pub fn validate_swiglu_shape(
    gate_len: usize,
    up_len: usize,
    out_len: usize,
    len: usize,
) -> Result<()> {
    if gate_len != len || up_len != len || out_len != len {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "swiglu length mismatch: len={len}, gate={gate_len}, up={up_len}, out={out_len}"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_validators_accept_valid_and_reject_bad_inputs() {
        assert!(validate_rms_norm_shape(16, 8, 16, 2, 8, 1e-5).is_ok());
        assert!(validate_rms_norm_shape(16, 8, 16, 2, 8, -1.0).is_err());
        assert!(validate_rms_norm_shape(16, 8, 16, 2, 8, f32::NAN).is_err());
        assert!(validate_rms_norm_shape(15, 8, 16, 2, 8, 1e-5).is_err());

        assert_eq!(
            validate_rope_shape(32, 24, 24, 32, 2, 2, 2, 4, 4).expect("valid rope"),
            16
        );
        assert!(validate_rope_shape(24, 12, 12, 24, 2, 2, 2, 3, 0).is_err());
        assert!(validate_rope_shape(32, 8, 8, 32, 2, 2, 2, 4, 4).is_err());
        assert!(validate_rope_shape(32, 24, 20, 32, 2, 2, 2, 4, 4).is_err());

        assert!(validate_unit_lower_tri_shape(0, 0, 0, 0).is_ok());
        assert!(validate_unit_lower_tri_shape(0, 0, 0, 64).is_ok());
        assert!(validate_unit_lower_tri_shape(0, 0, 8, 0).is_ok());
        assert!(validate_unit_lower_tri_shape(32, 32, 2, 4).is_ok());
        assert!(validate_unit_lower_tri_shape(4096, 4096, 1, 64).is_ok());
        assert!(validate_unit_lower_tri_shape(4225, 4225, 1, 65).is_err());
        assert!(validate_unit_lower_tri_shape(31, 32, 2, 4).is_err());
        assert!(validate_unit_lower_tri_shape(32, 33, 2, 4).is_err());
        assert!(validate_unit_lower_tri_shape(0, 0, usize::MAX, 2).is_err());
        assert!(validate_swiglu_shape(12, 12, 12, 12).is_ok());
        assert!(validate_swiglu_shape(12, 11, 12, 12).is_err());

        let cfg = FlashDecodeConfig {
            batch: 1,
            n_q: 2,
            n_kv: 1,
            d_head: 4,
            kv_stride: 8,
            kv_len: 5,
            scale: 0.5,
            window_size: None,
            num_sink_tokens: 0,
        };
        assert!(validate_flash_decode_two_tier_config(8, 32, 32, 24, 24, 8, cfg, 6, 4).is_ok());
        assert!(validate_flash_decode_two_tier_config(8, 32, 32, 24, 24, 8, cfg, 6, 7).is_err());
        assert!(validate_flash_decode_two_tier_config(8, 32, 32, 20, 24, 8, cfg, 6, 4).is_err());
        assert!(
            validate_flash_decode_paged_two_tier_config(
                8, 32, 32, 2, 24, 24, 8, cfg, 2, 4, 7, 6, 4
            )
            .is_ok()
        );
        assert!(
            validate_flash_decode_paged_two_tier_config(
                8, 32, 32, 2, 24, 24, 8, cfg, 2, 4, 9, 6, 4
            )
            .is_err()
        );
        assert!(
            validate_flash_decode_paged_two_tier_config(
                8, 32, 32, 2, 24, 24, 8, cfg, 2, 4, 7, 6, 7
            )
            .is_err()
        );

        let qcfg = QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 8,
            num_blocks: 10,
            top_k_blocks: 3,
            num_sink_blocks: 2,
            num_recent_blocks: 2,
            per_kv_head: true,
        };
        assert_eq!(qcfg.blocks_per_head(), 7);
        assert_eq!(
            validate_quest_select_config(64, 320, 320, 28, qcfg).expect("valid quest"),
            7
        );
        assert!(validate_quest_select_config(63, 320, 320, 28, qcfg).is_err());
        assert!(validate_quest_select_config(64, 319, 320, 28, qcfg).is_err());
        assert!(validate_quest_select_config(64, 320, 320, 27, qcfg).is_err());
        assert!(
            validate_quest_select_config(
                0,
                0,
                0,
                0,
                QuestSelectConfig {
                    n_q: 0,
                    n_kv: 0,
                    ..qcfg
                }
            )
            .is_ok()
        );
        assert!(
            validate_quest_select_config(0, 0, 0, 0, QuestSelectConfig { n_kv: 0, ..qcfg })
                .is_err()
        );
        assert!(
            validate_quest_select_config(
                0,
                0,
                0,
                0,
                QuestSelectConfig {
                    d_head: 257,
                    ..qcfg
                }
            )
            .is_err()
        );
        // Overlap between sink and recent clamps cleanly.
        assert_eq!(
            QuestSelectConfig {
                num_blocks: 5,
                num_sink_blocks: 4,
                num_recent_blocks: 4,
                top_k_blocks: 10,
                ..qcfg
            }
            .blocks_per_head(),
            5
        );
    }
}
