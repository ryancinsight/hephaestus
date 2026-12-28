//! Device-neutral fused LLM kernel seams: RMS normalization, NeoX
//! half-rotated rotary positional embeddings (RoPE), and SwiGLU.
//!
//! All three seams accept `f32` and `eunomia::F16` on GPU backends with `f32`
//! internal accumulation and math so precision matches host references without
//! `f16` overflow.

use eunomia::{F16, Pod};

use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};
use crate::domain::sparse_routing_ops::HeadMaskedFlashDecodeConfig;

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

    /// Fused residual addition and RMS normalization:
    /// `out_sum[r, d] = x[r, d] + residual[r, d]` and
    /// `out_norm[r, d] = out_sum[r, d] * rsqrt(mean(out_sum[r, :]^2) + eps) * weight[d]`.
    ///
    /// Supports `out_sum` aliasing `x` or `residual` when `out_norm` is distinct.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when buffer lengths
    /// disagree with `(rows, hidden)`, when `eps` is negative or non-finite, or
    /// when `out_norm` aliases an unsupported input; returns
    /// [`HephaestusError::Unsupported`] if the backend does not override this method.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_residual_into(
        &self,
        _device: &D,
        _x: &D::Buffer<T>,
        _residual: &D::Buffer<T>,
        _weight: &D::Buffer<T>,
        _out_sum: &D::Buffer<T>,
        _out_norm: &D::Buffer<T>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement rms_norm_residual_into",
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

    /// Multi-query causal Flash-Decode for speculative verification (`1 <= seq_q <= 8`).
    ///
    /// Computes causal GQA attention for `q` (`[B, n_q, seq_q, d_head]`) against
    /// shared KV caches `k, v` (`[B, n_kv, kv_stride, d_head]`) reading `k` and
    /// `v` **once** across all `seq_q` query rows. Query `qi in 0..seq_q` attends
    /// causally to positions `0..(cfg.kv_len - seq_q + 1 + qi)` (honoring
    /// `cfg.window_size` and `cfg.sink_tokens` when `cfg.window_size > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `seq_q > 8`,
    /// `cfg.kv_len < seq_q`, buffer lengths disagree, or output aliases inputs;
    /// returns [`HephaestusError::Unsupported`] when a backend does not override
    /// this method.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_multi_query_into(
        &self,
        device: &D,
        q: &D::Buffer<T>,
        k: &D::Buffer<T>,
        v: &D::Buffer<T>,
        out: &D::Buffer<T>,
        cfg: FlashDecodeConfig,
        seq_q: usize,
    ) -> Result<()> {
        let _ = (device, q, k, v, out, cfg, seq_q);
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_multi_query_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Single-token head-masked SparseMoH Flash-Decode with optional head-tiered KV windows.
    ///
    /// `head_weights` has shape `[B, n_q]`. Workgroups whose weight equals `0.0`
    /// write zeros without reading any K/V cache bytes; active heads scale their
    /// output by `head_weights[b, q_head]` in-register.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_head_masked_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _k: &D::Buffer<T>,
        _v: &D::Buffer<T>,
        _head_weights: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _cfg: HeadMaskedFlashDecodeConfig,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_head_masked_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Multi-query causal head-masked SparseMoH Flash-Decode (`1 <= seq_q <= 8`).
    ///
    /// `head_weights` has shape `[B, seq_q, n_q]`. Workgroups whose weight equals `0.0`
    /// write zeros without reading any K/V cache bytes; active heads scale their
    /// output by `head_weights[b, qi, q_head]` in-register.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_multi_query_head_masked_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _k: &D::Buffer<T>,
        _v: &D::Buffer<T>,
        _head_weights: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _cfg: HeadMaskedFlashDecodeConfig,
        _seq_q: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_multi_query_head_masked_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Multi-query **bidirectional intra-block** Flash-Decode for block-diffusion /
    /// semi-autoregressive masked refinement (`1 <= seq_q <= 8`).
    ///
    /// Identical buffer shapes and validation as [`Self::flash_decode_multi_query_into`],
    /// except every query `qi in 0..seq_q` attends over **all** `0..cfg.kv_len` positions
    /// (all committed causal prefix tokens `0..(cfg.kv_len - seq_q)` plus all `seq_q`
    /// tokens in the active block, honoring `cfg.window_size` and `cfg.num_sink_tokens`
    /// relative to `end_pos = cfg.kv_len`).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `seq_q > 8`,
    /// `cfg.kv_len < seq_q`, buffer lengths disagree, or output aliases inputs;
    /// returns [`HephaestusError::Unsupported`] when a backend does not override
    /// this method.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_multi_query_bidirectional_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _k: &D::Buffer<T>,
        _v: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _cfg: FlashDecodeConfig,
        _seq_q: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_multi_query_bidirectional_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Multi-query **bidirectional intra-block** head-masked SparseMoH Flash-Decode
    /// (`1 <= seq_q <= 8`).
    ///
    /// Same zero-weight workgroup early exit, active-head output scaling, and head-tiered
    /// KV windows as [`Self::flash_decode_multi_query_head_masked_into`], except every
    /// query `qi in 0..seq_q` attends over `0..cfg.base.kv_len`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_multi_query_head_masked_bidirectional_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _k: &D::Buffer<T>,
        _v: &D::Buffer<T>,
        _head_weights: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _cfg: HeadMaskedFlashDecodeConfig,
        _seq_q: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement flash_decode_multi_query_head_masked_bidirectional_into",
                core::any::type_name::<Self>()
            ),
        })
    }
}

/// Configuration for fused QK-Norm + NeoX RoPE + KV-cache tail write from a
/// contiguous QKV projection output `[batch, seq_len, (n_q + 2 * n_kv) * d_head]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QkNormRopeKvWriteConfig {
    /// Batch size `B`.
    pub batch: usize,
    /// Sequence length `S` (1 for single-token decode, `> 1` for speculative decode / prefill).
    pub seq_len: usize,
    /// Number of query heads `n_q`.
    pub n_q: usize,
    /// Number of key/value heads `n_kv`.
    pub n_kv: usize,
    /// Head dimension `d_head` (must be even and `<= 256`).
    pub d_head: usize,
    /// Starting RoPE sequence position offset (`pos = pos_offset + s`).
    pub pos_offset: usize,
    /// Allocated stride along the sequence axis in `k_cache` and `v_cache`
    /// (`[B, n_kv, kv_stride, d_head]`).
    pub kv_stride: usize,
    /// Starting sequence slot inside `k_cache` and `v_cache` where `[0..seq_len)`
    /// are written (`kv_write_offset + seq_len <= kv_stride`).
    pub kv_write_offset: usize,
    /// RMSNorm epsilon for QK-Norm (must be finite and `>= 0.0`).
    pub eps: f32,
    /// Whether to apply per-head RMSNorm (`q_norm_weight` / `k_norm_weight`) to
    /// Q and K before RoPE (as in Qwen3). When `false`, Q and K skip RMSNorm.
    pub apply_qk_norm: bool,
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

    /// Fused QK-Norm + NeoX RoPE + KV-cache scatter from a contiguous QKV
    /// projection `[B, S, (n_q + 2 * n_kv) * d_head]`.
    ///
    /// Writes rotated queries into `q_out` (`[B, n_q, S, d_head]`), rotated keys
    /// into `k_cache[:, :, kv_write_offset..kv_write_offset + S, :]`, and values
    /// into `v_cache[:, :, kv_write_offset..kv_write_offset + S, :]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes,
    /// overflow, or output aliasing; [`HephaestusError::Unsupported`] when a
    /// backend does not override this method.
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_kv_write_into(
        &self,
        _device: &D,
        _qkv: &D::Buffer<T>,
        _q_norm_weight: &D::Buffer<T>,
        _k_norm_weight: &D::Buffer<T>,
        _cos: &D::Buffer<T>,
        _sin: &D::Buffer<T>,
        _q_out: &D::Buffer<T>,
        _k_cache: &D::Buffer<T>,
        _v_cache: &D::Buffer<T>,
        _cfg: QkNormRopeKvWriteConfig,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement qk_norm_rope_kv_write_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Fused per-head Q-RMSNorm + NeoX half-rotated RoPE for read-only Shared-KV
    /// loops (`q`, `out`: `[batch, n_q, seq_len, d_head]`, or `[batch, seq_len=1, n_q, d_head]`).
    ///
    /// Supports both in-place (`q` aliasing `out`) and out-of-place execution.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes, odd `d_head`,
    /// or negative/non-finite `eps`; returns [`HephaestusError::Unsupported`] if the backend
    /// does not override this method.
    #[allow(clippy::too_many_arguments)]
    fn q_norm_rope_into(
        &self,
        _device: &D,
        _q: &D::Buffer<T>,
        _q_norm_weight: &D::Buffer<T>,
        _cos: &D::Buffer<T>,
        _sin: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _batch: usize,
        _n_q: usize,
        _seq_len: usize,
        _d_head: usize,
        _pos_offset: usize,
        _eps: f32,
        _apply_q_norm: bool,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q_norm_rope_into",
                core::any::type_name::<Self>()
            ),
        })
    }
}

/// Number of weights sharing a single `(scale, bias)` half-precision pair in
/// [`Q4Group64Packed`] affine 4-bit quantization (`4.50` bits/weight).
pub const Q4_GROUP_SIZE: usize = 64;

/// Number of unsigned 4-bit nibbles packed little-endian per `u32` word.
pub const Q4_WEIGHTS_PER_U32: usize = 8;

/// Host-side affine 4-bit group-64 quantized weight matrix `[n, k]` (`k % 64 == 0`).
///
/// Each group of 64 consecutive weights along `k` is encoded as:
/// - 8 `u32` words in `q_weights` (8 unsigned 4-bit nibbles `q in 0..=15` per `u32`,
///   nibble `j` in bits `(4 * j)..(4 * j + 4)`), and
/// - 1 `u32` word in `scales_biases` packing `(scale: F16, bias: F16)` in
///   `(low 16 bits, high 16 bits)` matching WGSL `unpack2x16float`.
///
/// Dequantization reconstructs `w = f32(q) * scale + bias`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4Group64Packed {
    /// Number of output rows `N`.
    pub n: usize,
    /// Number of input columns `K` (multiple of [`Q4_GROUP_SIZE`]).
    pub k: usize,
    /// Packed 4-bit weights of length `n * (k / 8)`.
    pub q_weights: Vec<u32>,
    /// Packed `(scale_f16, bias_f16)` pairs of length `n * (k / 64)`.
    pub scales_biases: Vec<u32>,
}

/// Number of weights sharing a single `(scale, bias)` half-precision pair in
/// [`Q8Group64Packed`] affine 8-bit quantization (`8.50` bits/weight).
pub const Q8_GROUP_SIZE: usize = 64;

/// Number of unsigned 8-bit weights packed little-endian per `u32` word.
pub const Q8_WEIGHTS_PER_U32: usize = 4;

/// Host-side affine 8-bit group-64 quantized weight matrix `[n, k]` (`k % 64 == 0`).
///
/// Each group of 64 consecutive weights along `k` is encoded as:
/// - 16 `u32` words in `q_weights` (4 unsigned 8-bit values `q in 0..=255` per `u32`,
///   lane `j` in bits `(8 * j)..(8 * j + 8)`), and
/// - 1 `u32` word in `scales_biases` packing `(scale: F16, bias: F16)` in
///   `(low 16 bits, high 16 bits)` matching WGSL `unpack2x16float`.
///
/// Dequantization reconstructs `w = f32(q) * scale + bias`, offering `256×` lower
/// quantization variance than [`Q4Group64Packed`] at `8.50` bits/weight (`1.88×`
/// smaller than `F16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q8Group64Packed {
    /// Number of output rows `N`.
    pub n: usize,
    /// Number of input columns `K` (multiple of [`Q8_GROUP_SIZE`]).
    pub k: usize,
    /// Packed 8-bit weights of length `n * (k / 4)`.
    pub q_weights: Vec<u32>,
    /// Packed `(scale_f16, bias_f16)` pairs of length `n * (k / 64)`.
    pub scales_biases: Vec<u32>,
}

/// Device-neutral affine 4-bit and 8-bit group-64 quantized matrix multiplication seam.
///
/// Computes `out[m, n] = sum_{k=0}^{K-1} a[m, k] * dequant(W[n, k])` with `f32`
/// accumulation for `f32` and `eunomia::F16` activations.
pub trait QuantizedMatmulOps<D: ComputeDevice, T: Pod> {
    /// Compute `out = a @ dequant(q_weights, scales_biases)^T` where `a` has
    /// shape `[m, k]`, `W` has logical shape `[n, k]` (`k % 64 == 0`), and `out`
    /// has shape `[m, n]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `k` is not a
    /// multiple of 64, buffer lengths mismatch, or `out` aliases `a`; or a
    /// backend error on dispatch failure.
    #[allow(clippy::too_many_arguments)]
    fn q4_matmul_into(
        &self,
        device: &D,
        a: &D::Buffer<T>,
        q_weights: &D::Buffer<u32>,
        scales_biases: &D::Buffer<u32>,
        out: &D::Buffer<T>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>;

    /// Compute fused quantized SwiGLU MLP projection:
    /// `out[m, n] = silu((a @ W_gate^T)[m, n]) * (a @ W_up^T)[m, n]`
    /// in a single dispatch without materializing intermediate `[m, n]` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on shape mismatch or
    /// aliasing; [`HephaestusError::Unsupported`] when a backend does not
    /// override this method.
    #[allow(clippy::too_many_arguments)]
    fn q4_gate_up_swiglu_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _gate_q: &D::Buffer<u32>,
        _gate_sb: &D::Buffer<u32>,
        _up_q: &D::Buffer<u32>,
        _up_sb: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q4_gate_up_swiglu_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute `out = a @ dequant_q8(q_weights, scales_biases)^T` where `a` has
    /// shape `[m, k]`, `W` has logical shape `[n, k]` (`k % 64 == 0`), and `out`
    /// has shape `[m, n]`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `k` is not a
    /// multiple of 64, buffer lengths mismatch, or `out` aliases `a`;
    /// [`HephaestusError::Unsupported`] when a backend does not override this
    /// method.
    #[allow(clippy::too_many_arguments)]
    fn q8_matmul_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _q_weights: &D::Buffer<u32>,
        _scales_biases: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q8_matmul_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute fused 8-bit group-64 SwiGLU MLP projection:
    /// `out[m, n] = silu((a @ W_gate^T)[m, n]) * (a @ W_up^T)[m, n]`
    /// in a single dispatch without materializing intermediate `[m, n]` buffers.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on shape mismatch or
    /// aliasing; [`HephaestusError::Unsupported`] when a backend does not
    /// override this method.
    #[allow(clippy::too_many_arguments)]
    fn q8_gate_up_swiglu_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _gate_q: &D::Buffer<u32>,
        _gate_sb: &D::Buffer<u32>,
        _up_q: &D::Buffer<u32>,
        _up_sb: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q8_gate_up_swiglu_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute indexed sparse MoE fused Q4 Gate+Up+SwiGLU over stacked expert slabs.
    ///
    /// Reads `expert_indices` (`[m, top_k]`) on device and writes `[m * top_k, n]` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn q4_moe_gate_up_swiglu_indexed_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _expert_indices: &D::Buffer<u32>,
        _gate_q: &D::Buffer<u32>,
        _gate_sb: &D::Buffer<u32>,
        _up_q: &D::Buffer<u32>,
        _up_sb: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _num_experts: usize,
        _top_k: usize,
        _n: usize,
        _k: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q4_moe_gate_up_swiglu_indexed_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute indexed sparse MoE Q4 down-projection and weighted reduction over stacked slabs.
    ///
    /// Reads `expert_indices` (`[m, top_k]`) and `expert_weights` (`[m, top_k]`) on device
    /// and writes (or adds when `accumulate=true`) `[m, n]` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn q4_moe_down_reduce_indexed_into(
        &self,
        _device: &D,
        _mlp_in: &D::Buffer<T>,
        _expert_indices: &D::Buffer<u32>,
        _expert_weights: &D::Buffer<f32>,
        _down_q: &D::Buffer<u32>,
        _down_sb: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _num_experts: usize,
        _top_k: usize,
        _n: usize,
        _k: usize,
        _accumulate: bool,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q4_moe_down_reduce_indexed_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute indexed sparse MoE fused Q8 Gate+Up+SwiGLU over stacked expert slabs.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn q8_moe_gate_up_swiglu_indexed_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _expert_indices: &D::Buffer<u32>,
        _gate_q: &D::Buffer<u32>,
        _gate_sb: &D::Buffer<u32>,
        _up_q: &D::Buffer<u32>,
        _up_sb: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _num_experts: usize,
        _top_k: usize,
        _n: usize,
        _k: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q8_moe_gate_up_swiglu_indexed_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute indexed sparse MoE Q8 down-projection and weighted reduction over stacked slabs.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn q8_moe_down_reduce_indexed_into(
        &self,
        _device: &D,
        _mlp_in: &D::Buffer<T>,
        _expert_indices: &D::Buffer<u32>,
        _expert_weights: &D::Buffer<f32>,
        _down_q: &D::Buffer<u32>,
        _down_sb: &D::Buffer<u32>,
        _out: &D::Buffer<T>,
        _m: usize,
        _num_experts: usize,
        _top_k: usize,
        _n: usize,
        _k: usize,
        _accumulate: bool,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q8_moe_down_reduce_indexed_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute head-masked Q4 matrix multiplication skipping inactive SparseMoH head weights.
    ///
    /// When `mask_output_heads == true`, `n == n_heads * d_head` (`q_only` projection);
    /// inactive output heads skip their entire `K`-loop and emit `0.0`.
    /// When `mask_output_heads == false`, `k == n_heads * d_head` (`o_proj`, requiring
    /// `d_head % 64 == 0`); inactive input head chunks are skipped without reading weights.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn q4_matmul_head_masked_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _q_weights: &D::Buffer<u32>,
        _scales_biases: &D::Buffer<u32>,
        _head_weights: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _m: usize,
        _n: usize,
        _k: usize,
        _n_heads: usize,
        _d_head: usize,
        _mask_output_heads: bool,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q4_matmul_head_masked_into",
                core::any::type_name::<Self>()
            ),
        })
    }

    /// Compute head-masked Q8 matrix multiplication skipping inactive SparseMoH head weights.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] on invalid shapes or aliasing,
    /// or [`HephaestusError::Unsupported`] when not overridden.
    #[allow(clippy::too_many_arguments)]
    fn q8_matmul_head_masked_into(
        &self,
        _device: &D,
        _a: &D::Buffer<T>,
        _q_weights: &D::Buffer<u32>,
        _scales_biases: &D::Buffer<u32>,
        _head_weights: &D::Buffer<T>,
        _out: &D::Buffer<T>,
        _m: usize,
        _n: usize,
        _k: usize,
        _n_heads: usize,
        _d_head: usize,
        _mask_output_heads: bool,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not implement q8_matmul_head_masked_into",
                core::any::type_name::<Self>()
            ),
        })
    }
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

/// Maximum number of query rows supported by
/// [`FlashAttentionDecodeOps::flash_decode_multi_query_into`].
pub const FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q: usize = 8;

/// Validate [`FlashAttentionDecodeOps::flash_decode_multi_query_into`] buffer
/// lengths, `seq_q <= 8`, and causal prefix bounds (`seq_q <= cfg.kv_len <= cfg.kv_stride`).
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid head counts,
/// `d_head > 256`, `seq_q > 8`, `cfg.kv_len < seq_q`, `cfg.kv_len > cfg.kv_stride`,
/// non-finite scale, or buffer length mismatch.
pub fn validate_flash_decode_multi_query_config(
    q_len: usize,
    k_len: usize,
    v_len: usize,
    out_len: usize,
    cfg: FlashDecodeConfig,
    seq_q: usize,
) -> Result<()> {
    if !cfg.scale.is_finite() {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query scale must be finite, got {}",
                cfg.scale
            ),
        });
    }
    if seq_q > FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query seq_q ({seq_q}) exceeds maximum {FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q}"
            ),
        });
    }
    if cfg.batch == 0 || cfg.d_head == 0 || seq_q == 0 {
        return Ok(());
    }
    if cfg.n_q == 0 && cfg.n_kv == 0 {
        return Ok(());
    }
    if cfg.n_kv == 0 || cfg.n_q == 0 || !cfg.n_q.is_multiple_of(cfg.n_kv) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query requires positive n_q ({}) divisible by positive n_kv ({})",
                cfg.n_q, cfg.n_kv
            ),
        });
    }
    if cfg.d_head > 256 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query d_head ({}) exceeds maximum 256",
                cfg.d_head
            ),
        });
    }
    if cfg.kv_len < seq_q {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query kv_len ({}) must be >= seq_q ({seq_q})",
                cfg.kv_len
            ),
        });
    }
    if cfg.kv_len > cfg.kv_stride {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query kv_len ({}) exceeds kv_stride ({})",
                cfg.kv_len, cfg.kv_stride
            ),
        });
    }
    let expected_qo = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|v| v.checked_mul(seq_q))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_multi_query q/out element count overflows usize".to_string(),
        })?;
    let expected_kv = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(cfg.kv_stride))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_multi_query k/v element count overflows usize".to_string(),
        })?;
    if q_len != expected_qo || out_len != expected_qo {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query q/out mismatch: expected {expected_qo}, got q={q_len}, out={out_len}"
            ),
        });
    }
    if k_len != expected_kv || v_len != expected_kv {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query k/v mismatch: expected {expected_kv}, got k={k_len}, v={v_len}"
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

/// Validate [`RmsNormOps::rms_norm_residual_into`] buffer lengths and `eps`.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on shape overflow,
/// length mismatch, or invalid `eps`.
#[allow(clippy::too_many_arguments)]
pub fn validate_rms_norm_residual_shape(
    x_len: usize,
    residual_len: usize,
    weight_len: usize,
    out_sum_len: usize,
    out_norm_len: usize,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("rms_norm_residual eps must be finite and non-negative, got {eps}"),
        });
    }
    let expected =
        rows.checked_mul(hidden)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm_residual rows * hidden overflows usize".to_string(),
            })?;
    if x_len != expected
        || residual_len != expected
        || out_sum_len != expected
        || out_norm_len != expected
        || weight_len != hidden
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rms_norm_residual shape mismatch: rows={rows}, hidden={hidden}, \
                 x={x_len}, residual={residual_len}, weight={weight_len}, \
                 out_sum={out_sum_len}, out_norm={out_norm_len}"
            ),
        });
    }
    Ok(())
}

/// Validate [`RotaryEmbeddingOps::qk_norm_rope_kv_write_into`] buffer lengths
/// and configuration.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on odd/oversized `d_head`,
/// invalid `eps`, out-of-bounds `kv_write_offset + seq_len > kv_stride`,
/// overflow, or buffer length mismatch.
#[allow(clippy::too_many_arguments)]
pub fn validate_qk_norm_rope_kv_write_config(
    qkv_len: usize,
    q_norm_w_len: usize,
    k_norm_w_len: usize,
    cos_len: usize,
    sin_len: usize,
    q_out_len: usize,
    k_cache_len: usize,
    v_cache_len: usize,
    cfg: QkNormRopeKvWriteConfig,
) -> Result<()> {
    if !cfg.eps.is_finite() || cfg.eps < 0.0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write eps must be finite and non-negative, got {}",
                cfg.eps
            ),
        });
    }
    if !cfg.d_head.is_multiple_of(2) || cfg.d_head > 256 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write requires even d_head <= 256, got {}",
                cfg.d_head
            ),
        });
    }
    let write_end = cfg
        .kv_write_offset
        .checked_add(cfg.seq_len)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write kv_write_offset + seq_len overflows usize".to_string(),
        })?;
    if write_end > cfg.kv_stride {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write write range [{}..{write_end}) exceeds kv_stride {}",
                cfg.kv_write_offset, cfg.kv_stride
            ),
        });
    }
    let total_heads = cfg
        .n_q
        .checked_add(cfg.n_kv.checked_mul(2).ok_or_else(|| {
            HephaestusError::InvalidConfiguration {
                message: "qk_norm_rope_kv_write 2 * n_kv overflows usize".to_string(),
            }
        })?)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write total heads overflows usize".to_string(),
        })?;
    let expected_qkv = cfg
        .batch
        .checked_mul(cfg.seq_len)
        .and_then(|v| v.checked_mul(total_heads))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write qkv length overflows usize".to_string(),
        })?;
    let expected_q_out = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|v| v.checked_mul(cfg.seq_len))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write q_out length overflows usize".to_string(),
        })?;
    let expected_kv_cache = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(cfg.kv_stride))
        .and_then(|v| v.checked_mul(cfg.d_head))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write kv_cache length overflows usize".to_string(),
        })?;
    if qkv_len != expected_qkv {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write qkv length mismatch: expected {expected_qkv}, got {qkv_len}"
            ),
        });
    }
    if q_out_len != expected_q_out {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write q_out length mismatch: expected {expected_q_out}, got {q_out_len}"
            ),
        });
    }
    if k_cache_len != expected_kv_cache || v_cache_len != expected_kv_cache {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write kv_cache length mismatch: expected {expected_kv_cache}, \
                 got k={k_cache_len}, v={v_cache_len}"
            ),
        });
    }
    if cfg.apply_qk_norm && (q_norm_w_len != cfg.d_head || k_norm_w_len != cfg.d_head) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write norm weight length mismatch: expected {}, \
                 got q_norm={q_norm_w_len}, k_norm={k_norm_w_len}",
                cfg.d_head
            ),
        });
    }
    let half = cfg.d_head / 2;
    let min_table = cfg
        .pos_offset
        .checked_add(cfg.seq_len)
        .and_then(|end| end.checked_mul(half))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write cos/sin extent overflows usize".to_string(),
        })?;
    if cos_len != sin_len || cos_len < min_table {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "qk_norm_rope_kv_write cos/sin mismatch: require equal lengths >= {min_table}, \
                 got cos={cos_len}, sin={sin_len}"
            ),
        });
    }
    Ok(())
}

/// Validate [`QuantizedMatmulOps::q4_matmul_into`] shapes and buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`, any
/// product overflows `usize`, or any buffer length mismatches `(m, n, k)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_q4_matmul_shapes(
    a_len: usize,
    q_len: usize,
    sb_len: usize,
    out_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if !k.is_multiple_of(Q4_GROUP_SIZE) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("q4_matmul requires k to be a multiple of {Q4_GROUP_SIZE}, got k={k}"),
        });
    }
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q4_matmul m * k overflows usize".to_string(),
        })?;
    let expected_q = n.checked_mul(k / Q4_WEIGHTS_PER_U32).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "q4_matmul n * (k / 8) overflows usize".to_string(),
        }
    })?;
    let expected_sb =
        n.checked_mul(k / Q4_GROUP_SIZE)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "q4_matmul n * (k / 64) overflows usize".to_string(),
            })?;
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q4_matmul m * n overflows usize".to_string(),
        })?;
    if a_len != expected_a
        || q_len != expected_q
        || sb_len != expected_sb
        || out_len != expected_out
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "q4_matmul buffer mismatch for m={m}, n={n}, k={k}: \
                 a={a_len} (exp {expected_a}), q={q_len} (exp {expected_q}), \
                 sb={sb_len} (exp {expected_sb}), out={out_len} (exp {expected_out})"
            ),
        });
    }
    Ok(())
}

/// Validate [`QuantizedMatmulOps::q4_gate_up_swiglu_into`] shapes and buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`, any
/// product overflows `usize`, or any buffer length mismatches `(m, n, k)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_q4_gate_up_swiglu_shapes(
    a_len: usize,
    gate_q_len: usize,
    gate_sb_len: usize,
    up_q_len: usize,
    up_sb_len: usize,
    out_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    validate_q4_matmul_shapes(a_len, gate_q_len, gate_sb_len, out_len, m, n, k)?;
    validate_q4_matmul_shapes(a_len, up_q_len, up_sb_len, out_len, m, n, k)
}

/// Quantize a row-major `[n, k]` `f32` weight matrix into affine 4-bit group-64
/// packed representation (`k % 64 == 0`).
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`,
/// `weights.len() != n * k`, or any weight is non-finite.
pub fn quantize_q4_group64_f32(weights: &[f32], n: usize, k: usize) -> Result<Q4Group64Packed> {
    if !k.is_multiple_of(Q4_GROUP_SIZE) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quantize_q4_group64 requires k to be a multiple of {Q4_GROUP_SIZE}, got k={k}"
            ),
        });
    }
    let total = n
        .checked_mul(k)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quantize_q4_group64 n * k overflows usize".to_string(),
        })?;
    if weights.len() != total {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quantize_q4_group64 length mismatch: expected {total}, got {}",
                weights.len()
            ),
        });
    }
    let groups_per_row = k / Q4_GROUP_SIZE;
    let words_per_row = k / Q4_WEIGHTS_PER_U32;
    let mut q_weights = vec![0_u32; n * words_per_row];
    let mut scales_biases = vec![0_u32; n * groups_per_row];

    for row in 0..n {
        let row_slice = &weights[row * k..(row + 1) * k];
        for g in 0..groups_per_row {
            let group = &row_slice[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &w in group {
                if !w.is_finite() {
                    return Err(HephaestusError::InvalidConfiguration {
                        message: format!(
                            "quantize_q4_group64 encountered non-finite weight {w} at row={row}, group={g}"
                        ),
                    });
                }
                if w < min_v {
                    min_v = w;
                }
                if w > max_v {
                    max_v = w;
                }
            }
            let bias_h = F16::from_f32(min_v);
            let bias = bias_h.to_f32();
            if !bias.is_finite() {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "quantize_q4_group64 weight minimum {min_v} overflows F16 bias at row={row}, group={g}"
                    ),
                });
            }
            let span = (max_v - bias).max(0.0);
            let scale_h = F16::from_f32(span / 15.0);
            let scale = scale_h.to_f32();
            if !scale.is_finite() {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "quantize_q4_group64 group span {span} overflows F16 scale at row={row}, group={g}"
                    ),
                });
            }
            scales_biases[row * groups_per_row + g] =
                u32::from(scale_h.to_bits()) | (u32::from(bias_h.to_bits()) << 16);

            let inv_scale = if scale > 0.0 && scale.is_finite() {
                1.0 / scale
            } else {
                0.0
            };
            let q_base = row * words_per_row + g * (Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32);
            for w_idx in 0..(Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32) {
                let mut packed = 0_u32;
                for nib in 0..Q4_WEIGHTS_PER_U32 {
                    let val = group[w_idx * Q4_WEIGHTS_PER_U32 + nib];
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let q = if inv_scale > 0.0 {
                        ((val - bias) * inv_scale).round().clamp(0.0, 15.0) as u32
                    } else {
                        0_u32
                    };
                    packed |= (q & 0xF) << (nib * 4);
                }
                q_weights[q_base + w_idx] = packed;
            }
        }
    }

    Ok(Q4Group64Packed {
        n,
        k,
        q_weights,
        scales_biases,
    })
}

/// Quantize a row-major `[n, k]` `F16` weight matrix into affine 4-bit group-64
/// packed representation (`k % 64 == 0`).
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`,
/// `weights.len() != n * k`, or any weight is non-finite.
pub fn quantize_q4_group64_f16(weights: &[F16], n: usize, k: usize) -> Result<Q4Group64Packed> {
    let widened: Vec<f32> = weights.iter().map(|&v| v.to_f32()).collect();
    quantize_q4_group64_f32(&widened, n, k)
}

/// Dequantize affine 4-bit group-64 buffers back into a row-major `[n, k]` `f32`
/// weight matrix.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shape or length.
pub fn dequantize_q4_group64_f32(
    q_weights: &[u32],
    scales_biases: &[u32],
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    validate_q4_matmul_shapes(0, q_weights.len(), scales_biases.len(), 0, 0, n, k)?;
    let groups_per_row = k / Q4_GROUP_SIZE;
    let words_per_row = k / Q4_WEIGHTS_PER_U32;
    let mut out = vec![0.0_f32; n * k];
    for row in 0..n {
        for g in 0..groups_per_row {
            let sb = scales_biases[row * groups_per_row + g];
            #[allow(clippy::cast_possible_truncation)]
            let scale = F16::from_bits((sb & 0xFFFF) as u16).to_f32();
            #[allow(clippy::cast_possible_truncation)]
            let bias = F16::from_bits((sb >> 16) as u16).to_f32();
            let q_base = row * words_per_row + g * (Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32);
            let out_base = row * k + g * Q4_GROUP_SIZE;
            for w_idx in 0..(Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32) {
                let packed = q_weights[q_base + w_idx];
                for nib in 0..Q4_WEIGHTS_PER_U32 {
                    let q = (packed >> (nib * 4)) & 0xF;
                    #[allow(clippy::cast_precision_loss)]
                    let val = (q as f32).mul_add(scale, bias);
                    out[out_base + w_idx * Q4_WEIGHTS_PER_U32 + nib] = val;
                }
            }
        }
    }
    Ok(out)
}

/// Validate [`QuantizedMatmulOps::q8_matmul_into`] shapes and buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`, any
/// product overflows `usize`, or any buffer length mismatches `(m, n, k)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_q8_matmul_shapes(
    a_len: usize,
    q_len: usize,
    sb_len: usize,
    out_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if !k.is_multiple_of(Q8_GROUP_SIZE) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("q8_matmul requires k to be a multiple of {Q8_GROUP_SIZE}, got k={k}"),
        });
    }
    let expected_a = m
        .checked_mul(k)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q8_matmul m * k overflows usize".to_string(),
        })?;
    let expected_q = n.checked_mul(k / Q8_WEIGHTS_PER_U32).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "q8_matmul n * (k / 4) overflows usize".to_string(),
        }
    })?;
    let expected_sb =
        n.checked_mul(k / Q8_GROUP_SIZE)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "q8_matmul n * (k / 64) overflows usize".to_string(),
            })?;
    let expected_out = m
        .checked_mul(n)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "q8_matmul m * n overflows usize".to_string(),
        })?;
    if a_len != expected_a
        || q_len != expected_q
        || sb_len != expected_sb
        || out_len != expected_out
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "q8_matmul buffer mismatch for m={m}, n={n}, k={k}: \
                 a={a_len} (exp {expected_a}), q={q_len} (exp {expected_q}), \
                 sb={sb_len} (exp {expected_sb}), out={out_len} (exp {expected_out})"
            ),
        });
    }
    Ok(())
}

/// Validate [`QuantizedMatmulOps::q8_gate_up_swiglu_into`] shapes and buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`, any
/// product overflows `usize`, or any buffer length mismatches `(m, n, k)`.
#[allow(clippy::too_many_arguments)]
pub fn validate_q8_gate_up_swiglu_shapes(
    a_len: usize,
    gate_q_len: usize,
    gate_sb_len: usize,
    up_q_len: usize,
    up_sb_len: usize,
    out_len: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    validate_q8_matmul_shapes(a_len, gate_q_len, gate_sb_len, out_len, m, n, k)?;
    validate_q8_matmul_shapes(a_len, up_q_len, up_sb_len, out_len, m, n, k)
}

/// Quantize a row-major `[n, k]` `f32` weight matrix into affine 8-bit group-64
/// packed representation (`k % 64 == 0`).
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`,
/// `weights.len() != n * k`, or any weight is non-finite or overflows `F16`
/// group scale/bias.
pub fn quantize_q8_group64_f32(weights: &[f32], n: usize, k: usize) -> Result<Q8Group64Packed> {
    if !k.is_multiple_of(Q8_GROUP_SIZE) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quantize_q8_group64 requires k to be a multiple of {Q8_GROUP_SIZE}, got k={k}"
            ),
        });
    }
    let total = n
        .checked_mul(k)
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quantize_q8_group64 n * k overflows usize".to_string(),
        })?;
    if weights.len() != total {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quantize_q8_group64 length mismatch: expected {total}, got {}",
                weights.len()
            ),
        });
    }
    let groups_per_row = k / Q8_GROUP_SIZE;
    let words_per_row = k / Q8_WEIGHTS_PER_U32;
    let mut q_weights = vec![0_u32; n * words_per_row];
    let mut scales_biases = vec![0_u32; n * groups_per_row];

    for row in 0..n {
        let row_slice = &weights[row * k..(row + 1) * k];
        for g in 0..groups_per_row {
            let group = &row_slice[g * Q8_GROUP_SIZE..(g + 1) * Q8_GROUP_SIZE];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &w in group {
                if !w.is_finite() {
                    return Err(HephaestusError::InvalidConfiguration {
                        message: format!(
                            "quantize_q8_group64 encountered non-finite weight {w} at row={row}, group={g}"
                        ),
                    });
                }
                if w < min_v {
                    min_v = w;
                }
                if w > max_v {
                    max_v = w;
                }
            }
            let bias_h = F16::from_f32(min_v);
            let bias = bias_h.to_f32();
            if !bias.is_finite() {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "quantize_q8_group64 weight minimum {min_v} overflows F16 bias at row={row}, group={g}"
                    ),
                });
            }
            let span = (max_v - bias).max(0.0);
            let scale_h = F16::from_f32(span / 255.0);
            let scale = scale_h.to_f32();
            if !scale.is_finite() {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "quantize_q8_group64 group span {span} overflows F16 scale at row={row}, group={g}"
                    ),
                });
            }
            scales_biases[row * groups_per_row + g] =
                u32::from(scale_h.to_bits()) | (u32::from(bias_h.to_bits()) << 16);

            let inv_scale = if scale > 0.0 && scale.is_finite() {
                1.0 / scale
            } else {
                0.0
            };
            let q_base = row * words_per_row + g * (Q8_GROUP_SIZE / Q8_WEIGHTS_PER_U32);
            for w_idx in 0..(Q8_GROUP_SIZE / Q8_WEIGHTS_PER_U32) {
                let mut packed = 0_u32;
                for lane in 0..Q8_WEIGHTS_PER_U32 {
                    let val = group[w_idx * Q8_WEIGHTS_PER_U32 + lane];
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let q = if inv_scale > 0.0 {
                        ((val - bias) * inv_scale).round().clamp(0.0, 255.0) as u32
                    } else {
                        0_u32
                    };
                    packed |= (q & 0xFF) << (lane * 8);
                }
                q_weights[q_base + w_idx] = packed;
            }
        }
    }

    Ok(Q8Group64Packed {
        n,
        k,
        q_weights,
        scales_biases,
    })
}

/// Quantize a row-major `[n, k]` `F16` weight matrix into affine 8-bit group-64
/// packed representation (`k % 64 == 0`).
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `k % 64 != 0`,
/// `weights.len() != n * k`, or any weight is non-finite.
pub fn quantize_q8_group64_f16(weights: &[F16], n: usize, k: usize) -> Result<Q8Group64Packed> {
    let widened: Vec<f32> = weights.iter().map(|&v| v.to_f32()).collect();
    quantize_q8_group64_f32(&widened, n, k)
}

/// Dequantize affine 8-bit group-64 buffers back into a row-major `[n, k]` `f32`
/// weight matrix.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on invalid shape or length.
pub fn dequantize_q8_group64_f32(
    q_weights: &[u32],
    scales_biases: &[u32],
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    validate_q8_matmul_shapes(0, q_weights.len(), scales_biases.len(), 0, 0, n, k)?;
    let groups_per_row = k / Q8_GROUP_SIZE;
    let words_per_row = k / Q8_WEIGHTS_PER_U32;
    let mut out = vec![0.0_f32; n * k];
    for row in 0..n {
        for g in 0..groups_per_row {
            let sb = scales_biases[row * groups_per_row + g];
            #[allow(clippy::cast_possible_truncation)]
            let scale = F16::from_bits((sb & 0xFFFF) as u16).to_f32();
            #[allow(clippy::cast_possible_truncation)]
            let bias = F16::from_bits((sb >> 16) as u16).to_f32();
            let q_base = row * words_per_row + g * (Q8_GROUP_SIZE / Q8_WEIGHTS_PER_U32);
            let out_base = row * k + g * Q8_GROUP_SIZE;
            for w_idx in 0..(Q8_GROUP_SIZE / Q8_WEIGHTS_PER_U32) {
                let packed = q_weights[q_base + w_idx];
                for lane in 0..Q8_WEIGHTS_PER_U32 {
                    let q = (packed >> (lane * 8)) & 0xFF;
                    #[allow(clippy::cast_precision_loss)]
                    let val = (q as f32).mul_add(scale, bias);
                    out[out_base + w_idx * Q8_WEIGHTS_PER_U32 + lane] = val;
                }
            }
        }
    }
    Ok(out)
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
