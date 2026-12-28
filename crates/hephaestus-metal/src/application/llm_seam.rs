//! Provider-owned fused LLM kernel seams for Metal.

use eunomia::F16;
use hephaestus_core::{
    FlashAttentionDecodeOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig, LinearAttentionOps,
    ModRouteConfig, MohHeadExpandConfig, MolHaltStepConfig, QkNormRopeKvWriteConfig,
    QuantizedMatmulOps, QuestSelectConfig, Result, RmsNormOps, RotaryEmbeddingOps,
    RowIndexedDecodeOps, SparseDepthLoopOps, SparseRouterConfig, SparseRouterMlpConfig,
    SparseRouterMlpOps, SparseRouterOps, SwiGluOps,
};
use hephaestus_wgpu::{
    WgpuFlashAttentionDecodeOps, WgpuLinearAttentionOps, WgpuQuantizedMatmulOps, WgpuRmsNormOps,
    WgpuRotaryEmbeddingOps, WgpuRowIndexedDecodeOps, WgpuSparseDepthLoopOps,
    WgpuSparseRouterMlpOps, WgpuSparseRouterOps, WgpuSwiGluOps,
};

use crate::infrastructure::buffer::MetalBuffer;
use crate::infrastructure::device::MetalDevice;

/// Provider-owned implementation of [`hephaestus_core::RmsNormOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalRmsNormOps {
    inner: WgpuRmsNormOps,
}

/// Provider-owned implementation of [`hephaestus_core::RotaryEmbeddingOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalRotaryEmbeddingOps {
    inner: WgpuRotaryEmbeddingOps,
}

/// Provider-owned implementation of [`hephaestus_core::SwiGluOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalSwiGluOps {
    inner: WgpuSwiGluOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::FlashAttentionDecodeOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalFlashAttentionDecodeOps {
    inner: WgpuFlashAttentionDecodeOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::LinearAttentionOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalLinearAttentionOps {
    inner: WgpuLinearAttentionOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::QuantizedMatmulOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalQuantizedMatmulOps {
    inner: WgpuQuantizedMatmulOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::SparseRouterOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalSparseRouterOps {
    inner: WgpuSparseRouterOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::SparseRouterMlpOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalSparseRouterMlpOps {
    inner: WgpuSparseRouterMlpOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::SparseDepthLoopOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalSparseDepthLoopOps {
    inner: WgpuSparseDepthLoopOps,
}

/// Provider-owned implementation of
/// [`hephaestus_core::RowIndexedDecodeOps`] for Metal.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalRowIndexedDecodeOps {
    inner: WgpuRowIndexedDecodeOps,
}

macro_rules! impl_metal_llm_ops {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RmsNormOps<MetalDevice, $ty> for MetalRmsNormOps {
                fn rms_norm_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    weight: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    self.inner.rms_norm_into(
                        device.wgpu_device(),
                        &x.inner,
                        &weight.inner,
                        &out.inner,
                        rows,
                        hidden,
                        eps,
                    )
                }

                fn rms_norm_offset_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    x_offset: usize,
                    weight: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    self.inner.rms_norm_offset_into(
                        device.wgpu_device(),
                        &x.inner,
                        x_offset,
                        &weight.inner,
                        &out.inner,
                        rows,
                        hidden,
                        eps,
                    )
                }

                fn rms_norm_residual_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    residual: &MetalBuffer<$ty>,
                    weight: &MetalBuffer<$ty>,
                    out_sum: &MetalBuffer<$ty>,
                    out_norm: &MetalBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    self.inner.rms_norm_residual_into(
                        device.wgpu_device(),
                        &x.inner,
                        &residual.inner,
                        &weight.inner,
                        &out_sum.inner,
                        &out_norm.inner,
                        rows,
                        hidden,
                        eps,
                    )
                }
            }

            impl RotaryEmbeddingOps<MetalDevice, $ty> for MetalRotaryEmbeddingOps {
                fn rope_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    cos: &MetalBuffer<$ty>,
                    sin: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    batch: usize,
                    heads: usize,
                    seq_len: usize,
                    head_dim: usize,
                    pos_offset: usize,
                ) -> Result<()> {
                    self.inner.rope_into(
                        device.wgpu_device(),
                        &x.inner,
                        &cos.inner,
                        &sin.inner,
                        &out.inner,
                        batch,
                        heads,
                        seq_len,
                        head_dim,
                        pos_offset,
                    )
                }

                fn qk_norm_rope_kv_write_into(
                    &self,
                    device: &MetalDevice,
                    qkv: &MetalBuffer<$ty>,
                    q_norm_weight: &MetalBuffer<$ty>,
                    k_norm_weight: &MetalBuffer<$ty>,
                    cos: &MetalBuffer<$ty>,
                    sin: &MetalBuffer<$ty>,
                    q_out: &MetalBuffer<$ty>,
                    k_cache: &MetalBuffer<$ty>,
                    v_cache: &MetalBuffer<$ty>,
                    cfg: QkNormRopeKvWriteConfig,
                ) -> Result<()> {
                    self.inner.qk_norm_rope_kv_write_into(
                        device.wgpu_device(),
                        &qkv.inner,
                        &q_norm_weight.inner,
                        &k_norm_weight.inner,
                        &cos.inner,
                        &sin.inner,
                        &q_out.inner,
                        &k_cache.inner,
                        &v_cache.inner,
                        cfg,
                    )
                }

                fn q_norm_rope_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    q_norm_weight: &MetalBuffer<$ty>,
                    cos: &MetalBuffer<$ty>,
                    sin: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    batch: usize,
                    n_q: usize,
                    seq_len: usize,
                    d_head: usize,
                    pos_offset: usize,
                    eps: f32,
                    apply_q_norm: bool,
                ) -> Result<()> {
                    self.inner.q_norm_rope_into(
                        device.wgpu_device(),
                        &q.inner,
                        &q_norm_weight.inner,
                        &cos.inner,
                        &sin.inner,
                        &out.inner,
                        batch,
                        n_q,
                        seq_len,
                        d_head,
                        pos_offset,
                        eps,
                        apply_q_norm,
                    )
                }
            }

            impl QuantizedMatmulOps<MetalDevice, $ty> for MetalQuantizedMatmulOps {
                fn q4_matmul_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    q_weights: &MetalBuffer<u32>,
                    scales_biases: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    self.inner.q4_matmul_into(
                        device.wgpu_device(),
                        &a.inner,
                        &q_weights.inner,
                        &scales_biases.inner,
                        &out.inner,
                        m,
                        n,
                        k,
                    )
                }

                fn q4_gate_up_swiglu_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    gate_q: &MetalBuffer<u32>,
                    gate_sb: &MetalBuffer<u32>,
                    up_q: &MetalBuffer<u32>,
                    up_sb: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    self.inner.q4_gate_up_swiglu_into(
                        device.wgpu_device(),
                        &a.inner,
                        &gate_q.inner,
                        &gate_sb.inner,
                        &up_q.inner,
                        &up_sb.inner,
                        &out.inner,
                        m,
                        n,
                        k,
                    )
                }

                fn q8_matmul_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    q_weights: &MetalBuffer<u32>,
                    scales_biases: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    self.inner.q8_matmul_into(
                        device.wgpu_device(),
                        &a.inner,
                        &q_weights.inner,
                        &scales_biases.inner,
                        &out.inner,
                        m,
                        n,
                        k,
                    )
                }

                fn q8_gate_up_swiglu_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    gate_q: &MetalBuffer<u32>,
                    gate_sb: &MetalBuffer<u32>,
                    up_q: &MetalBuffer<u32>,
                    up_sb: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    self.inner.q8_gate_up_swiglu_into(
                        device.wgpu_device(),
                        &a.inner,
                        &gate_q.inner,
                        &gate_sb.inner,
                        &up_q.inner,
                        &up_sb.inner,
                        &out.inner,
                        m,
                        n,
                        k,
                    )
                }

                fn q4_moe_gate_up_swiglu_indexed_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    expert_indices: &MetalBuffer<u32>,
                    gate_q: &MetalBuffer<u32>,
                    gate_sb: &MetalBuffer<u32>,
                    up_q: &MetalBuffer<u32>,
                    up_sb: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    self.inner.q4_moe_gate_up_swiglu_indexed_into(
                        device.wgpu_device(),
                        &a.inner,
                        &expert_indices.inner,
                        &gate_q.inner,
                        &gate_sb.inner,
                        &up_q.inner,
                        &up_sb.inner,
                        &out.inner,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                    )
                }

                fn q4_moe_down_reduce_indexed_into(
                    &self,
                    device: &MetalDevice,
                    mlp_in: &MetalBuffer<$ty>,
                    expert_indices: &MetalBuffer<u32>,
                    expert_weights: &MetalBuffer<f32>,
                    down_q: &MetalBuffer<u32>,
                    down_sb: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                    accumulate: bool,
                ) -> Result<()> {
                    self.inner.q4_moe_down_reduce_indexed_into(
                        device.wgpu_device(),
                        &mlp_in.inner,
                        &expert_indices.inner,
                        &expert_weights.inner,
                        &down_q.inner,
                        &down_sb.inner,
                        &out.inner,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                        accumulate,
                    )
                }

                fn q8_moe_gate_up_swiglu_indexed_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    expert_indices: &MetalBuffer<u32>,
                    gate_q: &MetalBuffer<u32>,
                    gate_sb: &MetalBuffer<u32>,
                    up_q: &MetalBuffer<u32>,
                    up_sb: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    self.inner.q8_moe_gate_up_swiglu_indexed_into(
                        device.wgpu_device(),
                        &a.inner,
                        &expert_indices.inner,
                        &gate_q.inner,
                        &gate_sb.inner,
                        &up_q.inner,
                        &up_sb.inner,
                        &out.inner,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                    )
                }

                fn q8_moe_down_reduce_indexed_into(
                    &self,
                    device: &MetalDevice,
                    mlp_in: &MetalBuffer<$ty>,
                    expert_indices: &MetalBuffer<u32>,
                    expert_weights: &MetalBuffer<f32>,
                    down_q: &MetalBuffer<u32>,
                    down_sb: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                    accumulate: bool,
                ) -> Result<()> {
                    self.inner.q8_moe_down_reduce_indexed_into(
                        device.wgpu_device(),
                        &mlp_in.inner,
                        &expert_indices.inner,
                        &expert_weights.inner,
                        &down_q.inner,
                        &down_sb.inner,
                        &out.inner,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                        accumulate,
                    )
                }

                fn q4_matmul_head_masked_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    q_weights: &MetalBuffer<u32>,
                    scales_biases: &MetalBuffer<u32>,
                    head_weights: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                ) -> Result<()> {
                    self.inner.q4_matmul_head_masked_into(
                        device.wgpu_device(),
                        &a.inner,
                        &q_weights.inner,
                        &scales_biases.inner,
                        &head_weights.inner,
                        &out.inner,
                        m,
                        n,
                        k,
                        n_heads,
                        d_head,
                        mask_output_heads,
                    )
                }

                fn q8_matmul_head_masked_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    q_weights: &MetalBuffer<u32>,
                    scales_biases: &MetalBuffer<u32>,
                    head_weights: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                ) -> Result<()> {
                    self.inner.q8_matmul_head_masked_into(
                        device.wgpu_device(),
                        &a.inner,
                        &q_weights.inner,
                        &scales_biases.inner,
                        &head_weights.inner,
                        &out.inner,
                        m,
                        n,
                        k,
                        n_heads,
                        d_head,
                        mask_output_heads,
                    )
                }
            }

            impl SwiGluOps<MetalDevice, $ty> for MetalSwiGluOps {
                fn swiglu_into(
                    &self,
                    device: &MetalDevice,
                    gate: &MetalBuffer<$ty>,
                    up: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    len: usize,
                ) -> Result<()> {
                    self.inner.swiglu_into(
                        device.wgpu_device(),
                        &gate.inner,
                        &up.inner,
                        &out.inner,
                        len,
                    )
                }
            }

            impl FlashAttentionDecodeOps<MetalDevice, $ty> for MetalFlashAttentionDecodeOps {
                fn flash_decode_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k: &MetalBuffer<$ty>,
                    v: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                ) -> Result<()> {
                    self.inner.flash_decode_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k.inner,
                        &v.inner,
                        &out.inner,
                        cfg,
                    )
                }

                fn flash_decode_paged_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k_blocks: &MetalBuffer<$ty>,
                    v_blocks: &MetalBuffer<$ty>,
                    block_indices: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    blocks_per_head: usize,
                    block_size: usize,
                    total_valid_tokens: usize,
                ) -> Result<()> {
                    self.inner.flash_decode_paged_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k_blocks.inner,
                        &v_blocks.inner,
                        &block_indices.inner,
                        &out.inner,
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_valid_tokens,
                    )
                }

                fn flash_decode_two_tier_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k1: &MetalBuffer<$ty>,
                    v1: &MetalBuffer<$ty>,
                    k2: &MetalBuffer<$ty>,
                    v2: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    kv2_stride: usize,
                    kv2_len: usize,
                ) -> Result<()> {
                    self.inner.flash_decode_two_tier_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k1.inner,
                        &v1.inner,
                        &k2.inner,
                        &v2.inner,
                        &out.inner,
                        cfg,
                        kv2_stride,
                        kv2_len,
                    )
                }

                fn flash_decode_paged_two_tier_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k_blocks: &MetalBuffer<$ty>,
                    v_blocks: &MetalBuffer<$ty>,
                    block_indices: &MetalBuffer<u32>,
                    k_tail: &MetalBuffer<$ty>,
                    v_tail: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    blocks_per_head: usize,
                    block_size: usize,
                    total_paged_tokens: usize,
                    tail_stride: usize,
                    tail_len: usize,
                ) -> Result<()> {
                    self.inner.flash_decode_paged_two_tier_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k_blocks.inner,
                        &v_blocks.inner,
                        &block_indices.inner,
                        &k_tail.inner,
                        &v_tail.inner,
                        &out.inner,
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_paged_tokens,
                        tail_stride,
                        tail_len,
                    )
                }

                fn quest_select_blocks_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k_min: &MetalBuffer<$ty>,
                    k_max: &MetalBuffer<$ty>,
                    out_indices: &MetalBuffer<u32>,
                    cfg: QuestSelectConfig,
                ) -> Result<()> {
                    self.inner.quest_select_blocks_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k_min.inner,
                        &k_max.inner,
                        &out_indices.inner,
                        cfg,
                    )
                }

                fn flash_decode_multi_query_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k: &MetalBuffer<$ty>,
                    v: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    self.inner.flash_decode_multi_query_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k.inner,
                        &v.inner,
                        &out.inner,
                        cfg,
                        seq_q,
                    )
                }

                fn flash_decode_head_masked_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k: &MetalBuffer<$ty>,
                    v: &MetalBuffer<$ty>,
                    head_weights: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                ) -> Result<()> {
                    self.inner.flash_decode_head_masked_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k.inner,
                        &v.inner,
                        &head_weights.inner,
                        &out.inner,
                        cfg,
                    )
                }

                fn flash_decode_multi_query_head_masked_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k: &MetalBuffer<$ty>,
                    v: &MetalBuffer<$ty>,
                    head_weights: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    self.inner.flash_decode_multi_query_head_masked_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k.inner,
                        &v.inner,
                        &head_weights.inner,
                        &out.inner,
                        cfg,
                        seq_q,
                    )
                }

                fn flash_decode_multi_query_bidirectional_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k: &MetalBuffer<$ty>,
                    v: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    self.inner.flash_decode_multi_query_bidirectional_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k.inner,
                        &v.inner,
                        &out.inner,
                        cfg,
                        seq_q,
                    )
                }

                fn flash_decode_multi_query_head_masked_bidirectional_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k: &MetalBuffer<$ty>,
                    v: &MetalBuffer<$ty>,
                    head_weights: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    self.inner
                        .flash_decode_multi_query_head_masked_bidirectional_into(
                            device.wgpu_device(),
                            &q.inner,
                            &k.inner,
                            &v.inner,
                            &head_weights.inner,
                            &out.inner,
                            cfg,
                            seq_q,
                        )
                }
            }

            impl SparseRouterOps<MetalDevice, $ty> for MetalSparseRouterOps {
                fn sparse_router_topk_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    pre_norm_weight: &MetalBuffer<$ty>,
                    gate_w: &MetalBuffer<f32>,
                    load_balance_bias: &MetalBuffer<f32>,
                    out_indices: &MetalBuffer<u32>,
                    out_weights: &MetalBuffer<f32>,
                    cfg: SparseRouterConfig,
                ) -> Result<()> {
                    self.inner.sparse_router_topk_into(
                        device.wgpu_device(),
                        &x.inner,
                        &pre_norm_weight.inner,
                        &gate_w.inner,
                        &load_balance_bias.inner,
                        &out_indices.inner,
                        &out_weights.inner,
                        cfg,
                    )
                }

                fn moh_router_weights_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    pre_norm_weight: &MetalBuffer<$ty>,
                    gate_w: &MetalBuffer<f32>,
                    load_balance_bias: &MetalBuffer<f32>,
                    out_head_weights: &MetalBuffer<$ty>,
                    router_cfg: SparseRouterConfig,
                    moh_cfg: MohHeadExpandConfig,
                ) -> Result<()> {
                    self.inner.moh_router_weights_into(
                        device.wgpu_device(),
                        &x.inner,
                        &pre_norm_weight.inner,
                        &gate_w.inner,
                        &load_balance_bias.inner,
                        &out_head_weights.inner,
                        router_cfg,
                        moh_cfg,
                    )
                }
            }

            impl SparseRouterMlpOps<MetalDevice, $ty> for MetalSparseRouterMlpOps {
                fn sparse_router_mlp_topk_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    pre_norm_weight: &MetalBuffer<$ty>,
                    w1: &MetalBuffer<f32>,
                    b1: &MetalBuffer<f32>,
                    w2: &MetalBuffer<f32>,
                    b2: &MetalBuffer<f32>,
                    load_balance_bias: &MetalBuffer<f32>,
                    out_indices: &MetalBuffer<u32>,
                    out_weights: &MetalBuffer<f32>,
                    cfg: SparseRouterMlpConfig,
                ) -> Result<()> {
                    self.inner.sparse_router_mlp_topk_into(
                        device.wgpu_device(),
                        &x.inner,
                        &pre_norm_weight.inner,
                        &w1.inner,
                        &b1.inner,
                        &w2.inner,
                        &b2.inner,
                        &load_balance_bias.inner,
                        &out_indices.inner,
                        &out_weights.inner,
                        cfg,
                    )
                }

                fn moh_router_mlp_weights_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    pre_norm_weight: &MetalBuffer<$ty>,
                    w1: &MetalBuffer<f32>,
                    b1: &MetalBuffer<f32>,
                    w2: &MetalBuffer<f32>,
                    b2: &MetalBuffer<f32>,
                    load_balance_bias: &MetalBuffer<f32>,
                    out_head_weights: &MetalBuffer<$ty>,
                    cfg: SparseRouterMlpConfig,
                    moh_cfg: MohHeadExpandConfig,
                ) -> Result<()> {
                    self.inner.moh_router_mlp_weights_into(
                        device.wgpu_device(),
                        &x.inner,
                        &pre_norm_weight.inner,
                        &w1.inner,
                        &b1.inner,
                        &w2.inner,
                        &b2.inner,
                        &load_balance_bias.inner,
                        &out_head_weights.inner,
                        cfg,
                        moh_cfg,
                    )
                }
            }

            impl SparseDepthLoopOps<MetalDevice, $ty> for MetalSparseDepthLoopOps {
                fn mol_halt_step_into(
                    &self,
                    device: &MetalDevice,
                    h_in: &MetalBuffer<$ty>,
                    pre_norm_weight: &MetalBuffer<$ty>,
                    gate_w: &MetalBuffer<f32>,
                    gate_b: f32,
                    remain: &MetalBuffer<f32>,
                    cum_halt: &MetalBuffer<f32>,
                    active_mask: &MetalBuffer<u32>,
                    mol_weighted: &MetalBuffer<$ty>,
                    out_active_rows: &MetalBuffer<u32>,
                    out_active_count: &MetalBuffer<u32>,
                    cfg: MolHaltStepConfig,
                ) -> Result<()> {
                    self.inner.mol_halt_step_into(
                        device.wgpu_device(),
                        &h_in.inner,
                        &pre_norm_weight.inner,
                        &gate_w.inner,
                        gate_b,
                        &remain.inner,
                        &cum_halt.inner,
                        &active_mask.inner,
                        &mol_weighted.inner,
                        &out_active_rows.inner,
                        &out_active_count.inner,
                        cfg,
                    )
                }

                fn mod_route_tokens_into(
                    &self,
                    device: &MetalDevice,
                    x: &MetalBuffer<$ty>,
                    pre_norm_weight: &MetalBuffer<$ty>,
                    router_w: &MetalBuffer<f32>,
                    router_b: f32,
                    parent_active_mask: &MetalBuffer<u32>,
                    out_selected_rows: &MetalBuffer<u32>,
                    out_selected_weights: &MetalBuffer<f32>,
                    out_active_count: &MetalBuffer<u32>,
                    cfg: ModRouteConfig,
                ) -> Result<()> {
                    self.inner.mod_route_tokens_into(
                        device.wgpu_device(),
                        &x.inner,
                        &pre_norm_weight.inner,
                        &router_w.inner,
                        router_b,
                        &parent_active_mask.inner,
                        &out_selected_rows.inner,
                        &out_selected_weights.inner,
                        &out_active_count.inner,
                        cfg,
                    )
                }

                fn gather_rows_into(
                    &self,
                    device: &MetalDevice,
                    src: &MetalBuffer<$ty>,
                    row_ids: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    dst: &MetalBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                ) -> Result<()> {
                    self.inner.gather_rows_into(
                        device.wgpu_device(),
                        &src.inner,
                        &row_ids.inner,
                        &active_count.inner,
                        &dst.inner,
                        max_rows,
                        hidden,
                    )
                }

                fn scatter_add_weighted_rows_into(
                    &self,
                    device: &MetalDevice,
                    src_delta: &MetalBuffer<$ty>,
                    row_ids: &MetalBuffer<u32>,
                    row_weights: &MetalBuffer<f32>,
                    active_count: &MetalBuffer<u32>,
                    dst: &MetalBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                ) -> Result<()> {
                    self.inner.scatter_add_weighted_rows_into(
                        device.wgpu_device(),
                        &src_delta.inner,
                        &row_ids.inner,
                        &row_weights.inner,
                        &active_count.inner,
                        &dst.inner,
                        max_rows,
                        hidden,
                    )
                }

                fn init_mol_state_into(
                    &self,
                    device: &MetalDevice,
                    remain: &MetalBuffer<f32>,
                    cum_halt: &MetalBuffer<f32>,
                    active_mask: &MetalBuffer<u32>,
                    active_rows: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    batch: usize,
                ) -> Result<()> {
                    <hephaestus_wgpu::WgpuSparseDepthLoopOps as SparseDepthLoopOps<
                        hephaestus_wgpu::WgpuDevice,
                        $ty,
                    >>::init_mol_state_into(
                        &self.inner,
                        device.wgpu_device(),
                        &remain.inner,
                        &cum_halt.inner,
                        &active_mask.inner,
                        &active_rows.inner,
                        &active_count.inner,
                        batch,
                    )
                }

                fn scatter_add_weighted_scaled_rows_into(
                    &self,
                    device: &MetalDevice,
                    src_delta: &MetalBuffer<$ty>,
                    row_ids: &MetalBuffer<u32>,
                    row_weights: &MetalBuffer<f32>,
                    active_count: &MetalBuffer<u32>,
                    dst: &MetalBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                    scale: f32,
                ) -> Result<()> {
                    self.inner.scatter_add_weighted_scaled_rows_into(
                        device.wgpu_device(),
                        &src_delta.inner,
                        &row_ids.inner,
                        &row_weights.inner,
                        &active_count.inner,
                        &dst.inner,
                        max_rows,
                        hidden,
                        scale,
                    )
                }
            }

            impl RowIndexedDecodeOps<MetalDevice, $ty> for MetalRowIndexedDecodeOps {
                fn flash_decode_row_indexed_into(
                    &self,
                    device: &MetalDevice,
                    q: &MetalBuffer<$ty>,
                    k_cache: &MetalBuffer<$ty>,
                    v_cache: &MetalBuffer<$ty>,
                    head_weights: &MetalBuffer<$ty>,
                    row_ids: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    max_rows: usize,
                    hm_cfg: HeadMaskedFlashDecodeConfig,
                    head_masked: bool,
                ) -> Result<()> {
                    self.inner.flash_decode_row_indexed_into(
                        device.wgpu_device(),
                        &q.inner,
                        &k_cache.inner,
                        &v_cache.inner,
                        &head_weights.inner,
                        &row_ids.inner,
                        &active_count.inner,
                        &out.inner,
                        max_rows,
                        hm_cfg,
                        head_masked,
                    )
                }

                fn quant_matmul_active_rows_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    q_weights: &MetalBuffer<u32>,
                    scales_biases: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    max_rows: usize,
                    n: usize,
                    k: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    self.inner.quant_matmul_active_rows_into(
                        device.wgpu_device(),
                        &a.inner,
                        &q_weights.inner,
                        &scales_biases.inner,
                        &active_count.inner,
                        &out.inner,
                        max_rows,
                        n,
                        k,
                        is_q8,
                    )
                }

                fn quant_matmul_head_masked_active_rows_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    q_weights: &MetalBuffer<u32>,
                    scales_biases: &MetalBuffer<u32>,
                    head_weights: &MetalBuffer<$ty>,
                    active_count: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    max_rows: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                    is_q8: bool,
                ) -> Result<()> {
                    self.inner.quant_matmul_head_masked_active_rows_into(
                        device.wgpu_device(),
                        &a.inner,
                        &q_weights.inner,
                        &scales_biases.inner,
                        &head_weights.inner,
                        &active_count.inner,
                        &out.inner,
                        max_rows,
                        n,
                        k,
                        n_heads,
                        d_head,
                        mask_output_heads,
                        is_q8,
                    )
                }

                fn quant_gate_up_swiglu_active_rows_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    gate_q: &MetalBuffer<u32>,
                    gate_sb: &MetalBuffer<u32>,
                    up_q: &MetalBuffer<u32>,
                    up_sb: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    max_rows: usize,
                    inter: usize,
                    hidden: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    self.inner.quant_gate_up_swiglu_active_rows_into(
                        device.wgpu_device(),
                        &a.inner,
                        &gate_q.inner,
                        &gate_sb.inner,
                        &up_q.inner,
                        &up_sb.inner,
                        &active_count.inner,
                        &out.inner,
                        max_rows,
                        inter,
                        hidden,
                        is_q8,
                    )
                }

                fn quant_moe_gate_up_swiglu_active_rows_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    expert_indices: &MetalBuffer<u32>,
                    gate_q: &MetalBuffer<u32>,
                    gate_sb: &MetalBuffer<u32>,
                    up_q: &MetalBuffer<u32>,
                    up_sb: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    max_rows: usize,
                    num_experts: usize,
                    top_k: usize,
                    inter: usize,
                    hidden: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    self.inner.quant_moe_gate_up_swiglu_active_rows_into(
                        device.wgpu_device(),
                        &a.inner,
                        &expert_indices.inner,
                        &gate_q.inner,
                        &gate_sb.inner,
                        &up_q.inner,
                        &up_sb.inner,
                        &active_count.inner,
                        &out.inner,
                        max_rows,
                        num_experts,
                        top_k,
                        inter,
                        hidden,
                        is_q8,
                    )
                }

                fn quant_moe_down_reduce_active_rows_into(
                    &self,
                    device: &MetalDevice,
                    mlp_in: &MetalBuffer<$ty>,
                    expert_indices: &MetalBuffer<u32>,
                    expert_weights: &MetalBuffer<f32>,
                    down_q: &MetalBuffer<u32>,
                    down_sb: &MetalBuffer<u32>,
                    active_count: &MetalBuffer<u32>,
                    out: &MetalBuffer<$ty>,
                    max_rows: usize,
                    num_experts: usize,
                    top_k: usize,
                    hidden: usize,
                    inter: usize,
                    accumulate: bool,
                    is_q8: bool,
                ) -> Result<()> {
                    self.inner.quant_moe_down_reduce_active_rows_into(
                        device.wgpu_device(),
                        &mlp_in.inner,
                        &expert_indices.inner,
                        &expert_weights.inner,
                        &down_q.inner,
                        &down_sb.inner,
                        &active_count.inner,
                        &out.inner,
                        max_rows,
                        num_experts,
                        top_k,
                        hidden,
                        inter,
                        accumulate,
                        is_q8,
                    )
                }
            }

            impl LinearAttentionOps<MetalDevice, $ty> for MetalLinearAttentionOps {
                fn invert_unit_lower_tri_into(
                    &self,
                    device: &MetalDevice,
                    a: &MetalBuffer<$ty>,
                    out: &MetalBuffer<$ty>,
                    batch: usize,
                    n: usize,
                ) -> Result<()> {
                    self.inner.invert_unit_lower_tri_into(
                        device.wgpu_device(),
                        &a.inner,
                        &out.inner,
                        batch,
                        n,
                    )
                }
            }
        )+
    };
}

impl_metal_llm_ops!(f32, F16);
