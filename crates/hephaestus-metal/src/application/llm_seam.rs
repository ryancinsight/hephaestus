//! Provider-owned fused LLM kernel seams for Metal.

use eunomia::F16;
use hephaestus_core::{
    FlashAttentionDecodeOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig, LinearAttentionOps,
    MohHeadExpandConfig, QkNormRopeKvWriteConfig, QuantizedMatmulOps, QuestSelectConfig, Result,
    RmsNormOps, RotaryEmbeddingOps, SparseRouterConfig, SparseRouterOps, SwiGluOps,
};
use hephaestus_wgpu::{
    WgpuFlashAttentionDecodeOps, WgpuLinearAttentionOps, WgpuQuantizedMatmulOps, WgpuRmsNormOps,
    WgpuRotaryEmbeddingOps, WgpuSparseRouterOps, WgpuSwiGluOps,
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
