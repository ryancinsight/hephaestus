//! Provider-owned fused LLM kernel seams for Metal.

use eunomia::F16;
use hephaestus_core::{Result, RmsNormOps, RotaryEmbeddingOps, SwiGluOps};
use hephaestus_wgpu::{WgpuRmsNormOps, WgpuRotaryEmbeddingOps, WgpuSwiGluOps};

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
        )+
    };
}

impl_metal_llm_ops!(f32, F16);
