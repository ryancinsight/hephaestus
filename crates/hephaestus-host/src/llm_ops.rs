//! Host reference implementors of [`hephaestus_core::RmsNormOps`],
//! [`hephaestus_core::RotaryEmbeddingOps`], and [`hephaestus_core::SwiGluOps`]
//! for `f32` and `eunomia::F16` using `f32` math.

use eunomia::F16;
use hephaestus_core::{
    Result, RmsNormOps, RotaryEmbeddingOps, SwiGluOps, validate_rms_norm_shape,
    validate_rope_shape, validate_swiglu_shape,
};

use crate::{HostBuffer, HostDevice};

trait HostLlmFloat: eunomia::Pod + Copy {
    fn to_f32_val(self) -> f32;
    fn from_f32_val(v: f32) -> Self;
}

impl HostLlmFloat for f32 {
    #[inline]
    fn to_f32_val(self) -> f32 {
        self
    }

    #[inline]
    fn from_f32_val(v: f32) -> Self {
        v
    }
}

impl HostLlmFloat for F16 {
    #[inline]
    fn to_f32_val(self) -> f32 {
        self.to_f32()
    }

    #[inline]
    fn from_f32_val(v: f32) -> Self {
        Self::from_f32(v)
    }
}

/// Host reference implementation of [`hephaestus_core::RmsNormOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostRmsNormOps;

/// Host reference implementation of [`hephaestus_core::RotaryEmbeddingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostRotaryEmbeddingOps;

/// Host reference implementation of [`hephaestus_core::SwiGluOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostSwiGluOps;

fn rms_norm_host<T: HostLlmFloat>(
    x: &HostBuffer<T>,
    weight: &HostBuffer<T>,
    out: &HostBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    let x_vals: Vec<f32> = x.read().iter().copied().map(T::to_f32_val).collect();
    let w_vals: Vec<f32> = weight.read().iter().copied().map(T::to_f32_val).collect();
    let out_len = out.read().len();
    validate_rms_norm_shape(x_vals.len(), w_vals.len(), out_len, rows, hidden, eps)?;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let mut out_guard = out.write();
    for r in 0..rows {
        let base = r * hidden;
        let sum_sq: f32 = x_vals[base..base + hidden].iter().map(|v| v * v).sum();
        let scale = 1.0_f32 / (sum_sq / hidden as f32 + eps).sqrt();
        for d in 0..hidden {
            out_guard[base + d] = T::from_f32_val(x_vals[base + d] * scale * w_vals[d]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rope_host<T: HostLlmFloat>(
    x: &HostBuffer<T>,
    cos: &HostBuffer<T>,
    sin: &HostBuffer<T>,
    out: &HostBuffer<T>,
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    let x_vals: Vec<f32> = x.read().iter().copied().map(T::to_f32_val).collect();
    let c_vals: Vec<f32> = cos.read().iter().copied().map(T::to_f32_val).collect();
    let s_vals: Vec<f32> = sin.read().iter().copied().map(T::to_f32_val).collect();
    let out_len = out.read().len();
    let total_pairs = validate_rope_shape(
        x_vals.len(),
        c_vals.len(),
        s_vals.len(),
        out_len,
        batch,
        heads,
        seq_len,
        head_dim,
        pos_offset,
    )?;
    if total_pairs == 0 {
        return Ok(());
    }
    let half = head_dim / 2;
    let mut out_guard = out.write();
    for bh in 0..(batch * heads) {
        for s in 0..seq_len {
            let row_base = (bh * seq_len + s) * head_dim;
            let tbl_base = (pos_offset + s) * half;
            for d in 0..half {
                let x0 = x_vals[row_base + d];
                let x1 = x_vals[row_base + d + half];
                let c = c_vals[tbl_base + d];
                let sn = s_vals[tbl_base + d];
                out_guard[row_base + d] = T::from_f32_val(x0 * c - x1 * sn);
                out_guard[row_base + d + half] = T::from_f32_val(x0 * sn + x1 * c);
            }
        }
    }
    Ok(())
}

fn swiglu_host<T: HostLlmFloat>(
    gate: &HostBuffer<T>,
    up: &HostBuffer<T>,
    out: &HostBuffer<T>,
    len: usize,
) -> Result<()> {
    let g_vals: Vec<f32> = gate.read().iter().copied().map(T::to_f32_val).collect();
    let u_vals: Vec<f32> = up.read().iter().copied().map(T::to_f32_val).collect();
    let out_len = out.read().len();
    validate_swiglu_shape(g_vals.len(), u_vals.len(), out_len, len)?;
    if len == 0 {
        return Ok(());
    }
    let mut out_guard = out.write();
    for i in 0..len {
        let g = g_vals[i];
        let e = (-g.abs()).exp();
        let sig = if g >= 0.0 {
            1.0 / (1.0 + e)
        } else {
            e / (1.0 + e)
        };
        let silu = if g < -f32::MAX { -0.0 } else { g * sig };
        out_guard[i] = T::from_f32_val(silu * u_vals[i]);
    }
    Ok(())
}

macro_rules! impl_host_llm_ops {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RmsNormOps<HostDevice, $ty> for HostRmsNormOps {
                fn rms_norm_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    weight: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    rms_norm_host(x, weight, out, rows, hidden, eps)
                }
            }

            impl RotaryEmbeddingOps<HostDevice, $ty> for HostRotaryEmbeddingOps {
                fn rope_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    cos: &HostBuffer<$ty>,
                    sin: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    batch: usize,
                    heads: usize,
                    seq_len: usize,
                    head_dim: usize,
                    pos_offset: usize,
                ) -> Result<()> {
                    rope_host(x, cos, sin, out, batch, heads, seq_len, head_dim, pos_offset)
                }
            }

            impl SwiGluOps<HostDevice, $ty> for HostSwiGluOps {
                fn swiglu_into(
                    &self,
                    _device: &HostDevice,
                    gate: &HostBuffer<$ty>,
                    up: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    len: usize,
                ) -> Result<()> {
                    swiglu_host(gate, up, out, len)
                }
            }
        )+
    };
}

impl_host_llm_ops!(f32, F16);
