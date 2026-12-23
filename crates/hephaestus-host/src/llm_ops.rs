//! Host reference implementors of [`hephaestus_core::RmsNormOps`],
//! [`hephaestus_core::RotaryEmbeddingOps`], and [`hephaestus_core::SwiGluOps`]
//! for `f32` and `eunomia::F16` using `f32` math.

use eunomia::F16;
use hephaestus_core::{
    FlashAttentionDecodeOps, FlashDecodeConfig, HephaestusError, Result, RmsNormOps,
    RotaryEmbeddingOps, SwiGluOps, validate_flash_decode_config,
    validate_flash_decode_paged_config, validate_flash_decode_paged_two_tier_config,
    validate_flash_decode_two_tier_config, validate_rms_norm_offset_shape, validate_rms_norm_shape,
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

/// Host reference implementation of [`hephaestus_core::FlashAttentionDecodeOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostFlashAttentionDecodeOps;

fn rms_norm_offset_host<T: HostLlmFloat>(
    x: &HostBuffer<T>,
    x_offset: usize,
    weight: &HostBuffer<T>,
    out: &HostBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if weight.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rms_norm output buffer must not alias weight buffer".to_string(),
        });
    }
    if x_offset > 0 && x.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rms_norm_offset_into does not support in-place aliasing when x_offset > 0"
                .to_string(),
        });
    }
    let x_vals: Vec<f32> = x.read().iter().copied().map(T::to_f32_val).collect();
    let w_vals: Vec<f32> = weight.read().iter().copied().map(T::to_f32_val).collect();
    let out_len = out.read().len();
    validate_rms_norm_offset_shape(
        x_vals.len(),
        x_offset,
        w_vals.len(),
        out_len,
        rows,
        hidden,
        eps,
    )?;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let mut out_guard = out.write();
    for r in 0..rows {
        let out_base = r * hidden;
        let x_base = x_offset + out_base;
        let sum_sq: f32 = x_vals[x_base..x_base + hidden].iter().map(|v| v * v).sum();
        let scale = 1.0_f32 / (sum_sq / hidden as f32 + eps).sqrt();
        for d in 0..hidden {
            out_guard[out_base + d] = T::from_f32_val(x_vals[x_base + d] * scale * w_vals[d]);
        }
    }
    Ok(())
}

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

#[allow(clippy::too_many_arguments)]
fn flash_decode_host<T: HostLlmFloat>(
    q: &HostBuffer<T>,
    k: &HostBuffer<T>,
    v: &HostBuffer<T>,
    block_indices: Option<&HostBuffer<u32>>,
    out: &HostBuffer<T>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    effective_len: usize,
) -> Result<()> {
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    let q_vals: Vec<f32> = q.read().iter().copied().map(T::to_f32_val).collect();
    let k_vals: Vec<f32> = k.read().iter().copied().map(T::to_f32_val).collect();
    let v_vals: Vec<f32> = v.read().iter().copied().map(T::to_f32_val).collect();
    let bt_vals = block_indices.map(|bt| bt.read().clone());
    let sink_end = cfg.num_sink_tokens.min(effective_len);
    let win_start = match cfg.window_size {
        Some(w) => effective_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + effective_len.saturating_sub(win_start);
    let n_rep = cfg.n_q / cfg.n_kv;
    let mut out_guard = out.write();
    out_guard.fill(T::from_f32_val(0.0));
    if total_visible == 0 {
        return Ok(());
    }
    let mut scores = Vec::with_capacity(total_visible);
    let mut acc = vec![0.0_f32; cfg.d_head];
    for b in 0..cfg.batch {
        for q_head in 0..cfg.n_q {
            let kv_head = q_head / n_rep;
            let qo_base = (b * cfg.n_q + q_head) * cfg.d_head;
            let kv_base = (b * cfg.n_kv + kv_head) * cfg.kv_stride * cfg.d_head;
            let bt_base = (b * cfg.n_kv + kv_head) * blocks_per_head;
            scores.clear();
            let mut max_s = f32::NEG_INFINITY;
            for vi in 0..total_visible {
                let pos = if vi < sink_end {
                    vi
                } else {
                    win_start + (vi - sink_end)
                };
                let phys_pos = if let Some(ref bt) = bt_vals {
                    let block_slot = pos / block_size;
                    let off_in_block = pos % block_size;
                    let bt_idx = bt_base.checked_add(block_slot).ok_or_else(|| {
                        HephaestusError::InvalidConfiguration {
                            message: "flash_decode_paged block table index overflow".to_string(),
                        }
                    })?;
                    let phys_block =
                        *bt.get(bt_idx)
                            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                                message: format!(
                                    "flash_decode_paged block table index {bt_idx} out of bounds (len {})",
                                    bt.len()
                                ),
                            })? as usize;
                    let p = phys_block
                        .checked_mul(block_size)
                        .and_then(|v| v.checked_add(off_in_block))
                        .ok_or_else(|| HephaestusError::InvalidConfiguration {
                            message: "flash_decode_paged physical token offset overflow"
                                .to_string(),
                        })?;
                    if p >= cfg.kv_stride {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: format!(
                                "flash_decode_paged physical block {phys_block} produces token offset {p} >= kv_stride {}",
                                cfg.kv_stride
                            ),
                        });
                    }
                    p
                } else {
                    pos
                };
                let kv_row = phys_pos
                    .checked_mul(cfg.d_head)
                    .and_then(|v| kv_base.checked_add(v))
                    .ok_or_else(|| HephaestusError::InvalidConfiguration {
                        message: "flash_decode kv row offset overflow".to_string(),
                    })?;
                let kv_end = kv_row.checked_add(cfg.d_head).ok_or_else(|| {
                    HephaestusError::InvalidConfiguration {
                        message: "flash_decode kv row end overflow".to_string(),
                    }
                })?;
                if kv_end > k_vals.len() || kv_end > v_vals.len() {
                    return Err(HephaestusError::InvalidConfiguration {
                        message: format!(
                            "flash_decode kv row range {kv_row}..{kv_end} out of bounds (k_len={}, v_len={})",
                            k_vals.len(),
                            v_vals.len()
                        ),
                    });
                }
                let mut dot = 0.0_f32;
                for d in 0..cfg.d_head {
                    dot += q_vals[qo_base + d] * k_vals[kv_row + d];
                }
                let s = dot * cfg.scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push((kv_row, s));
            }
            acc.fill(0.0);
            let mut sum_w = 0.0_f32;
            for &(kv_row, s) in &scores {
                let w = (s - max_s).exp();
                sum_w += w;
                for d in 0..cfg.d_head {
                    acc[d] += w * v_vals[kv_row + d];
                }
            }
            let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
            for d in 0..cfg.d_head {
                out_guard[qo_base + d] = T::from_f32_val(acc[d] * inv);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn flash_decode_two_tier_host<T: HostLlmFloat>(
    q: &HostBuffer<T>,
    k1: &HostBuffer<T>,
    v1: &HostBuffer<T>,
    block_indices: Option<&HostBuffer<u32>>,
    k2: &HostBuffer<T>,
    v2: &HostBuffer<T>,
    out: &HostBuffer<T>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    tier1_len: usize,
    kv2_stride: usize,
    kv2_len: usize,
) -> Result<()> {
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    let q_vals: Vec<f64> = q
        .read()
        .iter()
        .copied()
        .map(|x| f64::from(T::to_f32_val(x)))
        .collect();
    let k1_vals: Vec<f64> = k1
        .read()
        .iter()
        .copied()
        .map(|x| f64::from(T::to_f32_val(x)))
        .collect();
    let v1_vals: Vec<f64> = v1
        .read()
        .iter()
        .copied()
        .map(|x| f64::from(T::to_f32_val(x)))
        .collect();
    let k2_vals: Vec<f64> = k2
        .read()
        .iter()
        .copied()
        .map(|x| f64::from(T::to_f32_val(x)))
        .collect();
    let v2_vals: Vec<f64> = v2
        .read()
        .iter()
        .copied()
        .map(|x| f64::from(T::to_f32_val(x)))
        .collect();
    let bt_vals = block_indices.map(|bt| bt.read().clone());

    let total_len =
        tier1_len
            .checked_add(kv2_len)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "flash_decode_two_tier tier1_len + tier2_len overflows usize".to_string(),
            })?;
    let sink_end = cfg.num_sink_tokens.min(total_len);
    let win_start = match cfg.window_size {
        Some(w) => total_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + total_len.saturating_sub(win_start);
    if total_visible == 0 {
        out.write().fill(T::from_f32_val(0.0));
        return Ok(());
    }

    let n_rep = cfg.n_q / cfg.n_kv;
    let scale = f64::from(cfg.scale);
    let mut results = vec![0.0_f64; cfg.batch * cfg.n_q * cfg.d_head];
    let mut scores: Vec<(bool, usize, f64)> = Vec::with_capacity(total_visible);
    let mut acc = vec![0.0_f64; cfg.d_head];
    for b in 0..cfg.batch {
        for q_head in 0..cfg.n_q {
            let kv_head = q_head / n_rep;
            let qo_base = (b * cfg.n_q + q_head) * cfg.d_head;
            let kv1_base = (b * cfg.n_kv + kv_head) * cfg.kv_stride * cfg.d_head;
            let kv2_base = (b * cfg.n_kv + kv_head) * kv2_stride * cfg.d_head;
            let bt_base = (b * cfg.n_kv + kv_head) * blocks_per_head;
            scores.clear();
            let mut max_s = f64::NEG_INFINITY;
            for vi in 0..total_visible {
                let pos = if vi < sink_end {
                    vi
                } else {
                    win_start + (vi - sink_end)
                };
                let (in_tier1, kv_row) = if pos < tier1_len {
                    let phys_pos = if let Some(ref bt) = bt_vals {
                        let block_slot = pos / block_size;
                        let off_in_block = pos % block_size;
                        let bt_idx = bt_base.checked_add(block_slot).ok_or_else(|| {
                            HephaestusError::InvalidConfiguration {
                                message: "flash_decode_paged_two_tier block table index overflow"
                                    .to_string(),
                            }
                        })?;
                        let phys_block =
                            *bt.get(bt_idx).ok_or_else(|| HephaestusError::InvalidConfiguration {
                                message: format!(
                                    "flash_decode_paged_two_tier block table index {bt_idx} out of bounds (len {})",
                                    bt.len()
                                ),
                            })? as usize;
                        let p = phys_block
                            .checked_mul(block_size)
                            .and_then(|v| v.checked_add(off_in_block))
                            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                                message:
                                    "flash_decode_paged_two_tier physical token offset overflow"
                                        .to_string(),
                            })?;
                        if p >= cfg.kv_stride {
                            return Err(HephaestusError::InvalidConfiguration {
                                message: format!(
                                    "flash_decode_paged_two_tier physical block {phys_block} produces token offset {p} >= kv_stride {}",
                                    cfg.kv_stride
                                ),
                            });
                        }
                        p
                    } else {
                        pos
                    };
                    (true, kv1_base + phys_pos * cfg.d_head)
                } else {
                    (false, kv2_base + (pos - tier1_len) * cfg.d_head)
                };
                let k_slice = if in_tier1 { &k1_vals } else { &k2_vals };
                let mut dot = 0.0_f64;
                for d in 0..cfg.d_head {
                    dot += q_vals[qo_base + d] * k_slice[kv_row + d];
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push((in_tier1, kv_row, s));
            }
            acc.fill(0.0);
            let mut sum_w = 0.0_f64;
            for &(in_tier1, kv_row, s) in &scores {
                let w = (s - max_s).exp();
                sum_w += w;
                let v_slice = if in_tier1 { &v1_vals } else { &v2_vals };
                for d in 0..cfg.d_head {
                    acc[d] += w * v_slice[kv_row + d];
                }
            }
            let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
            for d in 0..cfg.d_head {
                results[qo_base + d] = acc[d] * inv;
            }
        }
    }
    let mut out_guard = out.write();
    for (dst, &val) in out_guard.iter_mut().zip(results.iter()) {
        #[allow(clippy::cast_possible_truncation)]
        let v = val as f32;
        *dst = T::from_f32_val(v);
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

                fn rms_norm_offset_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    x_offset: usize,
                    weight: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    rms_norm_offset_host(x, x_offset, weight, out, rows, hidden, eps)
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

            impl FlashAttentionDecodeOps<HostDevice, $ty> for HostFlashAttentionDecodeOps {
                fn flash_decode_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k: &HostBuffer<$ty>,
                    v: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                ) -> Result<()> {
                    validate_flash_decode_config(
                        q.read().len(),
                        k.read().len(),
                        v.read().len(),
                        out.read().len(),
                        cfg,
                    )?;
                    flash_decode_host(q, k, v, None, out, cfg, 0, 1, cfg.kv_len)
                }

                fn flash_decode_paged_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k_blocks: &HostBuffer<$ty>,
                    v_blocks: &HostBuffer<$ty>,
                    block_indices: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    blocks_per_head: usize,
                    block_size: usize,
                    total_valid_tokens: usize,
                ) -> Result<()> {
                    validate_flash_decode_paged_config(
                        q.read().len(),
                        k_blocks.read().len(),
                        v_blocks.read().len(),
                        block_indices.read().len(),
                        out.read().len(),
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_valid_tokens,
                    )?;
                    flash_decode_host(
                        q,
                        k_blocks,
                        v_blocks,
                        Some(block_indices),
                        out,
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_valid_tokens,
                    )
                }

                fn flash_decode_two_tier_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k1: &HostBuffer<$ty>,
                    v1: &HostBuffer<$ty>,
                    k2: &HostBuffer<$ty>,
                    v2: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    kv2_stride: usize,
                    kv2_len: usize,
                ) -> Result<()> {
                    validate_flash_decode_two_tier_config(
                        q.read().len(),
                        k1.read().len(),
                        v1.read().len(),
                        k2.read().len(),
                        v2.read().len(),
                        out.read().len(),
                        cfg,
                        kv2_stride,
                        kv2_len,
                    )?;
                    flash_decode_two_tier_host(
                        q,
                        k1,
                        v1,
                        None,
                        k2,
                        v2,
                        out,
                        cfg,
                        0,
                        1,
                        cfg.kv_len,
                        kv2_stride,
                        kv2_len,
                    )
                }

                fn flash_decode_paged_two_tier_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k_blocks: &HostBuffer<$ty>,
                    v_blocks: &HostBuffer<$ty>,
                    block_indices: &HostBuffer<u32>,
                    k_tail: &HostBuffer<$ty>,
                    v_tail: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    blocks_per_head: usize,
                    block_size: usize,
                    total_paged_tokens: usize,
                    tail_stride: usize,
                    tail_len: usize,
                ) -> Result<()> {
                    validate_flash_decode_paged_two_tier_config(
                        q.read().len(),
                        k_blocks.read().len(),
                        v_blocks.read().len(),
                        block_indices.read().len(),
                        k_tail.read().len(),
                        v_tail.read().len(),
                        out.read().len(),
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_paged_tokens,
                        tail_stride,
                        tail_len,
                    )?;
                    flash_decode_two_tier_host(
                        q,
                        k_blocks,
                        v_blocks,
                        Some(block_indices),
                        k_tail,
                        v_tail,
                        out,
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_paged_tokens,
                        tail_stride,
                        tail_len,
                    )
                }
            }
        )+
    };
}

impl_host_llm_ops!(f32, F16);

#[cfg(test)]
mod tests {
    use super::*;
    use hephaestus_core::ComputeDevice;

    #[test]
    fn host_paged_flash_decode_rejects_out_of_range_block_id() {
        let dev = HostDevice;
        let cfg = FlashDecodeConfig {
            batch: 1,
            n_q: 2,
            n_kv: 1,
            d_head: 4,
            kv_stride: 4,
            kv_len: 10, // intentionally > kv_stride; paged mode uses total_valid_tokens
            scale: 0.5,
            window_size: None,
            num_sink_tokens: 0,
        };
        let q = dev.upload(&[1.0_f32; 8]).expect("q");
        let k = dev.upload(&[1.0_f32; 16]).expect("k");
        let v = dev.upload(&[1.0_f32; 16]).expect("v");
        let out = dev.alloc_zeroed::<f32>(8).expect("out");
        let bad_bt = dev.upload(&[99_u32, 0]).expect("bad_bt");
        assert!(matches!(
            HostFlashAttentionDecodeOps
                .flash_decode_paged_into(&dev, &q, &k, &v, &bad_bt, &out, cfg, 2, 2, 4,),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));

        let zero_kv_cfg = FlashDecodeConfig { n_kv: 0, ..cfg };
        assert!(matches!(
            validate_flash_decode_config(8, 0, 0, 8, zero_kv_cfg),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));

        let x = dev.upload(&[1.0_f32; 8]).expect("x");
        let w = dev.upload(&[1.0_f32; 4]).expect("w");
        let r_out = dev.alloc_zeroed::<f32>(4).expect("r_out");
        assert!(matches!(
            HostRmsNormOps.rms_norm_offset_into(&dev, &x, 1, &w, &x, 1, 4, 1e-5),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        assert!(matches!(
            HostRmsNormOps.rms_norm_offset_into(&dev, &x, 0, &w, &w, 1, 4, 1e-5),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        HostRmsNormOps
            .rms_norm_offset_into(&dev, &x, 4, &w, &r_out, 1, 4, 1e-5)
            .expect("valid offset rms_norm");

        // Two-tier & paged-two-tier host reference checks (including out-of-range block id).
        let cfg2 = FlashDecodeConfig {
            batch: 1,
            n_q: 2,
            n_kv: 1,
            d_head: 4,
            kv_stride: 4,
            kv_len: 3,
            scale: 0.5,
            window_size: Some(4),
            num_sink_tokens: 1,
        };
        let k2 = dev.upload(&[0.2_f32; 12]).expect("k2");
        let v2 = dev.upload(&[0.7_f32; 12]).expect("v2");
        assert!(matches!(
            HostFlashAttentionDecodeOps.flash_decode_paged_two_tier_into(
                &dev, &q, &k, &v, &bad_bt, &k2, &v2, &out, cfg2, 2, 2, 3, 3, 2,
            ),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        let good_bt = dev.upload(&[1_u32, 0]).expect("good_bt");
        HostFlashAttentionDecodeOps
            .flash_decode_two_tier_into(&dev, &q, &k, &v, &k2, &v2, &out, cfg2, 3, 2)
            .expect("two_tier host");
        HostFlashAttentionDecodeOps
            .flash_decode_paged_two_tier_into(
                &dev, &q, &k, &v, &good_bt, &k2, &v2, &out, cfg2, 2, 2, 3, 3, 2,
            )
            .expect("paged_two_tier host");

        // Verify numerical equivalence against single-tier concatenated KV cache.
        let mut k_cat = Vec::new();
        let mut v_cat = Vec::new();
        k_cat.extend_from_slice(&k.read()[..12]);
        k_cat.extend_from_slice(&k2.read()[..8]);
        v_cat.extend_from_slice(&v.read()[..12]);
        v_cat.extend_from_slice(&v2.read()[..8]);
        let k_cat_b = dev.upload(&k_cat).expect("k_cat");
        let v_cat_b = dev.upload(&v_cat).expect("v_cat");
        let out_ref = dev.alloc_zeroed::<f32>(8).expect("out_ref");
        let out_2t = dev.alloc_zeroed::<f32>(8).expect("out_2t");
        let cfg_cat = FlashDecodeConfig {
            kv_stride: 5,
            kv_len: 5,
            ..cfg2
        };
        HostFlashAttentionDecodeOps
            .flash_decode_into(&dev, &q, &k_cat_b, &v_cat_b, &out_ref, cfg_cat)
            .expect("ref concat");
        HostFlashAttentionDecodeOps
            .flash_decode_two_tier_into(&dev, &q, &k, &v, &k2, &v2, &out_2t, cfg2, 3, 2)
            .expect("two_tier eq");
        for (a, b) in out_ref.read().iter().zip(out_2t.read().iter()) {
            assert!((a - b).abs() < 1e-6, "two_tier mismatch: {a} vs {b}");
        }

        // Verify paged_two_tier numerical equivalence against concatenated
        // logical tokens gathered through non-monotonic `good_bt = [1, 0]` (block_size=2).
        let mut kp_cat = Vec::new();
        let mut vp_cat = Vec::new();
        let k_sl = k.read();
        let v_sl = v.read();
        for logical_pos in 0..3_usize {
            let phys_block = [1_usize, 0_usize][logical_pos / 2];
            let phys_pos = phys_block * 2 + (logical_pos % 2);
            kp_cat.extend_from_slice(&k_sl[phys_pos * 4..(phys_pos + 1) * 4]);
            vp_cat.extend_from_slice(&v_sl[phys_pos * 4..(phys_pos + 1) * 4]);
        }
        kp_cat.extend_from_slice(&k2.read()[..8]);
        vp_cat.extend_from_slice(&v2.read()[..8]);
        let kp_cat_b = dev.upload(&kp_cat).expect("kp_cat");
        let vp_cat_b = dev.upload(&vp_cat).expect("vp_cat");
        let out_pref = dev.alloc_zeroed::<f32>(8).expect("out_pref");
        let out_p2t = dev.alloc_zeroed::<f32>(8).expect("out_p2t");
        HostFlashAttentionDecodeOps
            .flash_decode_into(&dev, &q, &kp_cat_b, &vp_cat_b, &out_pref, cfg_cat)
            .expect("paged ref concat");
        HostFlashAttentionDecodeOps
            .flash_decode_paged_two_tier_into(
                &dev, &q, &k, &v, &good_bt, &k2, &v2, &out_p2t, cfg2, 2, 2, 3, 3, 2,
            )
            .expect("paged_two_tier eq");
        for (a, b) in out_pref.read().iter().zip(out_p2t.read().iter()) {
            assert!((a - b).abs() < 1e-6, "paged_two_tier mismatch: {a} vs {b}");
        }
    }
}
