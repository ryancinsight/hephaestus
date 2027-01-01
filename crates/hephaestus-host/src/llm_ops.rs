//! Host reference implementors of [`hephaestus_core::RmsNormOps`],
//! [`hephaestus_core::RotaryEmbeddingOps`], [`hephaestus_core::SwiGluOps`],
//! [`hephaestus_core::FlashAttentionDecodeOps`], and
//! [`hephaestus_core::LinearAttentionOps`].

use eunomia::{F16, Pod};
use hephaestus_core::{
    DeviceBuffer, FlashAttentionDecodeOps, FlashDecodeConfig, HeadMaskedFlashDecodeConfig,
    HephaestusError, LinearAttentionOps, Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, Q8_GROUP_SIZE,
    Q8_WEIGHTS_PER_U32, QkNormRopeKvWriteConfig, QuantizedMatmulOps, QuestSelectConfig, Result,
    RmsNormOps, RotaryEmbeddingOps, SwiGluOps, invert_unit_lower_tri_f64_slice,
    validate_flash_decode_config, validate_flash_decode_multi_query_config,
    validate_flash_decode_paged_config, validate_flash_decode_paged_two_tier_config,
    validate_flash_decode_two_tier_config, validate_q4_gate_up_swiglu_shapes,
    validate_q4_matmul_shapes, validate_q8_gate_up_swiglu_shapes, validate_q8_matmul_shapes,
    validate_qk_norm_rope_kv_write_config, validate_quest_select_config,
    validate_rms_norm_offset_shape, validate_rms_norm_residual_shape, validate_rms_norm_shape,
    validate_rope_shape, validate_swiglu_shape,
};

use crate::{HostBuffer, HostDevice};

pub(crate) trait HostLlmFloat: eunomia::Pod + Copy {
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
///
/// Implements all decode and Quest block-selection methods for `f32` and
/// `eunomia::F16`. The `f64` impl currently provides only
/// [`FlashAttentionDecodeOps::quest_select_blocks_into`] and returns
/// [`hephaestus_core::HephaestusError::Unsupported`] for `flash_decode_*`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostFlashAttentionDecodeOps;

/// Host reference implementation of [`hephaestus_core::LinearAttentionOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostLinearAttentionOps;

/// Host reference implementation of [`hephaestus_core::QuantizedMatmulOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct HostQuantizedMatmulOps;

fn invert_unit_lower_tri_host<T: Pod>(
    a: &HostBuffer<T>,
    out: &HostBuffer<T>,
    batch: usize,
    n: usize,
    to_f64: fn(T) -> f64,
    from_f64: fn(f64) -> T,
) -> Result<()> {
    if out.aliases(a) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "invert_unit_lower_tri output buffer must not alias input".to_string(),
        });
    }
    let a_vals = a.read();
    let mut o_vals = out.write();
    invert_unit_lower_tri_f64_slice(&a_vals, &mut o_vals, batch, n, to_f64, from_f64)
}

macro_rules! impl_host_linear_attn_ops {
    ($($ty:ty => ($to:expr, $from:expr)),+ $(,)?) => {
        $(
            impl LinearAttentionOps<HostDevice, $ty> for HostLinearAttentionOps {
                #[allow(clippy::cast_possible_truncation)]
                fn invert_unit_lower_tri_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    batch: usize,
                    n: usize,
                ) -> Result<()> {
                    invert_unit_lower_tri_host(a, out, batch, n, $to, $from)
                }
            }
        )+
    };
}

impl_host_linear_attn_ops!(
    f32 => (f64::from, |v| v as f32),
    f64 => (|v| v, |v| v),
    F16 => (|v: F16| f64::from(v.to_f32()), |v| F16::from_f32(v as f32)),
);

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

#[allow(clippy::too_many_arguments)]
fn flash_decode_multi_query_host<T: HostLlmFloat>(
    q: &HostBuffer<T>,
    k: &HostBuffer<T>,
    v: &HostBuffer<T>,
    out: &HostBuffer<T>,
    cfg: FlashDecodeConfig,
    seq_q: usize,
    bidirectional_block: bool,
) -> Result<()> {
    let q_vals: Vec<f64> = q.read().iter().map(|v| f64::from(v.to_f32_val())).collect();
    let k_vals: Vec<f64> = k.read().iter().map(|v| f64::from(v.to_f32_val())).collect();
    let v_vals: Vec<f64> = v.read().iter().map(|v| f64::from(v.to_f32_val())).collect();
    let out_len = out.read().len();
    validate_flash_decode_multi_query_config(
        q_vals.len(),
        k_vals.len(),
        v_vals.len(),
        out_len,
        cfg,
        seq_q,
    )?;
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 || seq_q == 0 {
        return Ok(());
    }
    let n_rep = cfg.n_q / cfg.n_kv;
    let scale = f64::from(cfg.scale);
    let mut results = vec![0.0_f64; out_len];
    let mut scores = Vec::with_capacity(cfg.kv_len);
    let mut acc = vec![0.0_f64; cfg.d_head];

    for b in 0..cfg.batch {
        for qh in 0..cfg.n_q {
            let kvh = qh / n_rep;
            let kv_base = (b * cfg.n_kv + kvh) * cfg.kv_stride * cfg.d_head;
            for qi in 0..seq_q {
                let qo_base = ((b * cfg.n_q + qh) * seq_q + qi) * cfg.d_head;
                let end_pos = if bidirectional_block {
                    cfg.kv_len
                } else {
                    cfg.kv_len - seq_q + 1 + qi
                };
                let (sink_end, win_start) = match cfg.window_size {
                    None => (0, 0),
                    Some(window_size) => {
                        let s = cfg.num_sink_tokens.min(end_pos);
                        let w = end_pos.saturating_sub(window_size).max(s);
                        (s, w)
                    }
                };
                let total_visible = sink_end + (end_pos - win_start);
                if total_visible == 0 {
                    continue;
                }
                scores.clear();
                let mut max_s = f64::NEG_INFINITY;
                for vi in 0..total_visible {
                    let pos = if vi < sink_end {
                        vi
                    } else {
                        win_start + (vi - sink_end)
                    };
                    let kv_row = kv_base + pos * cfg.d_head;
                    let mut dot = 0.0_f64;
                    for d in 0..cfg.d_head {
                        dot += q_vals[qo_base + d] * k_vals[kv_row + d];
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push((kv_row, s));
                }
                acc.fill(0.0);
                let mut sum_w = 0.0_f64;
                for &(kv_row, s) in &scores {
                    let w = if s == max_s { 1.0 } else { (s - max_s).exp() };
                    sum_w += w;
                    for d in 0..cfg.d_head {
                        acc[d] += w * v_vals[kv_row + d];
                    }
                }
                let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                for d in 0..cfg.d_head {
                    results[qo_base + d] = acc[d] * inv;
                }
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

trait HostQuestFloat: eunomia::Pod + Copy {
    fn to_f64_val(self) -> f64;
}

impl HostQuestFloat for f32 {
    #[inline]
    fn to_f64_val(self) -> f64 {
        f64::from(self)
    }
}

impl HostQuestFloat for f64 {
    #[inline]
    fn to_f64_val(self) -> f64 {
        self
    }
}

impl HostQuestFloat for F16 {
    #[inline]
    fn to_f64_val(self) -> f64 {
        f64::from(self.to_f32())
    }
}

fn quest_score_cmp(a_score: f64, a_idx: usize, b_score: f64, b_idx: usize) -> core::cmp::Ordering {
    match (a_score.is_nan(), b_score.is_nan()) {
        (true, true) => a_idx.cmp(&b_idx),
        (true, false) => core::cmp::Ordering::Greater,
        (false, true) => core::cmp::Ordering::Less,
        (false, false) => b_score
            .partial_cmp(&a_score)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a_idx.cmp(&b_idx)),
    }
}

fn quest_max_nan_prop(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        0.0
    } else if a >= b {
        a
    } else {
        b
    }
}

fn quest_select_blocks_host<T: HostQuestFloat>(
    q: &HostBuffer<T>,
    k_min: &HostBuffer<T>,
    k_max: &HostBuffer<T>,
    out_indices: &HostBuffer<u32>,
    cfg: QuestSelectConfig,
) -> Result<()> {
    let out_len = out_indices.read().len();
    let blocks_per_head = validate_quest_select_config(
        q.read().len(),
        k_min.read().len(),
        k_max.read().len(),
        out_len,
        cfg,
    )?;
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 || blocks_per_head == 0 {
        return Ok(());
    }

    let sink_end = cfg.num_sink_blocks.min(cfg.num_blocks);
    let recent_start = cfg
        .num_blocks
        .saturating_sub(cfg.num_recent_blocks)
        .max(sink_end);
    let middle_avail = recent_start - sink_end;
    let middle_pick = cfg.top_k_blocks.min(middle_avail);
    let n_rep = cfg.n_q / cfg.n_kv;
    let bh = cfg.batch * cfg.n_kv;

    let mut results = vec![0_u32; out_len];
    let to_u32_idx = |idx: usize| -> Result<u32> {
        u32::try_from(idx).map_err(|_| HephaestusError::InvalidConfiguration {
            message: format!("quest_select block index {idx} overflows u32"),
        })
    };

    if middle_pick == 0 || middle_pick == middle_avail {
        for g in 0..bh {
            let base = g * blocks_per_head;
            for blk in 0..sink_end {
                results[base + blk] = to_u32_idx(blk)?;
            }
            for mi in 0..middle_pick {
                results[base + sink_end + mi] = to_u32_idx(sink_end + mi)?;
            }
            for ri in recent_start..cfg.num_blocks {
                results[base + sink_end + middle_pick + (ri - recent_start)] = to_u32_idx(ri)?;
            }
        }
        out_indices.write().copy_from_slice(&results);
        return Ok(());
    }

    let q_vals: Vec<f64> = q.read().iter().copied().map(T::to_f64_val).collect();
    let k_min_vals: Vec<f64> = k_min.read().iter().copied().map(T::to_f64_val).collect();
    let k_max_vals: Vec<f64> = k_max.read().iter().copied().map(T::to_f64_val).collect();

    let score_block_head = |g: usize, blk: usize| -> f64 {
        let b = g / cfg.n_kv;
        let kv_head = g % cfg.n_kv;
        let k_base = (g * cfg.num_blocks + blk) * cfg.d_head;
        let mut best_rep = f64::NEG_INFINITY;
        for r in 0..n_rep {
            let q_head = kv_head * n_rep + r;
            let q_base = (b * cfg.n_q + q_head) * cfg.d_head;
            let mut dot = 0.0_f64;
            for d in 0..cfg.d_head {
                let qv = q_vals[q_base + d];
                let lo = k_min_vals[k_base + d];
                let hi = k_max_vals[k_base + d];
                dot += quest_max_nan_prop(qv * lo, qv * hi);
            }
            best_rep = if r == 0 {
                dot
            } else {
                quest_max_nan_prop(best_rep, dot)
            };
        }
        best_rep
    };

    let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(middle_avail);
    let mut picked: Vec<usize> = Vec::with_capacity(middle_pick);

    if cfg.per_kv_head {
        for g in 0..bh {
            ranked.clear();
            for blk in sink_end..recent_start {
                ranked.push((score_block_head(g, blk), blk));
            }
            ranked.sort_by(|&(s1, i1), &(s2, i2)| quest_score_cmp(s1, i1, s2, i2));
            picked.clear();
            picked.extend(ranked.iter().take(middle_pick).map(|&(_, idx)| idx));
            picked.sort_unstable();
            let base = g * blocks_per_head;
            for blk in 0..sink_end {
                results[base + blk] = to_u32_idx(blk)?;
            }
            for (mi, &blk) in picked.iter().enumerate() {
                results[base + sink_end + mi] = to_u32_idx(blk)?;
            }
            for ri in recent_start..cfg.num_blocks {
                results[base + sink_end + middle_pick + (ri - recent_start)] = to_u32_idx(ri)?;
            }
        }
    } else {
        for blk in sink_end..recent_start {
            let mut total = 0.0_f64;
            for g in 0..bh {
                total += score_block_head(g, blk);
            }
            ranked.push((total, blk));
        }
        ranked.sort_by(|&(s1, i1), &(s2, i2)| quest_score_cmp(s1, i1, s2, i2));
        picked.extend(ranked.iter().take(middle_pick).map(|&(_, idx)| idx));
        picked.sort_unstable();
        for g in 0..bh {
            let base = g * blocks_per_head;
            for blk in 0..sink_end {
                results[base + blk] = to_u32_idx(blk)?;
            }
            for (mi, &blk) in picked.iter().enumerate() {
                results[base + sink_end + mi] = to_u32_idx(blk)?;
            }
            for ri in recent_start..cfg.num_blocks {
                results[base + sink_end + middle_pick + (ri - recent_start)] = to_u32_idx(ri)?;
            }
        }
    }

    out_indices.write().copy_from_slice(&results);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn rms_norm_residual_host<T: HostLlmFloat>(
    x: &HostBuffer<T>,
    residual: &HostBuffer<T>,
    weight: &HostBuffer<T>,
    out_sum: &HostBuffer<T>,
    out_norm: &HostBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    validate_rms_norm_residual_shape(
        x.len(),
        residual.len(),
        weight.len(),
        out_sum.len(),
        out_norm.len(),
        rows,
        hidden,
        eps,
    )?;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let out_sum_aliases_x = out_sum.aliases(x);
    let out_sum_aliases_res = out_sum.aliases(residual);
    let out_norm_aliases_x = out_norm.aliases(x);
    let out_norm_aliases_res = out_norm.aliases(residual);
    let out_norm_aliases_sum = out_norm.aliases(out_sum);
    let out_aliases_w = out_sum.aliases(weight) || out_norm.aliases(weight);

    let x_vec = (out_sum_aliases_x || out_norm_aliases_x).then(|| x.read().to_vec());
    let res_vec = (out_sum_aliases_res || out_norm_aliases_res).then(|| residual.read().to_vec());
    let w_vec = out_aliases_w.then(|| weight.read().to_vec());

    let x_guard = x_vec.is_none().then(|| x.read());
    let res_guard = (res_vec.is_none() && !residual.aliases(x)).then(|| residual.read());
    let w_guard =
        (w_vec.is_none() && !weight.aliases(x) && !weight.aliases(residual)).then(|| weight.read());

    let x_slice: &[T] = x_vec
        .as_deref()
        .or_else(|| x_guard.as_ref().map(|g| g.as_slice()))
        .expect("x slice");
    let res_slice: &[T] = res_vec
        .as_deref()
        .or_else(|| res_guard.as_ref().map(|g| g.as_slice()))
        .unwrap_or(x_slice);
    let w_slice: &[T] = w_vec
        .as_deref()
        .or_else(|| w_guard.as_ref().map(|g| g.as_slice()))
        .unwrap_or_else(|| {
            if weight.aliases(x) {
                x_slice
            } else {
                res_slice
            }
        });

    let mut sum_out = vec![T::from_f32_val(0.0); rows * hidden];
    let mut norm_out = vec![T::from_f32_val(0.0); rows * hidden];
    #[allow(clippy::cast_precision_loss)]
    let inv_h = 1.0_f64 / (hidden as f64);
    for r in 0..rows {
        let base = r * hidden;
        let mut sum_sq = 0.0_f64;
        for d in 0..hidden {
            let s = f64::from(x_slice[base + d].to_f32_val())
                + f64::from(res_slice[base + d].to_f32_val());
            #[allow(clippy::cast_possible_truncation)]
            let s_f32 = s as f32;
            sum_out[base + d] = T::from_f32_val(s_f32);
            sum_sq += s * s;
        }
        let scale = 1.0_f64 / (sum_sq * inv_h + f64::from(eps)).sqrt();
        for d in 0..hidden {
            let s = f64::from(sum_out[base + d].to_f32_val());
            let w = f64::from(w_slice[d].to_f32_val());
            #[allow(clippy::cast_possible_truncation)]
            {
                norm_out[base + d] = T::from_f32_val((s * scale * w) as f32);
            }
        }
    }
    drop(w_guard);
    drop(res_guard);
    drop(x_guard);
    if out_norm_aliases_sum {
        let mut g = out_sum.write();
        g.copy_from_slice(&sum_out);
        g.copy_from_slice(&norm_out);
    } else {
        out_sum.write().copy_from_slice(&sum_out);
        out_norm.write().copy_from_slice(&norm_out);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn qk_norm_rope_kv_write_host<T: HostLlmFloat>(
    qkv: &HostBuffer<T>,
    q_norm_weight: &HostBuffer<T>,
    k_norm_weight: &HostBuffer<T>,
    cos: &HostBuffer<T>,
    sin: &HostBuffer<T>,
    q_out: &HostBuffer<T>,
    k_cache: &HostBuffer<T>,
    v_cache: &HostBuffer<T>,
    cfg: QkNormRopeKvWriteConfig,
) -> Result<()> {
    validate_qk_norm_rope_kv_write_config(
        qkv.len(),
        q_norm_weight.len(),
        k_norm_weight.len(),
        cos.len(),
        sin.len(),
        q_out.len(),
        k_cache.len(),
        v_cache.len(),
        cfg,
    )?;
    if q_out.aliases(k_cache) || q_out.aliases(v_cache) || k_cache.aliases(v_cache) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write output buffers (q_out, k_cache, v_cache) must not alias each other"
                .to_string(),
        });
    }
    if cfg.batch == 0 || cfg.seq_len == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    let total_heads = cfg.n_q + 2 * cfg.n_kv;
    let half = cfg.d_head / 2;
    #[allow(clippy::cast_precision_loss)]
    let inv_d = 1.0_f64 / (cfg.d_head as f64);

    // Clone inputs only when they alias a mutated output (deadlock/borrow safety).
    let aliases_output =
        |buf: &HostBuffer<T>| buf.aliases(q_out) || buf.aliases(k_cache) || buf.aliases(v_cache);
    let qkv_v = aliases_output(qkv).then(|| qkv.read().to_vec());
    let qw_v = aliases_output(q_norm_weight).then(|| q_norm_weight.read().to_vec());
    let kw_v = aliases_output(k_norm_weight).then(|| k_norm_weight.read().to_vec());
    let cos_v = aliases_output(cos).then(|| cos.read().to_vec());
    let sin_v = aliases_output(sin).then(|| sin.read().to_vec());

    let qkv_guard = qkv_v.is_none().then(|| qkv.read());
    let qw_guard = qw_v.is_none().then(|| q_norm_weight.read());
    let kw_guard = kw_v.is_none().then(|| k_norm_weight.read());
    let cos_guard = cos_v.is_none().then(|| cos.read());
    let sin_guard = sin_v.is_none().then(|| sin.read());

    let qkv_s: &[T] = qkv_v
        .as_deref()
        .or_else(|| qkv_guard.as_ref().map(|g| g.as_slice()))
        .expect("qkv");
    let qw_s: &[T] = qw_v
        .as_deref()
        .or_else(|| qw_guard.as_ref().map(|g| g.as_slice()))
        .expect("qw");
    let kw_s: &[T] = kw_v
        .as_deref()
        .or_else(|| kw_guard.as_ref().map(|g| g.as_slice()))
        .expect("kw");
    let cos_s: &[T] = cos_v
        .as_deref()
        .or_else(|| cos_guard.as_ref().map(|g| g.as_slice()))
        .expect("cos");
    let sin_s: &[T] = sin_v
        .as_deref()
        .or_else(|| sin_guard.as_ref().map(|g| g.as_slice()))
        .expect("sin");

    // Mutate disjoint KV/Q output caches directly in place (zero full-cache copy).
    let mut q_buf = q_out.write();
    let mut k_buf = k_cache.write();
    let mut v_buf = v_cache.write();
    thread_local! {
        static HEAD_TMP_POOL: mnemosyne_arena::ScratchPool<f64> =
            const { mnemosyne_arena::ScratchPool::new() };
    }
    HEAD_TMP_POOL.with(|pool| {
        pool.with_scratch(cfg.d_head, |head_scratch| {
            let head_tmp = &mut head_scratch[..cfg.d_head];

            for b in 0..cfg.batch {
                for s in 0..cfg.seq_len {
                    let tok_base = (b * cfg.seq_len + s) * total_heads * cfg.d_head;
                    let rope_row = (cfg.pos_offset + s) * half;

                    // Q heads
                    for h in 0..cfg.n_q {
                        let src = tok_base + h * cfg.d_head;
                        let mut sum_sq = 0.0_f64;
                        for d in 0..cfg.d_head {
                            let v = f64::from(qkv_s[src + d].to_f32_val());
                            head_tmp[d] = v;
                            sum_sq += v * v;
                        }
                        if cfg.apply_qk_norm {
                            let scale = 1.0_f64 / (sum_sq * inv_d + f64::from(cfg.eps)).sqrt();
                            for d in 0..cfg.d_head {
                                head_tmp[d] *= scale * f64::from(qw_s[d].to_f32_val());
                            }
                        }
                        let dst = ((b * cfg.n_q + h) * cfg.seq_len + s) * cfg.d_head;
                        for d in 0..half {
                            let x0 = head_tmp[d];
                            let x1 = head_tmp[d + half];
                            let c = f64::from(cos_s[rope_row + d].to_f32_val());
                            let sn = f64::from(sin_s[rope_row + d].to_f32_val());
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                q_buf[dst + d] = T::from_f32_val((x0 * c - x1 * sn) as f32);
                                q_buf[dst + d + half] = T::from_f32_val((x1 * c + x0 * sn) as f32);
                            }
                        }
                    }

                    // K heads
                    for h in 0..cfg.n_kv {
                        let src = tok_base + (cfg.n_q + h) * cfg.d_head;
                        let mut sum_sq = 0.0_f64;
                        for d in 0..cfg.d_head {
                            let v = f64::from(qkv_s[src + d].to_f32_val());
                            head_tmp[d] = v;
                            sum_sq += v * v;
                        }
                        if cfg.apply_qk_norm {
                            let scale = 1.0_f64 / (sum_sq * inv_d + f64::from(cfg.eps)).sqrt();
                            for d in 0..cfg.d_head {
                                head_tmp[d] *= scale * f64::from(kw_s[d].to_f32_val());
                            }
                        }
                        let dst = ((b * cfg.n_kv + h) * cfg.kv_stride + (cfg.kv_write_offset + s))
                            * cfg.d_head;
                        for d in 0..half {
                            let x0 = head_tmp[d];
                            let x1 = head_tmp[d + half];
                            let c = f64::from(cos_s[rope_row + d].to_f32_val());
                            let sn = f64::from(sin_s[rope_row + d].to_f32_val());
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                k_buf[dst + d] = T::from_f32_val((x0 * c - x1 * sn) as f32);
                                k_buf[dst + d + half] = T::from_f32_val((x1 * c + x0 * sn) as f32);
                            }
                        }
                    }

                    // V heads
                    for h in 0..cfg.n_kv {
                        let src = tok_base + (cfg.n_q + cfg.n_kv + h) * cfg.d_head;
                        let dst = ((b * cfg.n_kv + h) * cfg.kv_stride + (cfg.kv_write_offset + s))
                            * cfg.d_head;
                        v_buf[dst..dst + cfg.d_head].copy_from_slice(&qkv_s[src..src + cfg.d_head]);
                    }
                }
            }
        });
    });

    Ok(())
}

pub(crate) fn q4_dot_row(a_row: &[f32], q_row: &[u32], sb_row: &[u32], k: usize) -> f64 {
    let groups = k / Q4_GROUP_SIZE;
    let words_per_group = Q4_GROUP_SIZE / Q4_WEIGHTS_PER_U32;
    let mut acc = 0.0_f64;
    for (g, &sb) in sb_row.iter().enumerate().take(groups) {
        #[allow(clippy::cast_possible_truncation)]
        let scale = f64::from(F16::from_bits((sb & 0xFFFF) as u16).to_f32());
        #[allow(clippy::cast_possible_truncation)]
        let bias = f64::from(F16::from_bits((sb >> 16) as u16).to_f32());
        let mut dot_aq = 0.0_f64;
        let mut sum_a = 0.0_f64;
        let q_base = g * words_per_group;
        let a_base = g * Q4_GROUP_SIZE;
        for w_idx in 0..words_per_group {
            let packed = q_row[q_base + w_idx];
            for nib in 0..Q4_WEIGHTS_PER_U32 {
                let av = f64::from(a_row[a_base + w_idx * Q4_WEIGHTS_PER_U32 + nib]);
                let q = f64::from((packed >> (nib * 4)) & 0xF);
                dot_aq += av * q;
                sum_a += av;
            }
        }
        acc += dot_aq * scale + sum_a * bias;
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn q4_matmul_host<T: HostLlmFloat>(
    a: &HostBuffer<T>,
    q_weights: &HostBuffer<u32>,
    scales_biases: &HostBuffer<u32>,
    out: &HostBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    validate_q4_matmul_shapes(
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        out.len(),
        m,
        n,
        k,
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    let a_v: Vec<f32> = a.read().iter().map(|&v| v.to_f32_val()).collect();
    let q_guard = q_weights.read();
    let sb_guard = scales_biases.read();
    let q_v: &[u32] = &q_guard;
    let sb_v: &[u32] = &sb_guard;
    let words_per_row = k / Q4_WEIGHTS_PER_U32;
    let groups_per_row = k / Q4_GROUP_SIZE;
    let mut res = vec![T::from_f32_val(0.0); m * n];
    for row in 0..m {
        let a_row = &a_v[row * k..(row + 1) * k];
        for col in 0..n {
            let q_row = &q_v[col * words_per_row..(col + 1) * words_per_row];
            let sb_row = &sb_v[col * groups_per_row..(col + 1) * groups_per_row];
            #[allow(clippy::cast_possible_truncation)]
            let val = q4_dot_row(a_row, q_row, sb_row, k) as f32;
            res[row * n + col] = T::from_f32_val(val);
        }
    }
    drop(sb_guard);
    drop(q_guard);
    out.write().copy_from_slice(&res);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn q4_gate_up_swiglu_host<T: HostLlmFloat>(
    a: &HostBuffer<T>,
    gate_q: &HostBuffer<u32>,
    gate_sb: &HostBuffer<u32>,
    up_q: &HostBuffer<u32>,
    up_sb: &HostBuffer<u32>,
    out: &HostBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    validate_q4_gate_up_swiglu_shapes(
        a.len(),
        gate_q.len(),
        gate_sb.len(),
        up_q.len(),
        up_sb.len(),
        out.len(),
        m,
        n,
        k,
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    let a_v: Vec<f32> = a.read().iter().map(|&v| v.to_f32_val()).collect();
    let gq_guard = gate_q.read();
    let gsb_guard = gate_sb.read();
    let uq_guard = up_q.read();
    let usb_guard = up_sb.read();
    let gq_v: &[u32] = &gq_guard;
    let gsb_v: &[u32] = &gsb_guard;
    let uq_v: &[u32] = &uq_guard;
    let usb_v: &[u32] = &usb_guard;
    let words_per_row = k / Q4_WEIGHTS_PER_U32;
    let groups_per_row = k / Q4_GROUP_SIZE;
    let mut res = vec![T::from_f32_val(0.0); m * n];
    for row in 0..m {
        let a_row = &a_v[row * k..(row + 1) * k];
        for col in 0..n {
            let g = q4_dot_row(
                a_row,
                &gq_v[col * words_per_row..(col + 1) * words_per_row],
                &gsb_v[col * groups_per_row..(col + 1) * groups_per_row],
                k,
            );
            let u = q4_dot_row(
                a_row,
                &uq_v[col * words_per_row..(col + 1) * words_per_row],
                &usb_v[col * groups_per_row..(col + 1) * groups_per_row],
                k,
            );
            let silu_g = g / (1.0 + (-g).exp());
            #[allow(clippy::cast_possible_truncation)]
            {
                res[row * n + col] = T::from_f32_val((silu_g * u) as f32);
            }
        }
    }
    drop(usb_guard);
    drop(uq_guard);
    drop(gsb_guard);
    drop(gq_guard);
    out.write().copy_from_slice(&res);
    Ok(())
}

pub(crate) fn q8_dot_row(a_row: &[f32], q_row: &[u32], sb_row: &[u32], k: usize) -> f64 {
    let groups = k / Q8_GROUP_SIZE;
    let words_per_group = Q8_GROUP_SIZE / Q8_WEIGHTS_PER_U32;
    let mut acc = 0.0_f64;
    for (g, &sb) in sb_row.iter().enumerate().take(groups) {
        #[allow(clippy::cast_possible_truncation)]
        let scale = f64::from(F16::from_bits((sb & 0xFFFF) as u16).to_f32());
        #[allow(clippy::cast_possible_truncation)]
        let bias = f64::from(F16::from_bits((sb >> 16) as u16).to_f32());
        let mut dot_aq = 0.0_f64;
        let mut sum_a = 0.0_f64;
        let q_base = g * words_per_group;
        let a_base = g * Q8_GROUP_SIZE;
        for w_idx in 0..words_per_group {
            let packed = q_row[q_base + w_idx];
            for lane in 0..Q8_WEIGHTS_PER_U32 {
                let av = f64::from(a_row[a_base + w_idx * Q8_WEIGHTS_PER_U32 + lane]);
                let q = f64::from((packed >> (lane * 8)) & 0xFF);
                dot_aq += av * q;
                sum_a += av;
            }
        }
        acc += dot_aq * scale + sum_a * bias;
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn q8_matmul_host<T: HostLlmFloat>(
    a: &HostBuffer<T>,
    q_weights: &HostBuffer<u32>,
    scales_biases: &HostBuffer<u32>,
    out: &HostBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    validate_q8_matmul_shapes(
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        out.len(),
        m,
        n,
        k,
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    let a_v: Vec<f32> = a.read().iter().map(|&v| v.to_f32_val()).collect();
    let q_guard = q_weights.read();
    let sb_guard = scales_biases.read();
    let q_v: &[u32] = &q_guard;
    let sb_v: &[u32] = &sb_guard;
    let words_per_row = k / Q8_WEIGHTS_PER_U32;
    let groups_per_row = k / Q8_GROUP_SIZE;
    let mut res = vec![T::from_f32_val(0.0); m * n];
    for row in 0..m {
        let a_row = &a_v[row * k..(row + 1) * k];
        for col in 0..n {
            let q_row = &q_v[col * words_per_row..(col + 1) * words_per_row];
            let sb_row = &sb_v[col * groups_per_row..(col + 1) * groups_per_row];
            #[allow(clippy::cast_possible_truncation)]
            let val = q8_dot_row(a_row, q_row, sb_row, k) as f32;
            res[row * n + col] = T::from_f32_val(val);
        }
    }
    drop(sb_guard);
    drop(q_guard);
    out.write().copy_from_slice(&res);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn q8_gate_up_swiglu_host<T: HostLlmFloat>(
    a: &HostBuffer<T>,
    gate_q: &HostBuffer<u32>,
    gate_sb: &HostBuffer<u32>,
    up_q: &HostBuffer<u32>,
    up_sb: &HostBuffer<u32>,
    out: &HostBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let a_v: Vec<f32> = a.read().iter().map(|&v| v.to_f32_val()).collect();
    let gq_v = gate_q.read().to_vec();
    let gsb_v = gate_sb.read().to_vec();
    let uq_v = up_q.read().to_vec();
    let usb_v = up_sb.read().to_vec();
    validate_q8_gate_up_swiglu_shapes(
        a_v.len(),
        gq_v.len(),
        gsb_v.len(),
        uq_v.len(),
        usb_v.len(),
        out.read().len(),
        m,
        n,
        k,
    )?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    let words_per_row = k / Q8_WEIGHTS_PER_U32;
    let groups_per_row = k / Q8_GROUP_SIZE;
    let mut res = vec![T::from_f32_val(0.0); m * n];
    for row in 0..m {
        let a_row = &a_v[row * k..(row + 1) * k];
        for col in 0..n {
            let g = q8_dot_row(
                a_row,
                &gq_v[col * words_per_row..(col + 1) * words_per_row],
                &gsb_v[col * groups_per_row..(col + 1) * groups_per_row],
                k,
            );
            let u = q8_dot_row(
                a_row,
                &uq_v[col * words_per_row..(col + 1) * words_per_row],
                &usb_v[col * groups_per_row..(col + 1) * groups_per_row],
                k,
            );
            let silu_g = g / (1.0 + (-g).exp());
            #[allow(clippy::cast_possible_truncation)]
            {
                res[row * n + col] = T::from_f32_val((silu_g * u) as f32);
            }
        }
    }
    out.write().copy_from_slice(&res);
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

                fn rms_norm_residual_into(
                    &self,
                    _device: &HostDevice,
                    x: &HostBuffer<$ty>,
                    residual: &HostBuffer<$ty>,
                    weight: &HostBuffer<$ty>,
                    out_sum: &HostBuffer<$ty>,
                    out_norm: &HostBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    rms_norm_residual_host(x, residual, weight, out_sum, out_norm, rows, hidden, eps)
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

                fn qk_norm_rope_kv_write_into(
                    &self,
                    _device: &HostDevice,
                    qkv: &HostBuffer<$ty>,
                    q_norm_weight: &HostBuffer<$ty>,
                    k_norm_weight: &HostBuffer<$ty>,
                    cos: &HostBuffer<$ty>,
                    sin: &HostBuffer<$ty>,
                    q_out: &HostBuffer<$ty>,
                    k_cache: &HostBuffer<$ty>,
                    v_cache: &HostBuffer<$ty>,
                    cfg: QkNormRopeKvWriteConfig,
                ) -> Result<()> {
                    qk_norm_rope_kv_write_host(
                        qkv,
                        q_norm_weight,
                        k_norm_weight,
                        cos,
                        sin,
                        q_out,
                        k_cache,
                        v_cache,
                        cfg,
                    )
                }

                fn q_norm_rope_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    q_norm_weight: &HostBuffer<$ty>,
                    cos: &HostBuffer<$ty>,
                    sin: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    batch: usize,
                    n_q: usize,
                    seq_len: usize,
                    d_head: usize,
                    pos_offset: usize,
                    eps: f32,
                    apply_q_norm: bool,
                ) -> Result<()> {
                    validate_rope_shape(q.len(), cos.len(), sin.len(), out.len(), batch, n_q, seq_len, d_head, pos_offset)?;
                    if !eps.is_finite() || eps < 0.0 {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: format!("q_norm_rope_into eps must be finite and >= 0, got {eps}"),
                        });
                    }
                    if apply_q_norm && q_norm_weight.len() != d_head {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: format!(
                                "q_norm_rope_into q_norm_weight len ({}) != d_head ({d_head})",
                                q_norm_weight.len()
                            ),
                        });
                    }
                    if batch == 0 || n_q == 0 || seq_len == 0 || d_head == 0 {
                        return Ok(());
                    }
                    let qv: Vec<f32> = q.read().iter().map(|v| v.to_f32_val()).collect();
                    let nw: Vec<f32> = q_norm_weight.read().iter().map(|v| v.to_f32_val()).collect();
                    let cv: Vec<f32> = cos.read().iter().map(|v| v.to_f32_val()).collect();
                    let sv: Vec<f32> = sin.read().iter().map(|v| v.to_f32_val()).collect();
                    let half = d_head / 2;
                    let mut out_v = out.write();
                    for b in 0..batch {
                        for h in 0..n_q {
                            for s in 0..seq_len {
                                let base = ((b * n_q + h) * seq_len + s) * d_head;
                                let inv_rms = if apply_q_norm {
                                    let mut sq = 0.0_f64;
                                    for d in 0..d_head {
                                        let v = f64::from(qv[base + d]);
                                        sq += v * v;
                                    }
                                    (1.0 / (sq / (d_head as f64) + f64::from(eps)).sqrt()) as f32
                                } else {
                                    1.0
                                };
                                let t_base = (pos_offset + s) * half;
                                for d in 0..half {
                                    let x0 = if apply_q_norm { qv[base + d] * inv_rms * nw[d] } else { qv[base + d] };
                                    let x1 = if apply_q_norm { qv[base + d + half] * inv_rms * nw[d + half] } else { qv[base + d + half] };
                                    let c = cv[t_base + d];
                                    let sn = sv[t_base + d];
                                    out_v[base + d] = <$ty as HostLlmFloat>::from_f32_val(x0 * c - x1 * sn);
                                    out_v[base + d + half] = <$ty as HostLlmFloat>::from_f32_val(x1 * c + x0 * sn);
                                }
                            }
                        }
                    }
                    Ok(())
                }
            }

            impl QuantizedMatmulOps<HostDevice, $ty> for HostQuantizedMatmulOps {
                fn q4_matmul_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    q_weights: &HostBuffer<u32>,
                    scales_biases: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    q4_matmul_host(a, q_weights, scales_biases, out, m, n, k)
                }

                fn q4_gate_up_swiglu_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    gate_q: &HostBuffer<u32>,
                    gate_sb: &HostBuffer<u32>,
                    up_q: &HostBuffer<u32>,
                    up_sb: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    q4_gate_up_swiglu_host(a, gate_q, gate_sb, up_q, up_sb, out, m, n, k)
                }

                fn q8_matmul_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    q_weights: &HostBuffer<u32>,
                    scales_biases: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    q8_matmul_host(a, q_weights, scales_biases, out, m, n, k)
                }

                fn q8_gate_up_swiglu_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    gate_q: &HostBuffer<u32>,
                    gate_sb: &HostBuffer<u32>,
                    up_q: &HostBuffer<u32>,
                    up_sb: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    q8_gate_up_swiglu_host(a, gate_q, gate_sb, up_q, up_sb, out, m, n, k)
                }

                fn q4_moe_gate_up_swiglu_indexed_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    expert_indices: &HostBuffer<u32>,
                    gate_q: &HostBuffer<u32>,
                    gate_sb: &HostBuffer<u32>,
                    up_q: &HostBuffer<u32>,
                    up_sb: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    crate::sparse_routing_ops::moe_gate_up_swiglu_indexed_host(
                        false, a, expert_indices, gate_q, gate_sb, up_q, up_sb, out, m, num_experts, top_k, n, k,
                    )
                }

                fn q4_moe_down_reduce_indexed_into(
                    &self,
                    _device: &HostDevice,
                    mlp_in: &HostBuffer<$ty>,
                    expert_indices: &HostBuffer<u32>,
                    expert_weights: &HostBuffer<f32>,
                    down_q: &HostBuffer<u32>,
                    down_sb: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                    accumulate: bool,
                ) -> Result<()> {
                    crate::sparse_routing_ops::moe_down_reduce_indexed_host(
                        false, mlp_in, expert_indices, expert_weights, down_q, down_sb, out, m, num_experts, top_k, n, k, accumulate,
                    )
                }

                fn q8_moe_gate_up_swiglu_indexed_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    expert_indices: &HostBuffer<u32>,
                    gate_q: &HostBuffer<u32>,
                    gate_sb: &HostBuffer<u32>,
                    up_q: &HostBuffer<u32>,
                    up_sb: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    crate::sparse_routing_ops::moe_gate_up_swiglu_indexed_host(
                        true, a, expert_indices, gate_q, gate_sb, up_q, up_sb, out, m, num_experts, top_k, n, k,
                    )
                }

                fn q8_moe_down_reduce_indexed_into(
                    &self,
                    _device: &HostDevice,
                    mlp_in: &HostBuffer<$ty>,
                    expert_indices: &HostBuffer<u32>,
                    expert_weights: &HostBuffer<f32>,
                    down_q: &HostBuffer<u32>,
                    down_sb: &HostBuffer<u32>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                    accumulate: bool,
                ) -> Result<()> {
                    crate::sparse_routing_ops::moe_down_reduce_indexed_host(
                        true, mlp_in, expert_indices, expert_weights, down_q, down_sb, out, m, num_experts, top_k, n, k, accumulate,
                    )
                }

                fn q4_matmul_head_masked_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    q_weights: &HostBuffer<u32>,
                    scales_biases: &HostBuffer<u32>,
                    head_weights: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                ) -> Result<()> {
                    crate::sparse_routing_ops::matmul_head_masked_host(
                        false, a, q_weights, scales_biases, head_weights, out, m, n, k, n_heads, d_head, mask_output_heads,
                    )
                }

                fn q8_matmul_head_masked_into(
                    &self,
                    _device: &HostDevice,
                    a: &HostBuffer<$ty>,
                    q_weights: &HostBuffer<u32>,
                    scales_biases: &HostBuffer<u32>,
                    head_weights: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                ) -> Result<()> {
                    crate::sparse_routing_ops::matmul_head_masked_host(
                        true, a, q_weights, scales_biases, head_weights, out, m, n, k, n_heads, d_head, mask_output_heads,
                    )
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

                fn quest_select_blocks_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k_min: &HostBuffer<$ty>,
                    k_max: &HostBuffer<$ty>,
                    out_indices: &HostBuffer<u32>,
                    cfg: QuestSelectConfig,
                ) -> Result<()> {
                    quest_select_blocks_host(q, k_min, k_max, out_indices, cfg)
                }

                fn flash_decode_multi_query_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k: &HostBuffer<$ty>,
                    v: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    flash_decode_multi_query_host(q, k, v, out, cfg, seq_q, false)
                }

                fn flash_decode_multi_query_bidirectional_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k: &HostBuffer<$ty>,
                    v: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    flash_decode_multi_query_host(q, k, v, out, cfg, seq_q, true)
                }

                fn flash_decode_head_masked_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k: &HostBuffer<$ty>,
                    v: &HostBuffer<$ty>,
                    head_weights: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                ) -> Result<()> {
                    crate::sparse_routing_ops::flash_decode_head_masked_host(
                        q, k, v, head_weights, out, cfg, 1, false, false,
                    )
                }

                fn flash_decode_multi_query_head_masked_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k: &HostBuffer<$ty>,
                    v: &HostBuffer<$ty>,
                    head_weights: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    crate::sparse_routing_ops::flash_decode_head_masked_host(
                        q, k, v, head_weights, out, cfg, seq_q, true, false,
                    )
                }

                fn flash_decode_multi_query_head_masked_bidirectional_into(
                    &self,
                    _device: &HostDevice,
                    q: &HostBuffer<$ty>,
                    k: &HostBuffer<$ty>,
                    v: &HostBuffer<$ty>,
                    head_weights: &HostBuffer<$ty>,
                    out: &HostBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    crate::sparse_routing_ops::flash_decode_head_masked_host(
                        q, k, v, head_weights, out, cfg, seq_q, true, true,
                    )
                }
            }
        )+
    };
}

impl_host_llm_ops!(f32, F16);

impl FlashAttentionDecodeOps<HostDevice, f64> for HostFlashAttentionDecodeOps {
    fn flash_decode_into(
        &self,
        _device: &HostDevice,
        _q: &HostBuffer<f64>,
        _k: &HostBuffer<f64>,
        _v: &HostBuffer<f64>,
        _out: &HostBuffer<f64>,
        _cfg: FlashDecodeConfig,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: "HostFlashAttentionDecodeOps::flash_decode_into does not support f64"
                .to_string(),
        })
    }

    fn flash_decode_paged_into(
        &self,
        _device: &HostDevice,
        _q: &HostBuffer<f64>,
        _k_blocks: &HostBuffer<f64>,
        _v_blocks: &HostBuffer<f64>,
        _block_indices: &HostBuffer<u32>,
        _out: &HostBuffer<f64>,
        _cfg: FlashDecodeConfig,
        _blocks_per_head: usize,
        _block_size: usize,
        _total_valid_tokens: usize,
    ) -> Result<()> {
        Err(HephaestusError::Unsupported {
            message: "HostFlashAttentionDecodeOps::flash_decode_paged_into does not support f64"
                .to_string(),
        })
    }

    fn quest_select_blocks_into(
        &self,
        _device: &HostDevice,
        q: &HostBuffer<f64>,
        k_min: &HostBuffer<f64>,
        k_max: &HostBuffer<f64>,
        out_indices: &HostBuffer<u32>,
        cfg: QuestSelectConfig,
    ) -> Result<()> {
        quest_select_blocks_host(q, k_min, k_max, out_indices, cfg)
    }
}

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

    #[test]
    fn host_quest_select_blocks_covers_modes_ties_nan_and_types() {
        let dev = HostDevice;

        // 1. per_kv_head = false vs true with GQA (batch=2, n_q=4, n_kv=2, d_head=2, num_blocks=6)
        let q = dev
            .upload(&[
                1.0_f32, 0.0, 0.0, 1.0, // b0 q0, q1 -> kv0
                1.0, 0.0, 1.0, 0.0, // b0 q2, q3 -> kv1
                0.0, 1.0, 0.0, 1.0, // b1 q0, q1 -> kv0
                1.0, 0.0, 0.0, 1.0, // b1 q2, q3 -> kv1
            ])
            .expect("q");
        let mut k_min = vec![0.0_f32; 2 * 2 * 6 * 2];
        let mut k_max = vec![0.0_f32; 2 * 2 * 6 * 2];
        let set_blk =
            |k_min: &mut [f32], k_max: &mut [f32], g: usize, blk: usize, x: f32, y: f32| {
                let base = (g * 6 + blk) * 2;
                k_min[base] = x;
                k_max[base] = x;
                k_min[base + 1] = y;
                k_max[base + 1] = y;
            };
        // Global winner across all 4 heads: blocks 2 and 4; tie between 1 and 3 -> 1 wins.
        for g in 0..4 {
            set_blk(&mut k_min, &mut k_max, g, 1, 1.0, 1.0);
            set_blk(&mut k_min, &mut k_max, g, 2, 3.0, 3.0);
            set_blk(&mut k_min, &mut k_max, g, 3, 1.0, 1.0);
            set_blk(&mut k_min, &mut k_max, g, 4, 2.0, 2.0);
        }
        // Make per-head order differ on g=1 (block 3 > 2, 4).
        set_blk(&mut k_min, &mut k_max, 1, 3, 10.0, 0.0);
        let k_min_buf = dev.upload(&k_min).expect("k_min");
        let k_max_buf = dev.upload(&k_max).expect("k_max");
        let cfg_shared = QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 2,
            num_blocks: 6,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        let out_shared = dev.alloc_zeroed::<u32>(2 * 2 * 4).expect("out_shared");
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q, &k_min_buf, &k_max_buf, &out_shared, cfg_shared)
            .expect("quest shared");
        // Global scores: blk1=4, blk2=12, blk3=13, blk4=8 -> top 2 middle are [2, 3].
        assert_eq!(
            out_shared.read().as_slice(),
            &[0, 2, 3, 5, 0, 2, 3, 5, 0, 2, 3, 5, 0, 2, 3, 5]
        );

        let cfg_per_head = QuestSelectConfig {
            per_kv_head: true,
            ..cfg_shared
        };
        let out_ph = dev.alloc_zeroed::<u32>(2 * 2 * 4).expect("out_ph");
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q, &k_min_buf, &k_max_buf, &out_ph, cfg_per_head)
            .expect("quest per_head");
        // g=0: blk1=1, blk2=3, blk3=1, blk4=2 -> [2, 4]
        // g=1: blk1=1, blk2=3, blk3=10, blk4=2 -> [2, 3]
        assert_eq!(&out_ph.read()[0..4], &[0, 2, 4, 5]);
        assert_eq!(&out_ph.read()[4..8], &[0, 2, 3, 5]);
        assert_eq!(&out_ph.read()[8..12], &[0, 2, 4, 5]);
        assert_eq!(&out_ph.read()[12..16], &[0, 2, 4, 5]);

        // 2. Exact tie-breaking (lowest block index wins).
        let q_tie = dev.upload(&[1.0_f32]).expect("q_tie");
        let k_tie = dev.upload(&[2.0_f32; 6]).expect("k_tie");
        let out_tie = dev.alloc_zeroed::<u32>(4).expect("out_tie");
        let cfg_tie = QuestSelectConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 1,
            num_blocks: 6,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        };
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q_tie, &k_tie, &k_tie, &out_tie, cfg_tie)
            .expect("quest tie");
        assert_eq!(out_tie.read().as_slice(), &[0, 1, 2, 5]);

        // 3. middle_pick == 0, all_selected, and num_blocks == 0.
        let cfg_zero_k = QuestSelectConfig {
            top_k_blocks: 0,
            ..cfg_tie
        };
        let out_zero_k = dev.alloc_zeroed::<u32>(2).expect("out_zero_k");
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q_tie, &k_tie, &k_tie, &out_zero_k, cfg_zero_k)
            .expect("quest zero k");
        assert_eq!(out_zero_k.read().as_slice(), &[0, 5]);

        let cfg_all = QuestSelectConfig {
            top_k_blocks: 10,
            ..cfg_tie
        };
        let out_all = dev.alloc_zeroed::<u32>(6).expect("out_all");
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q_tie, &k_tie, &k_tie, &out_all, cfg_all)
            .expect("quest all");
        assert_eq!(out_all.read().as_slice(), &[0, 1, 2, 3, 4, 5]);

        let cfg_empty = QuestSelectConfig {
            num_blocks: 0,
            ..cfg_tie
        };
        let k_empty = dev.upload(&Vec::<f32>::new()).expect("k_empty");
        let out_empty = dev.alloc_zeroed::<u32>(0).expect("out_empty");
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q_tie, &k_empty, &k_empty, &out_empty, cfg_empty)
            .expect("quest empty");

        // 4. NaN ranked strictly below -inf.
        let q_nan = dev.upload(&[1.0_f64]).expect("q_nan");
        let k_nan_min = dev
            .upload(&[0.0_f64, f64::NAN, f64::NEG_INFINITY, 1.0, 2.0, 0.0])
            .expect("k_nan_min");
        let k_nan_max = dev
            .upload(&[0.0_f64, 100.0, f64::NEG_INFINITY, 1.0, 2.0, 0.0])
            .expect("k_nan_max");
        let out_nan = dev.alloc_zeroed::<u32>(5).expect("out_nan");
        let cfg_nan = QuestSelectConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 1,
            num_blocks: 6,
            top_k_blocks: 3,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        };
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q_nan, &k_nan_min, &k_nan_max, &out_nan, cfg_nan)
            .expect("quest nan f64");
        // Middle blocks: 1=NaN, 2=-inf, 3=1.0, 4=2.0 -> top 3 are [2, 3, 4], excluding NaN block 1!
        assert_eq!(out_nan.read().as_slice(), &[0, 2, 3, 4, 5]);

        // 5. F16 parity.
        let q_16 = dev
            .upload(&[F16::from_f32(1.0), F16::from_f32(-1.0)])
            .expect("q_16");
        let k_min_16 = dev
            .upload(
                &[
                    0.0_f32, 0.0, -5.0, -1.0, 0.0, 0.0, 1.0, -3.0, 0.5, 0.5, 0.0, 0.0,
                ]
                .into_iter()
                .map(F16::from_f32)
                .collect::<Vec<_>>(),
            )
            .expect("k_min_16");
        let k_max_16 = dev
            .upload(
                &[
                    0.0_f32, 0.0, 1.0, 1.0, 0.5, -0.5, 2.0, -1.0, 0.5, 0.5, 0.0, 0.0,
                ]
                .into_iter()
                .map(F16::from_f32)
                .collect::<Vec<_>>(),
            )
            .expect("k_max_16");
        let out_16 = dev.alloc_zeroed::<u32>(4).expect("out_16");
        let cfg_16 = QuestSelectConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 2,
            num_blocks: 6,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        };
        HostFlashAttentionDecodeOps
            .quest_select_blocks_into(&dev, &q_16, &k_min_16, &k_max_16, &out_16, cfg_16)
            .expect("quest f16");
        // Scores: blk1 = max(-5,1)+max(1,-1)=2, blk2 = max(0,0.5)+max(0,0.5)=1,
        //         blk3 = max(1,2)+max(3,1)=5, blk4 = max(0.5,0.5)+max(-0.5,-0.5)=0
        // Top 2: [1, 3].
        assert_eq!(out_16.read().as_slice(), &[0, 1, 3, 5]);
    }

    #[test]
    fn host_invert_unit_lower_tri_handles_f32_f64_f16_and_edges() {
        let dev = HostDevice;
        // 3x3 unit lower-triangular with garbage diag and strict upper.
        let mat3 = [
            f64::NAN,
            f64::INFINITY,
            -999.0,
            0.99,
            1e9,
            f64::NEG_INFINITY,
            -0.99,
            0.99,
            42.0,
        ];
        let a64 = dev.upload(&mat3).expect("a64");
        let o64 = dev.alloc_zeroed::<f64>(9).expect("o64");
        HostLinearAttentionOps
            .invert_unit_lower_tri_into(&dev, &a64, &o64, 1, 3)
            .expect("host trinv f64");
        let g64 = o64.read();
        // L * T == I
        for r in 0..3 {
            for c in 0..3 {
                let mut sum = 0.0_f64;
                for k in 0..3 {
                    let l_rk = if r == k {
                        1.0
                    } else if r > k {
                        mat3[r * 3 + k]
                    } else {
                        0.0
                    };
                    sum += l_rk * g64[k * 3 + c];
                }
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((sum - expected).abs() < 1e-12, "r={r} c={c}: {sum}");
            }
        }
        assert_eq!(g64[1], 0.0);
        assert_eq!(g64[2], 0.0);
        assert_eq!(g64[5], 0.0);

        let a32 = dev
            .upload(&mat3.iter().map(|&v| v as f32).collect::<Vec<_>>())
            .expect("a32");
        let o32 = dev.alloc_zeroed::<f32>(9).expect("o32");
        HostLinearAttentionOps
            .invert_unit_lower_tri_into(&dev, &a32, &o32, 1, 3)
            .expect("host trinv f32");
        for (i, (&got, &exp)) in o32.read().iter().zip(g64.iter()).enumerate() {
            assert!(
                (f64::from(got) - exp).abs() < 1e-6,
                "f32[{i}]: {got} vs {exp}"
            );
        }

        let a16 = dev
            .upload(
                &mat3
                    .iter()
                    .map(|&v| F16::from_f32(v as f32))
                    .collect::<Vec<_>>(),
            )
            .expect("a16");
        let o16 = dev.alloc_zeroed::<F16>(9).expect("o16");
        HostLinearAttentionOps
            .invert_unit_lower_tri_into(&dev, &a16, &o16, 1, 3)
            .expect("host trinv f16");
        for (i, (&got, &exp)) in o16.read().iter().zip(g64.iter()).enumerate() {
            assert!(
                (f64::from(got.to_f32()) - exp).abs() < 5e-3,
                "f16[{i}]: {} vs {exp}",
                got.to_f32()
            );
        }

        // Aliasing (even zero-dim) and n > 64 rejected.
        assert!(matches!(
            HostLinearAttentionOps.invert_unit_lower_tri_into(&dev, &a32, &a32, 0, 0),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        let big = dev.alloc_zeroed::<f32>(65 * 65).expect("big");
        let big_o = dev.alloc_zeroed::<f32>(65 * 65).expect("big_o");
        assert!(matches!(
            HostLinearAttentionOps.invert_unit_lower_tri_into(&dev, &big, &big_o, 1, 65),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
    }

    #[test]
    fn host_q4_matmul_swiglu_and_fused_norm_rope_contracts() {
        let dev = HostDevice;
        let m = 2usize;
        let n = 5usize;
        let k = 128usize;
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let wg: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
            .collect();
        let wu: Vec<f32> = (0..n * k)
            .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.04)
            .collect();
        let qg = hephaestus_core::quantize_q4_group64_f32(&wg, n, k).expect("qg");
        let qu = hephaestus_core::quantize_q4_group64_f32(&wu, n, k).expect("qu");
        let dg = hephaestus_core::dequantize_q4_group64_f32(&qg.q_weights, &qg.scales_biases, n, k)
            .expect("dg");
        let du = hephaestus_core::dequantize_q4_group64_f32(&qu.q_weights, &qu.scales_biases, n, k)
            .expect("du");

        let ga = dev.upload(&a).expect("ga");
        let ggq = dev.upload(&qg.q_weights).expect("ggq");
        let ggsb = dev.upload(&qg.scales_biases).expect("ggsb");
        let guq = dev.upload(&qu.q_weights).expect("guq");
        let gusb = dev.upload(&qu.scales_biases).expect("gusb");
        let gout_mm = dev.alloc_zeroed::<f32>(m * n).expect("mm");
        let gout_sw = dev.alloc_zeroed::<f32>(m * n).expect("sw");

        HostQuantizedMatmulOps
            .q4_matmul_into(&dev, &ga, &ggq, &ggsb, &gout_mm, m, n, k)
            .expect("q4_matmul");
        HostQuantizedMatmulOps
            .q4_gate_up_swiglu_into(&dev, &ga, &ggq, &ggsb, &guq, &gusb, &gout_sw, m, n, k)
            .expect("q4_swiglu");

        for row in 0..m {
            for col in 0..n {
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for kk in 0..k {
                    g += f64::from(a[row * k + kk]) * f64::from(dg[col * k + kk]);
                    u += f64::from(a[row * k + kk]) * f64::from(du[col * k + kk]);
                }
                let sw = (g / (1.0 + (-g).exp())) * u;
                assert!((f64::from(gout_mm.read()[row * n + col]) - g).abs() < 1e-4);
                assert!((f64::from(gout_sw.read()[row * n + col]) - sw).abs() < 1e-4);
            }
        }

        // Fused ResidualAdd + RMSNorm in-place
        let x = dev.upload(&[1.0_f32, -2.0, 3.0, -4.0]).expect("x");
        let r = dev.upload(&[0.5_f32, 1.0, -0.5, 2.0]).expect("r");
        let w = dev.upload(&[1.0_f32, 2.0, 0.5, 1.5]).expect("w");
        let norm = dev.alloc_zeroed::<f32>(4).expect("norm");
        HostRmsNormOps
            .rms_norm_residual_into(&dev, &x, &r, &w, &x, &norm, 1, 4, 1e-6)
            .expect("rms_norm_residual");
        assert_eq!(&x.read()[..], &[1.5_f32, -1.0, 2.5, -2.0]);
        assert!(norm.read().iter().all(|v| v.is_finite()));

        // Fused QK-Norm + RoPE + KV-Write
        let qkv = dev.upload(&[0.5_f32; 8 * 4]).expect("qkv");
        let qw = dev.upload(&[1.0_f32; 4]).expect("qw");
        let kw = dev.upload(&[1.0_f32; 4]).expect("kw");
        let cos = dev.upload(&[1.0_f32; 4 * 2]).expect("cos");
        let sin = dev.upload(&[0.0_f32; 4 * 2]).expect("sin");
        let q_out = dev.alloc_zeroed::<f32>(4 * 4).expect("q_out");
        let k_cache = dev.alloc_zeroed::<f32>(2 * 4 * 4).expect("k_cache");
        let v_cache = dev.alloc_zeroed::<f32>(2 * 4 * 4).expect("v_cache");
        HostRotaryEmbeddingOps
            .qk_norm_rope_kv_write_into(
                &dev,
                &qkv,
                &qw,
                &kw,
                &cos,
                &sin,
                &q_out,
                &k_cache,
                &v_cache,
                QkNormRopeKvWriteConfig {
                    batch: 1,
                    seq_len: 1,
                    n_q: 4,
                    n_kv: 2,
                    d_head: 4,
                    pos_offset: 1,
                    kv_stride: 4,
                    kv_write_offset: 1,
                    eps: 1e-6,
                    apply_qk_norm: true,
                },
            )
            .expect("qk_norm_rope_kv_write");
        for &v in q_out.read().iter() {
            assert!((v - 1.0).abs() < 1e-4, "expected normalized 1.0, got {v}");
        }
    }

    #[test]
    fn host_q8_matmul_and_swiglu_contracts() {
        let dev = HostDevice;
        let m = 2usize;
        let n = 5usize;
        let k = 128usize;
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let wg: Vec<f32> = (0..n * k)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.05)
            .collect();
        let wu: Vec<f32> = (0..n * k)
            .map(|i| ((i * 11 % 29) as f32 - 14.0) * 0.04)
            .collect();
        let qg = hephaestus_core::quantize_q8_group64_f32(&wg, n, k).expect("qg");
        let qu = hephaestus_core::quantize_q8_group64_f32(&wu, n, k).expect("qu");
        let dg = hephaestus_core::dequantize_q8_group64_f32(&qg.q_weights, &qg.scales_biases, n, k)
            .expect("dg");
        let du = hephaestus_core::dequantize_q8_group64_f32(&qu.q_weights, &qu.scales_biases, n, k)
            .expect("du");

        let ga = dev.upload(&a).expect("ga");
        let ggq = dev.upload(&qg.q_weights).expect("ggq");
        let ggsb = dev.upload(&qg.scales_biases).expect("ggsb");
        let guq = dev.upload(&qu.q_weights).expect("guq");
        let gusb = dev.upload(&qu.scales_biases).expect("gusb");
        let gout_mm = dev.alloc_zeroed::<f32>(m * n).expect("mm");
        let gout_sw = dev.alloc_zeroed::<f32>(m * n).expect("sw");

        HostQuantizedMatmulOps
            .q8_matmul_into(&dev, &ga, &ggq, &ggsb, &gout_mm, m, n, k)
            .expect("q8_matmul");
        HostQuantizedMatmulOps
            .q8_gate_up_swiglu_into(&dev, &ga, &ggq, &ggsb, &guq, &gusb, &gout_sw, m, n, k)
            .expect("q8_swiglu");

        for row in 0..m {
            for col in 0..n {
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for kk in 0..k {
                    g += f64::from(a[row * k + kk]) * f64::from(dg[col * k + kk]);
                    u += f64::from(a[row * k + kk]) * f64::from(du[col * k + kk]);
                }
                let sw = (g / (1.0 + (-g).exp())) * u;
                assert!((f64::from(gout_mm.read()[row * n + col]) - g).abs() < 1e-4);
                assert!((f64::from(gout_sw.read()[row * n + col]) - sw).abs() < 1e-4);
            }
        }
    }
}
