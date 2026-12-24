//! CUDA implementations of [`hephaestus_core::RmsNormOps`],
//! [`hephaestus_core::RotaryEmbeddingOps`], and [`hephaestus_core::SwiGluOps`]
//! for `f32` and `eunomia::F16` with `f32` internal math.

use std::any::TypeId;

use eunomia::{F16, Pod};
use hephaestus_core::{
    BlockWidth, ComputeDevice, DeviceBuffer, FlashAttentionDecodeOps, FlashDecodeConfig,
    HephaestusError, LinearAttentionOps, QuestSelectConfig, Result, RmsNormOps, RotaryEmbeddingOps,
    SwiGluOps, to_u32, validate_flash_decode_config, validate_flash_decode_paged_config,
    validate_flash_decode_paged_two_tier_config, validate_flash_decode_two_tier_config,
    validate_quest_select_config, validate_rms_norm_shape, validate_rope_shape,
    validate_swiglu_shape, validate_unit_lower_tri_shape,
};

use crate::application::pipeline::{
    LaunchConfig, PipelineKey, cached_kernel, grid_size, launch_kernel,
};
use crate::device_ptr::DevicePtr;
use crate::infrastructure::buffer::CudaBuffer;
use crate::infrastructure::device::CudaDevice;

trait CudaLlmScalar: Pod {
    const PRELUDE: &'static str;
    const TYPE_TOKEN: &'static str;
    const TO_F32_OPEN: &'static str;
    const TO_F32_CLOSE: &'static str;
    const FROM_F32_OPEN: &'static str;
    const FROM_F32_CLOSE: &'static str;
}

impl CudaLlmScalar for f32 {
    const PRELUDE: &'static str = "";
    const TYPE_TOKEN: &'static str = "float";
    const TO_F32_OPEN: &'static str = "";
    const TO_F32_CLOSE: &'static str = "";
    const FROM_F32_OPEN: &'static str = "";
    const FROM_F32_CLOSE: &'static str = "";
}

impl CudaLlmScalar for F16 {
    const PRELUDE: &'static str = "#include <cuda_fp16.h>\n";
    const TYPE_TOKEN: &'static str = "__half";
    const TO_F32_OPEN: &'static str = "__half2float(";
    const TO_F32_CLOSE: &'static str = ")";
    const FROM_F32_OPEN: &'static str = "__float2half(";
    const FROM_F32_CLOSE: &'static str = ")";
}

fn rms_norm_source<T: CudaLlmScalar>() -> String {
    format!(
        r#"{prelude}extern "C" __global__ void rms_norm_kernel(
    const {ty}* x,
    const {ty}* weight,
    {ty}* out,
    unsigned int rows,
    unsigned int hidden,
    float eps
) {{
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[256];
    unsigned int tid = threadIdx.x;
    unsigned int base = row * hidden;
    float sum_sq = 0.0f;
    for (unsigned int i = tid; i < hidden; i += 256u) {{
        float v = {to_o}x[base + i]{to_c};
        sum_sq += v * v;
    }}
    smem[tid] = sum_sq;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1u) {{
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }}
    float scale = rsqrtf(smem[0] / (float)hidden + eps);
    for (unsigned int i = tid; i < hidden; i += 256u) {{
        float v = {to_o}x[base + i]{to_c};
        float w = {to_o}weight[i]{to_c};
        out[base + i] = {from_o}(v * scale * w){from_c};
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        to_o = T::TO_F32_OPEN,
        to_c = T::TO_F32_CLOSE,
        from_o = T::FROM_F32_OPEN,
        from_c = T::FROM_F32_CLOSE,
    )
}

fn rope_source<T: CudaLlmScalar>() -> String {
    format!(
        r#"{prelude}extern "C" __global__ void rope_kernel(
    const {ty}* x,
    const {ty}* cos_tbl,
    const {ty}* sin_tbl,
    {ty}* out,
    unsigned int seq_len,
    unsigned int half_dim,
    unsigned int pos_offset,
    unsigned int total_pairs
) {{
    unsigned int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= total_pairs) return;
    unsigned int d = pair % half_dim;
    unsigned int tmp = pair / half_dim;
    unsigned int s = tmp % seq_len;
    unsigned int bh = tmp / seq_len;
    unsigned int base = bh * (seq_len * half_dim * 2u) + s * (half_dim * 2u) + d;
    unsigned int tbl_idx = (pos_offset + s) * half_dim + d;
    float x0 = {to_o}x[base]{to_c};
    float x1 = {to_o}x[base + half_dim]{to_c};
    float c = {to_o}cos_tbl[tbl_idx]{to_c};
    float sn = {to_o}sin_tbl[tbl_idx]{to_c};
    out[base] = {from_o}(x0 * c - x1 * sn){from_c};
    out[base + half_dim] = {from_o}(x0 * sn + x1 * c){from_c};
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        to_o = T::TO_F32_OPEN,
        to_c = T::TO_F32_CLOSE,
        from_o = T::FROM_F32_OPEN,
        from_c = T::FROM_F32_CLOSE,
    )
}

fn swiglu_source<T: CudaLlmScalar>() -> String {
    format!(
        r#"{prelude}extern "C" __global__ void swiglu_kernel(
    const {ty}* gate,
    const {ty}* up,
    {ty}* out,
    unsigned int len
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    float g = {to_o}gate[i]{to_c};
    float u = {to_o}up[i]{to_c};
    float e = expf(-fabsf(g));
    float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    float silu = (g < -3.402823466e+38f) ? -0.0f : (g * sig);
    out[i] = {from_o}(silu * u){from_c};
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        to_o = T::TO_F32_OPEN,
        to_c = T::TO_F32_CLOSE,
        from_o = T::FROM_F32_OPEN,
        from_c = T::FROM_F32_CLOSE,
    )
}

fn dispatch_rms_norm<T: CudaLlmScalar>(
    device: &CudaDevice,
    x: &CudaBuffer<T>,
    weight: &CudaBuffer<T>,
    out: &CudaBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    validate_rms_norm_shape(x.len(), weight.len(), out.len(), rows, hidden, eps)?;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let mut rows_u32 = to_u32(rows, "rms_norm rows")?;
    let mut hidden_u32 = to_u32(hidden, "rms_norm hidden")?;
    let mut eps_val = eps;
    let mut x_ptr = x.raw();
    let mut w_ptr = weight.raw();
    let mut o_ptr = out.raw();
    let kernel = cached_kernel(
        device,
        PipelineKey::RmsNorm {
            scalar: TypeId::of::<T>(),
        },
        "rms_norm_kernel",
        rms_norm_source::<T>,
    )?;
    let mut args = [
        core::ptr::addr_of_mut!(x_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(w_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(o_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(rows_u32).cast::<u32>().cast(),
        core::ptr::addr_of_mut!(hidden_u32).cast::<u32>().cast(),
        core::ptr::addr_of_mut!(eps_val).cast::<f32>().cast(),
    ];
    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(rows_u32, BlockWidth::DEFAULT),
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rope<T: CudaLlmScalar>(
    device: &CudaDevice,
    x: &CudaBuffer<T>,
    cos: &CudaBuffer<T>,
    sin: &CudaBuffer<T>,
    out: &CudaBuffer<T>,
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    let total_pairs = validate_rope_shape(
        x.len(),
        cos.len(),
        sin.len(),
        out.len(),
        batch,
        heads,
        seq_len,
        head_dim,
        pos_offset,
    )?;
    if total_pairs == 0 {
        return Ok(());
    }
    let width = BlockWidth::DEFAULT;
    let mut seq_u32 = to_u32(seq_len, "rope seq_len")?;
    let mut half_u32 = to_u32(head_dim / 2, "rope half_dim")?;
    let mut pos_u32 = to_u32(pos_offset, "rope pos_offset")?;
    let mut pairs_u32 = to_u32(total_pairs, "rope total_pairs")?;
    let mut x_ptr = x.raw();
    let mut c_ptr = cos.raw();
    let mut s_ptr = sin.raw();
    let mut o_ptr = out.raw();
    let kernel = cached_kernel(
        device,
        PipelineKey::Rope {
            scalar: TypeId::of::<T>(),
            width: width.get(),
        },
        "rope_kernel",
        rope_source::<T>,
    )?;
    let mut args = [
        core::ptr::addr_of_mut!(x_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(c_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(s_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(o_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(seq_u32).cast::<u32>().cast(),
        core::ptr::addr_of_mut!(half_u32).cast::<u32>().cast(),
        core::ptr::addr_of_mut!(pos_u32).cast::<u32>().cast(),
        core::ptr::addr_of_mut!(pairs_u32).cast::<u32>().cast(),
    ];
    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid_size(total_pairs, width)?, width),
        &mut args,
    )
}

fn dispatch_swiglu<T: CudaLlmScalar>(
    device: &CudaDevice,
    gate: &CudaBuffer<T>,
    up: &CudaBuffer<T>,
    out: &CudaBuffer<T>,
    len: usize,
) -> Result<()> {
    validate_swiglu_shape(gate.len(), up.len(), out.len(), len)?;
    if len == 0 {
        return Ok(());
    }
    let width = BlockWidth::DEFAULT;
    let mut len_u32 = to_u32(len, "swiglu len")?;
    let mut g_ptr = gate.raw();
    let mut u_ptr = up.raw();
    let mut o_ptr = out.raw();
    let kernel = cached_kernel(
        device,
        PipelineKey::SwiGlu {
            scalar: TypeId::of::<T>(),
            width: width.get(),
        },
        "swiglu_kernel",
        swiglu_source::<T>,
    )?;
    let mut args = [
        core::ptr::addr_of_mut!(g_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(u_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(o_ptr).cast::<DevicePtr>().cast(),
        core::ptr::addr_of_mut!(len_u32).cast::<u32>().cast(),
    ];
    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid_size(len, width)?, width),
        &mut args,
    )
}

/// CUDA device marker implementing [`hephaestus_core::RmsNormOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaRmsNormOps;

/// CUDA device marker implementing [`hephaestus_core::RotaryEmbeddingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaRotaryEmbeddingOps;

/// CUDA device marker implementing [`hephaestus_core::SwiGluOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaSwiGluOps;

/// CUDA device marker implementing [`hephaestus_core::FlashAttentionDecodeOps`]
/// (CPU reference fallback pending native CUDA kernel).
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaFlashAttentionDecodeOps;

#[allow(clippy::too_many_arguments)]
fn flash_decode_fallback<T: Pod>(
    device: &CudaDevice,
    q: &CudaBuffer<T>,
    k: &CudaBuffer<T>,
    v: &CudaBuffer<T>,
    block_indices: Option<&CudaBuffer<u32>>,
    out: &CudaBuffer<T>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    effective_len: usize,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) -> Result<()> {
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    let q_vals: Vec<f32> = device.download_owned(q)?.into_iter().map(to_f32).collect();
    let k_vals: Vec<f32> = device.download_owned(k)?.into_iter().map(to_f32).collect();
    let v_vals: Vec<f32> = device.download_owned(v)?.into_iter().map(to_f32).collect();
    let bt_vals = match block_indices {
        Some(bt) => Some(device.download_owned(bt)?),
        None => None,
    };
    let mut out_host = vec![from_f32(0.0); out.len()];
    let sink_end = cfg.num_sink_tokens.min(effective_len);
    let win_start = match cfg.window_size {
        Some(w) => effective_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + effective_len.saturating_sub(win_start);
    if total_visible == 0 {
        return device.write_buffer(out, &out_host);
    }
    let n_rep = cfg.n_q / cfg.n_kv;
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
                out_host[qo_base + d] = from_f32(acc[d] * inv);
            }
        }
    }
    device.write_buffer(out, &out_host)
}

#[allow(clippy::too_many_arguments)]
fn flash_decode_two_tier_fallback<T: Pod>(
    device: &CudaDevice,
    q: &CudaBuffer<T>,
    k1: &CudaBuffer<T>,
    v1: &CudaBuffer<T>,
    block_indices: Option<&CudaBuffer<u32>>,
    k2: &CudaBuffer<T>,
    v2: &CudaBuffer<T>,
    out: &CudaBuffer<T>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    tier1_len: usize,
    kv2_stride: usize,
    kv2_len: usize,
    to_f32: fn(T) -> f32,
    from_f32: fn(f32) -> T,
) -> Result<()> {
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    let q_vals: Vec<f64> = device
        .download_owned(q)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let k1_vals: Vec<f64> = device
        .download_owned(k1)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let v1_vals: Vec<f64> = device
        .download_owned(v1)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let k2_vals: Vec<f64> = device
        .download_owned(k2)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let v2_vals: Vec<f64> = device
        .download_owned(v2)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let bt_vals = match block_indices {
        Some(bt) => Some(device.download_owned(bt)?),
        None => None,
    };
    let mut out_host = vec![from_f32(0.0); out.len()];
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
        return device.write_buffer(out, &out_host);
    }
    let n_rep = cfg.n_q / cfg.n_kv;
    let scale = f64::from(cfg.scale);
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
                #[allow(clippy::cast_possible_truncation)]
                let val = (acc[d] * inv) as f32;
                out_host[qo_base + d] = from_f32(val);
            }
        }
    }
    device.write_buffer(out, &out_host)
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

fn quest_select_blocks_fallback<T: Pod>(
    device: &CudaDevice,
    q: &CudaBuffer<T>,
    k_min: &CudaBuffer<T>,
    k_max: &CudaBuffer<T>,
    out_indices: &CudaBuffer<u32>,
    cfg: QuestSelectConfig,
    to_f32: fn(T) -> f32,
) -> Result<()> {
    let blocks_per_head =
        validate_quest_select_config(q.len(), k_min.len(), k_max.len(), out_indices.len(), cfg)?;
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

    let mut results = vec![0_u32; out_indices.len()];
    let to_u32_idx = |idx: usize| -> Result<u32> { to_u32(idx, "quest_select block index") };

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
        return device.write_buffer(out_indices, &results);
    }

    let q_vals: Vec<f64> = device
        .download_owned(q)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let k_min_vals: Vec<f64> = device
        .download_owned(k_min)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();
    let k_max_vals: Vec<f64> = device
        .download_owned(k_max)?
        .into_iter()
        .map(|v| f64::from(to_f32(v)))
        .collect();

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
                dot += quest_max_nan_prop(qv * k_min_vals[k_base + d], qv * k_max_vals[k_base + d]);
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
    device.write_buffer(out_indices, &results)
}

macro_rules! impl_cuda_llm_ops {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RmsNormOps<CudaDevice, $ty> for CudaRmsNormOps {
                fn rms_norm_into(
                    &self,
                    device: &CudaDevice,
                    x: &CudaBuffer<$ty>,
                    weight: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    dispatch_rms_norm(device, x, weight, out, rows, hidden, eps)
                }
            }

            impl RotaryEmbeddingOps<CudaDevice, $ty> for CudaRotaryEmbeddingOps {
                fn rope_into(
                    &self,
                    device: &CudaDevice,
                    x: &CudaBuffer<$ty>,
                    cos: &CudaBuffer<$ty>,
                    sin: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    batch: usize,
                    heads: usize,
                    seq_len: usize,
                    head_dim: usize,
                    pos_offset: usize,
                ) -> Result<()> {
                    dispatch_rope(device, x, cos, sin, out, batch, heads, seq_len, head_dim, pos_offset)
                }
            }

            impl SwiGluOps<CudaDevice, $ty> for CudaSwiGluOps {
                fn swiglu_into(
                    &self,
                    device: &CudaDevice,
                    gate: &CudaBuffer<$ty>,
                    up: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    len: usize,
                ) -> Result<()> {
                    dispatch_swiglu(device, gate, up, out, len)
                }
            }
        )+
    };
}

macro_rules! impl_cuda_flash_decode {
    ($($ty:ty => ($to:expr, $from:expr)),+ $(,)?) => {
        $(
            impl FlashAttentionDecodeOps<CudaDevice, $ty> for CudaFlashAttentionDecodeOps {
                fn flash_decode_into(
                    &self,
                    device: &CudaDevice,
                    q: &CudaBuffer<$ty>,
                    k: &CudaBuffer<$ty>,
                    v: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                ) -> Result<()> {
                    validate_flash_decode_config(q.len(), k.len(), v.len(), out.len(), cfg)?;
                    flash_decode_fallback(device, q, k, v, None, out, cfg, 0, 1, cfg.kv_len, $to, $from)
                }

                fn flash_decode_paged_into(
                    &self,
                    device: &CudaDevice,
                    q: &CudaBuffer<$ty>,
                    k_blocks: &CudaBuffer<$ty>,
                    v_blocks: &CudaBuffer<$ty>,
                    block_indices: &CudaBuffer<u32>,
                    out: &CudaBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    blocks_per_head: usize,
                    block_size: usize,
                    total_valid_tokens: usize,
                ) -> Result<()> {
                    validate_flash_decode_paged_config(
                        q.len(),
                        k_blocks.len(),
                        v_blocks.len(),
                        block_indices.len(),
                        out.len(),
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_valid_tokens,
                    )?;
                    flash_decode_fallback(
                        device,
                        q,
                        k_blocks,
                        v_blocks,
                        Some(block_indices),
                        out,
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_valid_tokens,
                        $to,
                        $from,
                    )
                }

                fn flash_decode_two_tier_into(
                    &self,
                    device: &CudaDevice,
                    q: &CudaBuffer<$ty>,
                    k1: &CudaBuffer<$ty>,
                    v1: &CudaBuffer<$ty>,
                    k2: &CudaBuffer<$ty>,
                    v2: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    kv2_stride: usize,
                    kv2_len: usize,
                ) -> Result<()> {
                    validate_flash_decode_two_tier_config(
                        q.len(),
                        k1.len(),
                        v1.len(),
                        k2.len(),
                        v2.len(),
                        out.len(),
                        cfg,
                        kv2_stride,
                        kv2_len,
                    )?;
                    flash_decode_two_tier_fallback(
                        device,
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
                        $to,
                        $from,
                    )
                }

                fn flash_decode_paged_two_tier_into(
                    &self,
                    device: &CudaDevice,
                    q: &CudaBuffer<$ty>,
                    k_blocks: &CudaBuffer<$ty>,
                    v_blocks: &CudaBuffer<$ty>,
                    block_indices: &CudaBuffer<u32>,
                    k_tail: &CudaBuffer<$ty>,
                    v_tail: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    blocks_per_head: usize,
                    block_size: usize,
                    total_paged_tokens: usize,
                    tail_stride: usize,
                    tail_len: usize,
                ) -> Result<()> {
                    validate_flash_decode_paged_two_tier_config(
                        q.len(),
                        k_blocks.len(),
                        v_blocks.len(),
                        block_indices.len(),
                        k_tail.len(),
                        v_tail.len(),
                        out.len(),
                        cfg,
                        blocks_per_head,
                        block_size,
                        total_paged_tokens,
                        tail_stride,
                        tail_len,
                    )?;
                    flash_decode_two_tier_fallback(
                        device,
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
                        $to,
                        $from,
                    )
                }

                fn quest_select_blocks_into(
                    &self,
                    device: &CudaDevice,
                    q: &CudaBuffer<$ty>,
                    k_min: &CudaBuffer<$ty>,
                    k_max: &CudaBuffer<$ty>,
                    out_indices: &CudaBuffer<u32>,
                    cfg: QuestSelectConfig,
                ) -> Result<()> {
                    quest_select_blocks_fallback(device, q, k_min, k_max, out_indices, cfg, $to)
                }
            }
        )+
    };
}

impl_cuda_flash_decode!(
    f32 => (|v| v, |v| v),
    F16 => (F16::to_f32, F16::from_f32),
);

impl_cuda_llm_ops!(f32, F16);

/// Provider-owned implementation of [`hephaestus_core::LinearAttentionOps`] for CUDA.
///
/// Currently uses an `f64` host-snapshot forward-substitution fallback.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaLinearAttentionOps;

fn invert_unit_lower_tri_cuda_fallback<T: Pod>(
    device: &CudaDevice,
    a: &CudaBuffer<T>,
    out: &CudaBuffer<T>,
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
    validate_unit_lower_tri_shape(a.len(), out.len(), batch, n)?;
    if batch == 0 || n == 0 {
        return Ok(());
    }
    let a_host = device.download_owned(a)?;
    let mut o_host = vec![from_f64(0.0); out.len()];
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
                    acc += to_f64(a_host[row_base + k]) * tk;
                }
                col_buf[r] = -acc;
            }
            for (r, &val) in col_buf.iter().enumerate() {
                o_host[base + r * n + col] = from_f64(val);
            }
        }
    }
    device.write_buffer(out, &o_host)
}

macro_rules! impl_cuda_linear_attn_ops {
    ($($ty:ty => ($to:expr, $from:expr)),+ $(,)?) => {
        $(
            impl LinearAttentionOps<CudaDevice, $ty> for CudaLinearAttentionOps {
                #[allow(clippy::cast_possible_truncation)]
                fn invert_unit_lower_tri_into(
                    &self,
                    device: &CudaDevice,
                    a: &CudaBuffer<$ty>,
                    out: &CudaBuffer<$ty>,
                    batch: usize,
                    n: usize,
                ) -> Result<()> {
                    invert_unit_lower_tri_cuda_fallback(device, a, out, batch, n, $to, $from)
                }
            }
        )+
    };
}

impl_cuda_linear_attn_ops!(
    f32 => (f64::from, |v| v as f32),
    f64 => (|v| v, |v| v),
    F16 => (|v: F16| f64::from(v.to_f32()), |v| F16::from_f32(v as f32)),
);
