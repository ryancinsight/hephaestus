//! WGPU implementation of [`hephaestus_core::FlashAttentionDecodeOps`].
//!
//! Single-token fused Split-K Flash-Decoding with native GQA (`kv_head = q_head / n_rep`),
//! `f32` online-softmax accumulation for both `f32` and `eunomia::F16`, contiguous
//! (full, sliding-window, sink+window) and paged/block-sparse modes, and
//! `subgroupAdd` reduction with automatic `var<workgroup>` fallback (no
//! `enable subgroups;` directive — naga 30.0.2 rejects it).
//!
//! Output accumulators live exclusively in per-thread registers so shared
//! memory stays at 128 bytes regardless of `d_head` (up to 256), well below
//! Metal's 16,352-byte workgroup limit.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    ComputeDevice, DeviceBuffer, DeviceFeature, DialectScalar, FlashAttentionDecodeOps,
    FlashDecodeConfig, HephaestusError, Result, Wgsl, validate_flash_decode_config,
    validate_flash_decode_paged_config,
};

use crate::application::pipeline::{cached_pipeline, try_cached_pipeline};
use crate::application::strided::to_u32;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

const SPLIT_K_THRESHOLD: usize = 512;
const SPLIT_K_TARGET_TOKENS: usize = 128;
const SPLIT_K_MAX_SPLITS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeMeta {
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    sink_end: u32,
    win_start: u32,
    total_visible: u32,
    num_splits: u32,
    split_len: u32,
    blocks_per_head: u32,
    block_size: u32,
    scale: f32,
}

const _: () = assert!(core::mem::size_of::<FlashDecodeMeta>() == 48);

const WGSL_FLASH_DECODE_META: &str = r"struct FlashDecodeMeta {
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    sink_end: u32,
    win_start: u32,
    total_visible: u32,
    num_splits: u32,
    split_len: u32,
    blocks_per_head: u32,
    block_size: u32,
    scale: f32,
}
";

struct FlashDecodeSingleKernel;
struct FlashDecodeSplitKernel;
struct FlashDecodePagedSingleKernel;
struct FlashDecodePagedSplitKernel;
struct FlashDecodeMergeKernel;

/// WGPU device marker implementing [`FlashAttentionDecodeOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuFlashAttentionDecodeOps;

fn d_cap_for_head_dim(d_head: usize) -> usize {
    let per_lane = d_head.div_ceil(32);
    if per_lane <= 1 {
        1
    } else if per_lane <= 2 {
        2
    } else if per_lane <= 4 {
        4
    } else {
        8
    }
}

fn visible_window(
    effective_len: usize,
    window_size: Option<usize>,
    num_sink_tokens: usize,
) -> (usize, usize, usize) {
    let sink_end = num_sink_tokens.min(effective_len);
    let win_start = match window_size {
        Some(w) => effective_len.saturating_sub(w).max(sink_end),
        None => sink_end,
    };
    let total_visible = sink_end + effective_len.saturating_sub(win_start);
    (sink_end, win_start, total_visible)
}

fn choose_num_splits(total_visible: usize) -> usize {
    if total_visible <= SPLIT_K_THRESHOLD {
        1
    } else {
        total_visible
            .div_ceil(SPLIT_K_TARGET_TOKENS)
            .clamp(2, SPLIT_K_MAX_SPLITS)
    }
}

fn flash_decode_stage1_shader<T: DialectScalar<Wgsl>>(
    d_cap: usize,
    is_paged: bool,
    is_split: bool,
    use_subgroups: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let (out_bindings, write_out) = if is_split {
        let bt_binding = if is_paged {
            "\n@group(0) @binding(5) var<storage, read> block_indices: array<u32>;"
        } else {
            ""
        };
        (
            format!(
                "@group(0) @binding(4) var<storage, read_write> partials: array<f32>;{bt_binding}"
            ),
            format!(
                r"    let split_slot = ((b * params.n_q + q_head) * params.num_splits) + split_id;
    let p_base = split_slot * (params.d_head + 2u);
    if (tid == 0u) {{
        partials[p_base] = m_i;
        partials[p_base + 1u] = l_i;
    }}
    for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
        let d = tid + j * 32u;
        if (d < params.d_head) {{
            partials[p_base + 2u + d] = o_acc[j];
        }}
    }}"
            ),
        )
    } else {
        let bt_binding = if is_paged {
            "\n@group(0) @binding(5) var<storage, read> block_indices: array<u32>;"
        } else {
            ""
        };
        (
            format!("@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;{bt_binding}"),
            format!(
                r"    let inv_l = select(1.0 / l_i, 0.0, l_i == 0.0);
    for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
        let d = tid + j * 32u;
        if (d < params.d_head) {{
            out[qo_base + d] = {ty}(o_acc[j] * inv_l);
        }}
    }}"
            ),
        )
    };

    let phys_pos_expr = if is_paged {
        r"let block_slot = pos / params.block_size;
        let off_in_block = pos % params.block_size;
        let phys_block = block_indices[bt_base + block_slot];
        let phys_pos = phys_block * params.block_size + off_in_block;"
    } else {
        "let phys_pos = pos;"
    };
    let bt_base_decl = if is_paged {
        "\n    let bt_base = (b * params.n_kv + kv_head) * params.blocks_per_head;"
    } else {
        ""
    };

    let (sg_builtins, reduce_expr) = if use_subgroups {
        (
            "\n    @builtin(subgroup_size) sg_size: u32,",
            r"        let sg_sum = subgroupAdd(partial_qk);
        var full_dot: f32 = sg_sum;
        if (sg_size != 32u) {
            smem[tid] = partial_qk;
            workgroupBarrier();
            if (tid < 16u) { smem[tid] = smem[tid] + smem[tid + 16u]; }
            workgroupBarrier();
            if (tid < 8u) { smem[tid] = smem[tid] + smem[tid + 8u]; }
            workgroupBarrier();
            if (tid < 4u) { smem[tid] = smem[tid] + smem[tid + 4u]; }
            workgroupBarrier();
            if (tid < 2u) { smem[tid] = smem[tid] + smem[tid + 2u]; }
            workgroupBarrier();
            if (tid == 0u) { smem[0] = smem[0] + smem[1]; }
            workgroupBarrier();
            full_dot = smem[0];
            // Wait for every lane to read `smem[0]` before the next token
            // iteration overwrites `smem[tid]` (WAR hazard on <32-wide SIMD).
            workgroupBarrier();
        }",
        )
    } else {
        (
            "",
            r"        smem[tid] = partial_qk;
        workgroupBarrier();
        if (tid < 16u) { smem[tid] = smem[tid] + smem[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u) { smem[tid] = smem[tid] + smem[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u) { smem[tid] = smem[tid] + smem[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u) { smem[tid] = smem[tid] + smem[tid + 2u]; }
        workgroupBarrier();
        if (tid == 0u) { smem[0] = smem[0] + smem[1]; }
        workgroupBarrier();
        let full_dot: f32 = smem[0];
        // Wait for every lane to read `smem[0]` before the next token
        // iteration overwrites `smem[tid]` (WAR hazard on <32-wide SIMD).
        workgroupBarrier();",
        )
    };

    format!(
        r#"{prelude}{WGSL_FLASH_DECODE_META}
@group(0) @binding(0) var<uniform> params: FlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k: array<{ty}>;
@group(0) @binding(3) var<storage, read> v: array<{ty}>;
{out_bindings}

var<workgroup> smem: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let split_id = wid.x;
    let q_head = wid.y;
    let b = wid.z;
    let tid = lid.x;

    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let qo_base = (b * params.n_q + q_head) * params.d_head;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * params.d_head;{bt_base_decl}

    var q_reg: array<f32, {d_cap}>;
    var o_acc: array<f32, {d_cap}>;
    for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
        let d = tid + j * 32u;
        if (d < params.d_head) {{
            q_reg[j] = f32(q[qo_base + d]);
        }} else {{
            q_reg[j] = 0.0;
        }}
        o_acc[j] = 0.0;
    }}

    let split_start = split_id * params.split_len;
    let split_end = min(split_start + params.split_len, params.total_visible);

    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

    for (var vi: u32 = split_start; vi < split_end; vi = vi + 1u) {{
        let pos = select(params.win_start + (vi - params.sink_end), vi, vi < params.sink_end);
        {phys_pos_expr}
        let kv_row = kv_base + phys_pos * params.d_head;

        var partial_qk: f32 = 0.0;
        for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
            let d = tid + j * 32u;
            if (d < params.d_head) {{
                partial_qk = partial_qk + q_reg[j] * f32(k[kv_row + d]);
            }}
        }}
{reduce_expr}
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;

        for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
            let d = tid + j * 32u;
            if (d < params.d_head) {{
                o_acc[j] = o_acc[j] * alpha + beta * f32(v[kv_row + d]);
            }}
        }}
    }}

{write_out}
}}
"#
    )
}

fn flash_decode_merge_shader<T: DialectScalar<Wgsl>>(d_cap: usize) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r#"{prelude}{WGSL_FLASH_DECODE_META}
@group(0) @binding(0) var<uniform> params: FlashDecodeMeta;
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let q_head = wid.x;
    let b = wid.y;
    let tid = lid.x;

    let stride = params.d_head + 2u;
    let head_split_base = (b * params.n_q + q_head) * params.num_splits;
    var m_max: f32 = -3.402823466e38;
    var has_any: bool = false;
    for (var s: u32 = 0u; s < params.num_splits; s = s + 1u) {{
        let p_base = (head_split_base + s) * stride;
        let l_s = partials[p_base + 1u];
        if (l_s > 0.0) {{
            let m_s = partials[p_base];
            if (!has_any || m_s > m_max) {{
                m_max = m_s;
                has_any = true;
            }}
        }}
    }}

    var o_acc: array<f32, {d_cap}>;
    for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
        o_acc[j] = 0.0;
    }}
    var l_total: f32 = 0.0;
    if (has_any) {{
        for (var s: u32 = 0u; s < params.num_splits; s = s + 1u) {{
            let p_base = (head_split_base + s) * stride;
            let l_s = partials[p_base + 1u];
            if (l_s > 0.0) {{
                let w = exp(partials[p_base] - m_max);
                l_total = l_total + w * l_s;
                for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
                    let d = tid + j * 32u;
                    if (d < params.d_head) {{
                        o_acc[j] = o_acc[j] + w * partials[p_base + 2u + d];
                    }}
                }}
            }}
        }}
    }}

    let inv_l = select(1.0 / l_total, 0.0, l_total == 0.0);
    let qo_base = (b * params.n_q + q_head) * params.d_head;
    for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
        let d = tid + j * 32u;
        if (d < params.d_head) {{
            out[qo_base + d] = {ty}(o_acc[j] * inv_l);
        }}
    }}
}}
"#
    )
}

fn stage1_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    d_cap: usize,
    is_paged: bool,
    is_split: bool,
) -> wgpu::ComputePipeline {
    let marker = match (is_paged, is_split) {
        (false, false) => TypeId::of::<FlashDecodeSingleKernel>(),
        (false, true) => TypeId::of::<FlashDecodeSplitKernel>(),
        (true, false) => TypeId::of::<FlashDecodePagedSingleKernel>(),
        (true, true) => TypeId::of::<FlashDecodePagedSplitKernel>(),
    };
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline(
            device,
            (marker, TypeId::of::<T>(), d_cap_u32 * 2 + 1),
            "hephaestus-flash-decode-sg",
            || flash_decode_stage1_shader::<T>(d_cap, is_paged, is_split, true),
        )
    {
        return pipeline;
    }
    cached_pipeline(
        device,
        (marker, TypeId::of::<T>(), d_cap_u32 * 2),
        "hephaestus-flash-decode",
        || flash_decode_stage1_shader::<T>(d_cap, is_paged, is_split, false),
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_flash_decode<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    k: &WgpuBuffer<T>,
    v: &WgpuBuffer<T>,
    block_indices: Option<&WgpuBuffer<u32>>,
    out: &WgpuBuffer<T>,
    cfg: FlashDecodeConfig,
    blocks_per_head: usize,
    block_size: usize,
    effective_len: usize,
) -> Result<()> {
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 {
        return Ok(());
    }
    if out.aliases(q)
        || out.aliases(k)
        || out.aliases(v)
        || block_indices.is_some_and(|bt| out.aliases(bt))
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "flash_decode output buffer must not alias q, k, v, or block_indices"
                .to_string(),
        });
    }
    let (sink_end, win_start, total_visible) =
        visible_window(effective_len, cfg.window_size, cfg.num_sink_tokens);
    if total_visible == 0 {
        return device.clear_buffer_zero(out);
    }

    let is_paged = block_indices.is_some();
    if is_paged && device.limits().max_storage_buffers_per_shader_stage < 5 {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "flash_decode_paged requires max_storage_buffers_per_shader_stage >= 5, device has {}",
                device.limits().max_storage_buffers_per_shader_stage
            ),
        });
    }
    let num_splits = choose_num_splits(total_visible);
    let is_split = num_splits > 1;
    let split_len = total_visible.div_ceil(num_splits);
    let d_cap = d_cap_for_head_dim(cfg.d_head);

    let max_wg = device.limits().max_compute_workgroups_per_dimension as usize;
    if cfg.batch > max_wg || cfg.n_q > max_wg || num_splits > max_wg {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode dispatch grid (splits={num_splits}, n_q={}, batch={}) exceeds max_compute_workgroups_per_dimension={max_wg}",
                cfg.n_q, cfg.batch
            ),
        });
    }
    let _ = to_u32(q.len(), "flash_decode q.len")?;
    let _ = to_u32(k.len(), "flash_decode k.len")?;
    let _ = to_u32(v.len(), "flash_decode v.len")?;
    let _ = to_u32(out.len(), "flash_decode out.len")?;
    let meta = FlashDecodeMeta {
        n_q: to_u32(cfg.n_q, "flash_decode n_q")?,
        n_kv: to_u32(cfg.n_kv, "flash_decode n_kv")?,
        d_head: to_u32(cfg.d_head, "flash_decode d_head")?,
        kv_stride: to_u32(cfg.kv_stride, "flash_decode kv_stride")?,
        sink_end: to_u32(sink_end, "flash_decode sink_end")?,
        win_start: to_u32(win_start, "flash_decode win_start")?,
        total_visible: to_u32(total_visible, "flash_decode total_visible")?,
        num_splits: to_u32(num_splits, "flash_decode num_splits")?,
        split_len: to_u32(split_len, "flash_decode split_len")?,
        blocks_per_head: to_u32(blocks_per_head, "flash_decode blocks_per_head")?,
        block_size: to_u32(block_size, "flash_decode block_size")?,
        scale: cfg.scale,
    };

    let p1 = stage1_pipeline::<T>(device, d_cap, is_paged, is_split);
    let batch_u32 = to_u32(cfg.batch, "flash_decode batch")?;

    if !is_split {
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let mut entries: smallvec::SmallVec<[wgpu::BindGroupEntry<'_>; 6]> =
            smallvec::SmallVec::new();
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: meta_binding.as_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: q.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: k.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: v.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: out.buffer.as_entire_binding(),
        });
        if let Some(bt) = block_indices {
            entries.push(wgpu::BindGroupEntry {
                binding: 5,
                resource: bt.buffer.as_entire_binding(),
            });
        }
        let bg1 = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-flash-decode-single"),
                layout: &p1.get_bind_group_layout(0),
                entries: &entries,
            });
        drop(entries);
        return device.submit_pass_or_batch_retained(
            "hephaestus-flash-decode-single",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&p1);
                pass.set_bind_group(0, &bg1, &[]);
                pass.dispatch_workgroups(1, meta.n_q, batch_u32);
            },
        );
    }

    let partial_ml_len = cfg
        .batch
        .checked_mul(cfg.n_q)
        .and_then(|v| v.checked_mul(num_splits))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode split scratch size overflows usize".to_string(),
        })?;
    let partial_stride =
        cfg.d_head
            .checked_add(2)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "flash_decode partial stride overflows usize".to_string(),
            })?;
    let partial_len = partial_ml_len.checked_mul(partial_stride).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "flash_decode split output scratch overflows usize".to_string(),
        }
    })?;
    let partials = device.alloc_uninitialized::<f32>(partial_len)?;

    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    let p2 = cached_pipeline(
        device,
        (
            TypeId::of::<FlashDecodeMergeKernel>(),
            TypeId::of::<T>(),
            d_cap_u32,
        ),
        "hephaestus-flash-decode-merge",
        || flash_decode_merge_shader::<T>(d_cap),
    );

    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let mut entries: smallvec::SmallVec<[wgpu::BindGroupEntry<'_>; 6]> = smallvec::SmallVec::new();
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: meta_binding.as_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 1,
        resource: q.buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 2,
        resource: k.buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 3,
        resource: v.buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 4,
        resource: partials.buffer.as_entire_binding(),
    });
    if let Some(bt) = block_indices {
        entries.push(wgpu::BindGroupEntry {
            binding: 5,
            resource: bt.buffer.as_entire_binding(),
        });
    }
    let bg1 = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-flash-decode-split"),
            layout: &p1.get_bind_group_layout(0),
            entries: &entries,
        });
    drop(entries);

    let bg2 = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-flash-decode-merge"),
            layout: &p2.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meta_binding.as_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: partials.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.buffer.as_entire_binding(),
                },
            ],
        });

    device.submit_pass_or_batch_retained(
        "hephaestus-flash-decode-splitk",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&p1);
            pass.set_bind_group(0, &bg1, &[]);
            pass.dispatch_workgroups(meta.num_splits, meta.n_q, batch_u32);
            pass.set_pipeline(&p2);
            pass.set_bind_group(0, &bg2, &[]);
            pass.dispatch_workgroups(meta.n_q, batch_u32, 1);
        },
    )
}

macro_rules! impl_wgpu_flash_decode {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl FlashAttentionDecodeOps<WgpuDevice, $ty> for WgpuFlashAttentionDecodeOps {
                fn flash_decode_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k: &WgpuBuffer<$ty>,
                    v: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                ) -> Result<()> {
                    validate_flash_decode_config(q.len(), k.len(), v.len(), out.len(), cfg)?;
                    dispatch_flash_decode(
                        device,
                        q,
                        k,
                        v,
                        None,
                        out,
                        cfg,
                        0,
                        1,
                        cfg.kv_len,
                    )
                }

                fn flash_decode_paged_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k_blocks: &WgpuBuffer<$ty>,
                    v_blocks: &WgpuBuffer<$ty>,
                    block_indices: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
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
                    dispatch_flash_decode(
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
                    )
                }
            }
        )+
    };
}

impl_wgpu_flash_decode!(f32, F16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flash_decode_rejects_output_aliasing_block_indices() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-flash-decode-alias-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let q = device.upload(&[1.0_f32; 2]).expect("q");
        let k = device.upload(&[1.0_f32; 4]).expect("k");
        let v = device.upload(&[1.0_f32; 4]).expect("v");
        let bt = device.upload(&[0_u32, 0]).expect("bt");
        let out_aliasing_bt: WgpuBuffer<f32> = WgpuBuffer {
            buffer: bt.buffer.clone(),
            len: 2,
            tier: bt.tier,
            owner: bt.owner.clone(),
            marker: core::marker::PhantomData,
        };
        let cfg = FlashDecodeConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 2,
            kv_stride: 2,
            kv_len: 2,
            scale: 1.0,
            window_size: None,
            num_sink_tokens: 0,
        };
        let err = WgpuFlashAttentionDecodeOps
            .flash_decode_paged_into(&device, &q, &k, &v, &bt, &out_aliasing_bt, cfg, 2, 1, 2)
            .expect_err("out aliasing block_indices must be rejected");
        assert!(matches!(err, HephaestusError::InvalidConfiguration { .. }));
    }

    #[test]
    fn flash_decode_shaders_emit_prelude_and_no_enable_subgroups() {
        for is_paged in [false, true] {
            for is_split in [false, true] {
                let src = flash_decode_stage1_shader::<F16>(4, is_paged, is_split, true);
                assert!(src.starts_with("enable f16;"), "{src}");
                assert!(!src.contains("enable subgroups;"), "{src}");
                assert!(src.contains("subgroupAdd"), "{src}");
                assert!(
                    src.contains("var<workgroup> smem: array<f32, 32>;"),
                    "{src}"
                );
            }
        }
        let merge = flash_decode_merge_shader::<F16>(4);
        assert!(merge.starts_with("enable f16;"), "{merge}");
        assert!(merge.contains("partials"), "{merge}");
    }
}
