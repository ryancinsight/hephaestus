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
use std::fmt::Write as _;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, FlashAttentionDecodeOps, FlashDecodeConfig,
    HeadMaskedFlashDecodeConfig, HephaestusError, QuestSelectConfig, Result, Wgsl,
    validate_flash_decode_config, validate_flash_decode_multi_query_config,
    validate_flash_decode_paged_config, validate_flash_decode_paged_two_tier_config,
    validate_flash_decode_two_tier_config,
};

use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

const SPLIT_K_SMALL_BATCH_Q_HEADS: usize = 64;
const SPLIT_K_SMALL_THRESHOLD: usize = 128;
const SPLIT_K_SMALL_TARGET_TOKENS: usize = 64;
const SPLIT_K_LARGE_THRESHOLD: usize = 512;
const SPLIT_K_LARGE_TARGET_TOKENS: usize = 128;
const SPLIT_K_MAX_SPLITS: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct FlashDecodeMeta {
    pub(crate) n_q: u32,
    pub(crate) n_kv: u32,
    pub(crate) d_head: u32,
    pub(crate) kv_stride: u32,
    pub(crate) sink_end: u32,
    pub(crate) win_start: u32,
    pub(crate) total_visible: u32,
    pub(crate) num_splits: u32,
    pub(crate) split_len: u32,
    pub(crate) blocks_per_head: u32,
    pub(crate) block_size: u32,
    pub(crate) scale: f32,
    pub(crate) kv1_len: u32,
    pub(crate) kv2_stride: u32,
    pub(crate) split_offset: u32,
    pub(crate) _pad: u32,
}

const _: () = assert!(core::mem::size_of::<FlashDecodeMeta>() == 64);

pub(crate) const WGSL_FLASH_DECODE_META: &str = r"struct FlashDecodeMeta {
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
    kv1_len: u32,
    kv2_stride: u32,
    split_offset: u32,
    _pad: u32,
}
";

struct FlashDecodeSingleKernel;
struct FlashDecodeSplitKernel;
struct FlashDecodePagedSingleKernel;
struct FlashDecodePagedSplitKernel;
struct FlashDecodeVec4SingleKernel;
struct FlashDecodeVec4SplitKernel;
struct FlashDecodeVec4PagedSingleKernel;
struct FlashDecodeVec4PagedSplitKernel;
struct FlashDecodeMultiQueryVec4Kernel;
struct FlashDecodeMultiQueryScalarKernel;
struct FlashDecodeTwoTierSingleKernel;
struct FlashDecodeTwoTierSplitKernel;
struct FlashDecodePagedTwoTierSingleKernel;
struct FlashDecodePagedTwoTierSplitKernel;
pub(crate) struct FlashDecodeMergeKernel;

/// WGPU device marker implementing [`FlashAttentionDecodeOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuFlashAttentionDecodeOps;

pub(crate) fn d_cap_for_head_dim(d_head: usize) -> usize {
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

pub(crate) fn visible_window(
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

pub(crate) fn choose_num_splits(total_visible: usize, batch_q_heads: usize) -> usize {
    let (threshold, target_tokens) = if batch_q_heads < SPLIT_K_SMALL_BATCH_Q_HEADS {
        (SPLIT_K_SMALL_THRESHOLD, SPLIT_K_SMALL_TARGET_TOKENS)
    } else {
        (SPLIT_K_LARGE_THRESHOLD, SPLIT_K_LARGE_TARGET_TOKENS)
    };
    if total_visible <= threshold {
        1
    } else {
        total_visible
            .div_ceil(target_tokens)
            .clamp(2, SPLIT_K_MAX_SPLITS)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TwoTierWindowPlan {
    sink_end: usize,
    win_start: usize,
    total_visible: usize,
    t1_sink_end: usize,
    t1_win_start: usize,
    t1_visible: usize,
    t1_splits: usize,
    t2_sink_end: usize,
    t2_win_start: usize,
    t2_visible: usize,
    t2_splits: usize,
}

fn partition_two_tier_visible(
    kv1_len: usize,
    kv2_len: usize,
    window_size: Option<usize>,
    num_sink_tokens: usize,
    batch_q_heads: usize,
) -> TwoTierWindowPlan {
    let total_len = kv1_len.saturating_add(kv2_len);
    let (sink_end, win_start, total_visible) =
        visible_window(total_len, window_size, num_sink_tokens);

    let t1_sink_end = sink_end.min(kv1_len);
    let t1_win_start = win_start.min(kv1_len);
    let t1_visible = t1_sink_end + kv1_len.saturating_sub(t1_win_start);

    let t2_sink_end = sink_end.saturating_sub(kv1_len);
    let t2_win_start = win_start.saturating_sub(kv1_len).max(t2_sink_end);
    let t2_visible = t2_sink_end + kv2_len.saturating_sub(t2_win_start);

    debug_assert_eq!(t1_visible + t2_visible, total_visible);

    let half_max = SPLIT_K_MAX_SPLITS / 2;
    let tier_splits = |vis: usize| -> usize {
        if vis == 0 {
            0
        } else {
            choose_num_splits(vis, batch_q_heads).min(half_max)
        }
    };

    TwoTierWindowPlan {
        sink_end,
        win_start,
        total_visible,
        t1_sink_end,
        t1_win_start,
        t1_visible,
        t1_splits: tier_splits(t1_visible),
        t2_sink_end,
        t2_win_start,
        t2_visible,
        t2_splits: tier_splits(t2_visible),
    }
}

fn unrolled_q_o_decls(d_cap: usize) -> String {
    let mut s = String::new();
    for j in 0..d_cap {
        let off = j * 32;
        let _ = write!(
            s,
            "    var q{j}: f32 = select(0.0, f32(q[qo_base + tid + {off}u]), tid + {off}u < params.d_head);\n\
             \x20   var o{j}: f32 = 0.0;\n"
        );
    }
    s
}

fn unrolled_qk_dot(d_cap: usize, k_name: &str, indent: &str) -> String {
    let mut s = String::new();
    for j in 0..d_cap {
        let off = j * 32;
        let _ = writeln!(
            s,
            "{indent}if (tid + {off}u < params.d_head) {{ partial_qk = fma(q{j}, f32({k_name}[kv_row + tid + {off}u]), partial_qk); }}"
        );
    }
    s
}

fn unrolled_v_acc(d_cap: usize, v_name: &str, indent: &str) -> String {
    let mut s = String::new();
    for j in 0..d_cap {
        let off = j * 32;
        let _ = writeln!(
            s,
            "{indent}if (tid + {off}u < params.d_head) {{ o{j} = fma(beta, f32({v_name}[kv_row + tid + {off}u]), o{j} * alpha); }}"
        );
    }
    s
}

fn unrolled_write_partials(d_cap: usize) -> String {
    let mut s = String::from(
        "    let split_slot = ((b * params.n_q + q_head) * params.num_splits) + (params.split_offset + split_id);\n\
         \x20   let p_base = split_slot * (params.d_head + 2u);\n\
         \x20   if (tid == 0u) {\n\
         \x20       partials[p_base] = m_i;\n\
         \x20       partials[p_base + 1u] = l_i;\n\
         \x20   }\n",
    );
    for j in 0..d_cap {
        let off = j * 32;
        let _ = writeln!(
            s,
            "    if (tid + {off}u < params.d_head) {{ partials[p_base + 2u + tid + {off}u] = o{j}; }}"
        );
    }
    s
}

fn unrolled_write_out(d_cap: usize, ty: &str) -> String {
    let mut s = String::from("    let inv_l = select(1.0 / l_i, 0.0, l_i == 0.0);\n");
    for j in 0..d_cap {
        let off = j * 32;
        let _ = writeln!(
            s,
            "    if (tid + {off}u < params.d_head) {{ out[qo_base + tid + {off}u] = {ty}(o{j} * inv_l); }}"
        );
    }
    s
}

pub(crate) const FLASH_DECODE_SMEM_REDUCE: &str = r"        smem[tid] = partial_qk;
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
        workgroupBarrier();";

fn flash_decode_two_tier_stage1_shader<T: DialectScalar<Wgsl>>(
    d_cap: usize,
    is_paged: bool,
    is_split: bool,
    use_subgroups: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let bt_binding = if is_paged {
        "\n@group(0) @binding(7) var<storage, read> block_indices: array<u32>;"
    } else {
        ""
    };
    let (out_bindings, write_out) = if is_split {
        (
            format!(
                "@group(0) @binding(6) var<storage, read_write> partials: array<f32>;{bt_binding}"
            ),
            unrolled_write_partials(d_cap),
        )
    } else {
        (
            format!("@group(0) @binding(6) var<storage, read_write> out: array<{ty}>;{bt_binding}"),
            unrolled_write_out(d_cap, ty),
        )
    };
    let bt_base_decl = if is_paged {
        "\n    let bt_base = (b * params.n_kv + kv_head) * params.blocks_per_head;"
    } else {
        ""
    };
    let tier1_row_expr = if is_paged {
        r"let block_slot = pos / params.block_size;
            let off_in_block = pos % params.block_size;
            let phys_block = block_indices[bt_base + block_slot];
            let phys_pos = phys_block * params.block_size + off_in_block;
            kv_row = kv1_base + phys_pos * params.d_head;"
    } else {
        "kv_row = kv1_base + pos * params.d_head;"
    };
    let q_o_decls = unrolled_q_o_decls(d_cap);
    let qk1_body = unrolled_qk_dot(d_cap, "k1", "            ");
    let qk2_body = unrolled_qk_dot(d_cap, "k2", "            ");
    let v1_acc = unrolled_v_acc(d_cap, "v1", "            ");
    let v2_acc = unrolled_v_acc(d_cap, "v2", "            ");

    let make_loop = |reduce: &str| {
        format!(
            r"    for (var vi: u32 = split_start; vi < split_end; vi = vi + 1u) {{
        let pos = select(params.win_start + (vi - params.sink_end), vi, vi < params.sink_end);
        let in_tier1 = pos < params.kv1_len;
        var kv_row: u32 = 0u;
        var partial_qk: f32 = 0.0;
        if (in_tier1) {{
            {tier1_row_expr}
{qk1_body}        }} else {{
            kv_row = kv2_base + (pos - params.kv1_len) * params.d_head;
{qk2_body}        }}
{reduce}
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
        if (in_tier1) {{
{v1_acc}        }} else {{
{v2_acc}        }}
    }}"
        )
    };
    let (sg_builtins, main_loop) = if use_subgroups {
        let sg_loop = make_loop("        let full_dot: f32 = subgroupAdd(partial_qk);");
        let fb_loop = make_loop(FLASH_DECODE_SMEM_REDUCE);
        (
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!("    if (sg_size == 32u) {{\n{sg_loop}\n    }} else {{\n{fb_loop}\n    }}"),
        )
    } else {
        ("", make_loop(FLASH_DECODE_SMEM_REDUCE))
    };

    format!(
        r#"{prelude}{WGSL_FLASH_DECODE_META}
@group(0) @binding(0) var<uniform> params: FlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k1: array<{ty}>;
@group(0) @binding(3) var<storage, read> v1: array<{ty}>;
@group(0) @binding(4) var<storage, read> k2: array<{ty}>;
@group(0) @binding(5) var<storage, read> v2: array<{ty}>;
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
    let kv1_base = (b * params.n_kv + kv_head) * params.kv_stride * params.d_head;
    let kv2_base = (b * params.n_kv + kv_head) * params.kv2_stride * params.d_head;{bt_base_decl}

{q_o_decls}
    let split_start = split_id * params.split_len;
    let split_end = min(split_start + params.split_len, params.total_visible);

    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

{main_loop}

{write_out}
}}
"#
    )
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
            unrolled_write_partials(d_cap),
        )
    } else {
        let bt_binding = if is_paged {
            "\n@group(0) @binding(5) var<storage, read> block_indices: array<u32>;"
        } else {
            ""
        };
        (
            format!("@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;{bt_binding}"),
            unrolled_write_out(d_cap, ty),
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
    let q_o_decls = unrolled_q_o_decls(d_cap);
    let qk_dot = unrolled_qk_dot(d_cap, "k", "        ");
    let v_acc = unrolled_v_acc(d_cap, "v", "        ");
    let make_loop = |reduce: &str| {
        format!(
            r"    for (var vi: u32 = split_start; vi < split_end; vi = vi + 1u) {{
        let pos = select(params.win_start + (vi - params.sink_end), vi, vi < params.sink_end);
        {phys_pos_expr}
        let kv_row = kv_base + phys_pos * params.d_head;
        var partial_qk: f32 = 0.0;
{qk_dot}{reduce}
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
{v_acc}    }}"
        )
    };
    let (sg_builtins, main_loop) = if use_subgroups {
        let sg_loop = make_loop("        let full_dot: f32 = subgroupAdd(partial_qk);");
        let fb_loop = make_loop(FLASH_DECODE_SMEM_REDUCE);
        (
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!("    if (sg_size == 32u) {{\n{sg_loop}\n    }} else {{\n{fb_loop}\n    }}"),
        )
    } else {
        ("", make_loop(FLASH_DECODE_SMEM_REDUCE))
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

{q_o_decls}
    let split_start = split_id * params.split_len;
    let split_end = min(split_start + params.split_len, params.total_visible);

    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

{main_loop}

{write_out}
}}
"#
    )
}

pub(crate) fn flash_decode_merge_shader<T: DialectScalar<Wgsl>>(d_cap: usize) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let mut o_decls = String::new();
    let mut o_accum = String::new();
    let mut o_store = String::new();
    for j in 0..d_cap {
        let off = j * 32;
        let _ = writeln!(o_decls, "    var o{j}: f32 = 0.0;");
        let _ = writeln!(
            o_accum,
            "                if (tid + {off}u < params.d_head) {{ o{j} = fma(w, partials[p_base + 2u + tid + {off}u], o{j}); }}"
        );
        let _ = writeln!(
            o_store,
            "    if (tid + {off}u < params.d_head) {{ out[qo_base + tid + {off}u] = {ty}(o{j} * inv_l); }}"
        );
    }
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

{o_decls}    var l_total: f32 = 0.0;
    if (has_any) {{
        for (var s: u32 = 0u; s < params.num_splits; s = s + 1u) {{
            let p_base = (head_split_base + s) * stride;
            let l_s = partials[p_base + 1u];
            if (l_s > 0.0) {{
                let m_s = partials[p_base];
                let w = select(exp(m_s - m_max), 1.0, m_s == m_max);
                l_total = l_total + w * l_s;
{o_accum}            }}
        }}
    }}

    let inv_l = select(1.0 / l_total, 0.0, l_total == 0.0);
    let qo_base = (b * params.n_q + q_head) * params.d_head;
{o_store}}}
"#
    )
}

/// High-throughput 4-simdgroup (`@workgroup_size(32, 4)`) `vec4<T>` Flash-Decode
/// stage-1 kernel for `d_head % 4 == 0 && d_head <= 128` on fixed-32-lane subgroup
/// hardware (e.g. Apple Silicon Metal / NVIDIA).
///
/// Each of the 4 simdgroups strides through `[split_start, split_end)` by 4 with
/// zero workgroup barriers inside the token loop and coalesced 8B/16B `vec4<T>`
/// loads; the 4 partial online-softmax states are merged once after the loop.
fn flash_decode_stage1_vec4_4sg_shader<T: DialectScalar<Wgsl>>(
    is_paged: bool,
    is_split: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let bt_binding = if is_paged {
        "\n@group(0) @binding(5) var<storage, read> block_indices: array<u32>;"
    } else {
        ""
    };
    let (out_bindings, write_out) = if is_split {
        (
            format!(
                "@group(0) @binding(4) var<storage, read_write> partials: array<f32>;{bt_binding}"
            ),
            r"        let split_slot = ((b * params.n_q + q_head) * params.num_splits) + (params.split_offset + split_id);
        let p_base = split_slot * (params.d_head + 2u);
        if (tid == 0u) {
            partials[p_base] = m_max;
            partials[p_base + 1u] = l_total;
        }
        if (lane_ok) {
            let o_dst = p_base + 2u + tid * 4u;
            partials[o_dst] = o_total.x;
            partials[o_dst + 1u] = o_total.y;
            partials[o_dst + 2u] = o_total.z;
            partials[o_dst + 3u] = o_total.w;
        }"
            .to_string(),
        )
    } else {
        (
            format!(
                "@group(0) @binding(4) var<storage, read_write> out: array<vec4<{ty}>>;{bt_binding}"
            ),
            format!(
                r"        let inv_l = select(1.0 / l_total, 0.0, l_total == 0.0);
        if (lane_ok) {{
            out[qo_base + tid] = vec4<{ty}>(o_total * inv_l);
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

    format!(
        r#"{prelude}{WGSL_FLASH_DECODE_META}
@group(0) @binding(0) var<uniform> params: FlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<vec4<{ty}>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<{ty}>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<{ty}>>;
{out_bindings}

var<workgroup> smem_m: array<f32, 8>;
var<workgroup> smem_l: array<f32, 8>;
var<workgroup> smem_o: array<array<vec4<f32>, 32>, 8>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let split_id = wid.x;
    let q_head = wid.y;
    let b = wid.z;
    let tid = lid.x;
    let sg = lid.y;

    let d4 = params.d_head >> 2u;
    let lane_ok = tid < d4;
    let safe_tid = min(tid, d4 - 1u);

    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let qo_base = (b * params.n_q + q_head) * d4;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * d4;{bt_base_decl}

    let qv = select(vec4<f32>(0.0), vec4<f32>(q[qo_base + safe_tid]), lane_ok);
    var ov = vec4<f32>(0.0);

    let split_start = split_id * params.split_len;
    let split_end = min(split_start + params.split_len, params.total_visible);

    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

    for (var vi: u32 = split_start + sg; vi < split_end; vi = vi + 8u) {{
        let pos = select(params.win_start + (vi - params.sink_end), vi, vi < params.sink_end);
        {phys_pos_expr}
        let kv_row = kv_base + phys_pos * d4;
        let kv = select(vec4<f32>(0.0), vec4<f32>(k[kv_row + safe_tid]), lane_ok);
        let full_dot = subgroupAdd(dot(qv, kv));
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
        let vv = select(vec4<f32>(0.0), vec4<f32>(v[kv_row + safe_tid]), lane_ok);
        ov = ov * alpha + vv * beta;
    }}

    if (tid == 0u) {{
        smem_m[sg] = m_i;
        smem_l[sg] = l_i;
    }}
    smem_o[sg][tid] = ov;
    workgroupBarrier();

    if (sg == 0u) {{
        var m_max: f32 = -3.402823466e38;
        var has_any: bool = false;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
            if (smem_l[s] > 0.0) {{
                let ms = smem_m[s];
                if (!has_any || ms > m_max) {{
                    m_max = ms;
                    has_any = true;
                }}
            }}
        }}
        var l_total: f32 = 0.0;
        var o_total = vec4<f32>(0.0);
        if (has_any) {{
            for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
                let ls = smem_l[s];
                if (ls > 0.0) {{
                    let ms = smem_m[s];
                    let w = select(exp(ms - m_max), 1.0, ms == m_max);
                    l_total = l_total + w * ls;
                    o_total = o_total + smem_o[s][tid] * w;
                }}
            }}
        }}
{write_out}
    }}
}}
"#
    )
}

pub(crate) fn supports_fixed_32_subgroups(device: &WgpuDevice) -> bool {
    device.has_fixed_32_subgroups()
}

fn stage1_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    d_head: usize,
    d_cap: usize,
    is_paged: bool,
    is_split: bool,
    vec4_aligned: bool,
) -> wgpu::ComputePipeline {
    let layout_kind = if is_paged {
        DynamicLayoutKind::FlashDecodePaged
    } else {
        DynamicLayoutKind::FlashDecodeSingle
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    if vec4_aligned
        && d_head > 0
        && d_head <= 128
        && d_head.is_multiple_of(4)
        && supports_fixed_32_subgroups(device)
    {
        let vec4_marker = match (is_paged, is_split) {
            (false, false) => TypeId::of::<FlashDecodeVec4SingleKernel>(),
            (false, true) => TypeId::of::<FlashDecodeVec4SplitKernel>(),
            (true, false) => TypeId::of::<FlashDecodeVec4PagedSingleKernel>(),
            (true, true) => TypeId::of::<FlashDecodeVec4PagedSplitKernel>(),
        };
        if let Ok(pipeline) = try_cached_pipeline_with_layout(
            device,
            (vec4_marker, TypeId::of::<T>(), 1),
            "hephaestus-flash-decode-vec4-4sg",
            bgl,
            || flash_decode_stage1_vec4_4sg_shader::<T>(is_paged, is_split),
        ) {
            return pipeline;
        }
    }
    let marker = match (is_paged, is_split) {
        (false, false) => TypeId::of::<FlashDecodeSingleKernel>(),
        (false, true) => TypeId::of::<FlashDecodeSplitKernel>(),
        (true, false) => TypeId::of::<FlashDecodePagedSingleKernel>(),
        (true, true) => TypeId::of::<FlashDecodePagedSplitKernel>(),
    };
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), d_cap_u32 * 2 + 1),
            "hephaestus-flash-decode-sg",
            bgl,
            || flash_decode_stage1_shader::<T>(d_cap, is_paged, is_split, true),
        )
    {
        return pipeline;
    }
    cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), d_cap_u32 * 2),
        "hephaestus-flash-decode",
        bgl,
        || flash_decode_stage1_shader::<T>(d_cap, is_paged, is_split, false),
    )
}

fn two_tier_stage1_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    d_cap: usize,
    is_paged: bool,
    is_split: bool,
) -> wgpu::ComputePipeline {
    let marker = match (is_paged, is_split) {
        (false, false) => TypeId::of::<FlashDecodeTwoTierSingleKernel>(),
        (false, true) => TypeId::of::<FlashDecodeTwoTierSplitKernel>(),
        (true, false) => TypeId::of::<FlashDecodePagedTwoTierSingleKernel>(),
        (true, true) => TypeId::of::<FlashDecodePagedTwoTierSplitKernel>(),
    };
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    let layout_kind = if is_paged {
        DynamicLayoutKind::FlashDecodePagedTwoTier
    } else {
        DynamicLayoutKind::FlashDecodeTwoTier
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), d_cap_u32 * 2 + 1),
            "hephaestus-flash-decode-two-tier-sg",
            bgl,
            || flash_decode_two_tier_stage1_shader::<T>(d_cap, is_paged, is_split, true),
        )
    {
        return pipeline;
    }
    cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), d_cap_u32 * 2),
        "hephaestus-flash-decode-two-tier",
        bgl,
        || flash_decode_two_tier_stage1_shader::<T>(d_cap, is_paged, is_split, false),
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
    if is_paged && device.cached_limits().max_storage_buffers_per_shader_stage < 5 {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "flash_decode_paged requires max_storage_buffers_per_shader_stage >= 5, device has {}",
                device.cached_limits().max_storage_buffers_per_shader_stage
            ),
        });
    }
    let batch_q_heads = cfg.batch.saturating_mul(cfg.n_q);
    let num_splits = choose_num_splits(total_visible, batch_q_heads);
    let is_split = num_splits > 1;
    let split_len = total_visible.div_ceil(num_splits);
    let d_cap = d_cap_for_head_dim(cfg.d_head);

    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension as usize;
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
    if let Some(bt) = block_indices {
        let _ = to_u32(bt.len(), "flash_decode block_indices.len")?;
    }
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
        kv1_len: 0,
        kv2_stride: 0,
        split_offset: 0,
        _pad: 0,
    };

    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let vec4_aligned = q.raw().size().is_multiple_of(vec4_bytes)
        && k.raw().size().is_multiple_of(vec4_bytes)
        && v.raw().size().is_multiple_of(vec4_bytes)
        && (is_split || out.raw().size().is_multiple_of(vec4_bytes));
    let p1 = stage1_pipeline::<T>(device, cfg.d_head, d_cap, is_paged, is_split, vec4_aligned);
    let batch_u32 = to_u32(cfg.batch, "flash_decode batch")?;

    if !is_split {
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
        let bg1 = if let Some(bt) = block_indices {
            device.cached_dynamic_bind_group(
                DynamicLayoutKind::FlashDecodePaged,
                "hephaestus-flash-decode-single",
                &[
                    (u_buf, u_size),
                    (&q.buffer, None),
                    (&k.buffer, None),
                    (&v.buffer, None),
                    (&out.buffer, None),
                    (&bt.buffer, None),
                ],
                cacheable,
            )
        } else {
            device.cached_dynamic_bind_group(
                DynamicLayoutKind::FlashDecodeSingle,
                "hephaestus-flash-decode-single",
                &[
                    (u_buf, u_size),
                    (&q.buffer, None),
                    (&k.buffer, None),
                    (&v.buffer, None),
                    (&out.buffer, None),
                ],
                cacheable,
            )
        };
        return device.submit_pass_or_batch_retained(
            "hephaestus-flash-decode-single",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&p1);
                pass.set_bind_group(0, &bg1, &[u_off]);
                pass.dispatch_workgroups(1, meta.n_q, batch_u32);
            },
        );
    }

    let partial_bytes_u64 =
        splitk_partials_bytes(device, cfg.batch, cfg.n_q, num_splits, cfg.d_head)?;

    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    let merge_bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeMerge);
    let p2 = cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<FlashDecodeMergeKernel>(),
            TypeId::of::<T>(),
            d_cap_u32,
        ),
        "hephaestus-flash-decode-merge",
        merge_bgl,
        || flash_decode_merge_shader::<T>(d_cap),
    );

    // Stage uniform BEFORE acquiring batch scratch so any arena-overflow
    // auto-flush completes before attaching the scratch buffer to this batch.
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (partials_buf, scratch_cacheable) = device.acquire_batch_scratch(partial_bytes_u64)?;
    let (u_buf, u_size, u_off, u_cacheable) = meta_binding.dynamic_binding();
    let cacheable = u_cacheable && scratch_cacheable;
    let bg1 = if let Some(bt) = block_indices {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::FlashDecodePaged,
            "hephaestus-flash-decode-split",
            &[
                (u_buf, u_size),
                (&q.buffer, None),
                (&k.buffer, None),
                (&v.buffer, None),
                (&partials_buf, None),
                (&bt.buffer, None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::FlashDecodeSingle,
            "hephaestus-flash-decode-split",
            &[
                (u_buf, u_size),
                (&q.buffer, None),
                (&k.buffer, None),
                (&v.buffer, None),
                (&partials_buf, None),
            ],
            cacheable,
        )
    };

    let bg2 = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodeMerge,
        "hephaestus-flash-decode-merge",
        &[(u_buf, u_size), (&partials_buf, None), (&out.buffer, None)],
        cacheable,
    );

    device.submit_pass_or_batch_retained(
        "hephaestus-flash-decode-splitk",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&p1);
            pass.set_bind_group(0, &bg1, &[u_off]);
            pass.dispatch_workgroups(meta.num_splits, meta.n_q, batch_u32);
            pass.set_pipeline(&p2);
            pass.set_bind_group(0, &bg2, &[u_off]);
            pass.dispatch_workgroups(meta.n_q, batch_u32, 1);
        },
    )
}

fn splitk_partials_bytes(
    device: &WgpuDevice,
    batch: usize,
    n_q: usize,
    num_splits: usize,
    d_head: usize,
) -> Result<u64> {
    let partial_ml_len = batch
        .checked_mul(n_q)
        .and_then(|v| v.checked_mul(num_splits))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode split scratch size overflows usize".to_string(),
        })?;
    let partial_stride =
        d_head
            .checked_add(2)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "flash_decode partial stride overflows usize".to_string(),
            })?;
    let partial_len = partial_ml_len.checked_mul(partial_stride).ok_or_else(|| {
        HephaestusError::InvalidConfiguration {
            message: "flash_decode split output scratch overflows usize".to_string(),
        }
    })?;
    let _ = to_u32(partial_len, "flash_decode partial_len")?;
    let partial_bytes = partial_len
        .checked_mul(core::mem::size_of::<f32>())
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode split scratch byte size overflows usize".to_string(),
        })?;
    let partial_bytes_u64 =
        u64::try_from(partial_bytes).map_err(|_| HephaestusError::InvalidConfiguration {
            message: "flash_decode split scratch byte size overflows u64".to_string(),
        })?;
    let limits = device.cached_limits();
    let max_scratch = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if partial_bytes_u64 > max_scratch {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "batch scratch request ({partial_bytes_u64} bytes) exceeds device storage limit ({max_scratch} bytes)"
            ),
        });
    }
    Ok(partial_bytes_u64)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_flash_decode_two_tier<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    k1: &WgpuBuffer<T>,
    v1: &WgpuBuffer<T>,
    block_indices: Option<&WgpuBuffer<u32>>,
    k2: &WgpuBuffer<T>,
    v2: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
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
    if out.aliases(q)
        || out.aliases(k1)
        || out.aliases(v1)
        || out.aliases(k2)
        || out.aliases(v2)
        || block_indices.is_some_and(|bt| out.aliases(bt))
    {
        return Err(HephaestusError::InvalidConfiguration {
            message:
                "flash_decode_two_tier output buffer must not alias q, k1, v1, k2, v2, or block_indices"
                    .to_string(),
        });
    }
    if kv2_len == 0 {
        return dispatch_flash_decode(
            device,
            q,
            k1,
            v1,
            block_indices,
            out,
            cfg,
            blocks_per_head,
            block_size,
            tier1_len,
        );
    }
    if tier1_len == 0 {
        let tail_cfg = FlashDecodeConfig {
            kv_stride: kv2_stride,
            kv_len: kv2_len,
            ..cfg
        };
        return dispatch_flash_decode(device, q, k2, v2, None, out, tail_cfg, 0, 1, kv2_len);
    }

    let batch_q_heads = cfg.batch.saturating_mul(cfg.n_q);
    let plan = partition_two_tier_visible(
        tier1_len,
        kv2_len,
        cfg.window_size,
        cfg.num_sink_tokens,
        batch_q_heads,
    );
    if plan.total_visible == 0 {
        return device.clear_buffer_zero(out);
    }

    let is_paged = block_indices.is_some();
    let max_storage = device.cached_limits().max_storage_buffers_per_shader_stage;
    let fused_min_storage = if is_paged { 7 } else { 6 };

    let _ = to_u32(q.len(), "flash_decode_two_tier q.len")?;
    let _ = to_u32(k1.len(), "flash_decode_two_tier k1.len")?;
    let _ = to_u32(v1.len(), "flash_decode_two_tier v1.len")?;
    if let Some(bt) = block_indices {
        let _ = to_u32(bt.len(), "flash_decode_two_tier block_indices.len")?;
    }
    let _ = to_u32(k2.len(), "flash_decode_two_tier k2.len")?;
    let _ = to_u32(v2.len(), "flash_decode_two_tier v2.len")?;
    let _ = to_u32(out.len(), "flash_decode_two_tier out.len")?;

    let d_cap = d_cap_for_head_dim(cfg.d_head);
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension as usize;
    let batch_u32 = to_u32(cfg.batch, "flash_decode_two_tier batch")?;

    if max_storage >= fused_min_storage {
        let num_splits = choose_num_splits(plan.total_visible, batch_q_heads);
        let is_split = num_splits > 1;
        let split_len = plan.total_visible.div_ceil(num_splits);
        if cfg.batch > max_wg || cfg.n_q > max_wg || num_splits > max_wg {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "flash_decode_two_tier dispatch grid (splits={num_splits}, n_q={}, batch={}) exceeds max_compute_workgroups_per_dimension={max_wg}",
                    cfg.n_q, cfg.batch
                ),
            });
        }
        let meta = FlashDecodeMeta {
            n_q: to_u32(cfg.n_q, "flash_decode_two_tier n_q")?,
            n_kv: to_u32(cfg.n_kv, "flash_decode_two_tier n_kv")?,
            d_head: to_u32(cfg.d_head, "flash_decode_two_tier d_head")?,
            kv_stride: to_u32(cfg.kv_stride, "flash_decode_two_tier kv1_stride")?,
            sink_end: to_u32(plan.sink_end, "flash_decode_two_tier sink_end")?,
            win_start: to_u32(plan.win_start, "flash_decode_two_tier win_start")?,
            total_visible: to_u32(plan.total_visible, "flash_decode_two_tier total_visible")?,
            num_splits: to_u32(num_splits, "flash_decode_two_tier num_splits")?,
            split_len: to_u32(split_len, "flash_decode_two_tier split_len")?,
            blocks_per_head: to_u32(blocks_per_head, "flash_decode_two_tier blocks_per_head")?,
            block_size: to_u32(block_size, "flash_decode_two_tier block_size")?,
            scale: cfg.scale,
            kv1_len: to_u32(tier1_len, "flash_decode_two_tier kv1_len")?,
            kv2_stride: to_u32(kv2_stride, "flash_decode_two_tier kv2_stride")?,
            split_offset: 0,
            _pad: 0,
        };
        let p1 = two_tier_stage1_pipeline::<T>(device, d_cap, is_paged, is_split);
        let layout_kind = if is_paged {
            DynamicLayoutKind::FlashDecodePagedTwoTier
        } else {
            DynamicLayoutKind::FlashDecodeTwoTier
        };

        if !is_split {
            let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
            let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
            let bg1 = if let Some(bt) = block_indices {
                device.cached_dynamic_bind_group(
                    layout_kind,
                    "hephaestus-flash-decode-paged-two-tier-single",
                    &[
                        (u_buf, u_size),
                        (&q.buffer, None),
                        (&k1.buffer, None),
                        (&v1.buffer, None),
                        (&k2.buffer, None),
                        (&v2.buffer, None),
                        (&out.buffer, None),
                        (&bt.buffer, None),
                    ],
                    cacheable,
                )
            } else {
                device.cached_dynamic_bind_group(
                    layout_kind,
                    "hephaestus-flash-decode-two-tier-single",
                    &[
                        (u_buf, u_size),
                        (&q.buffer, None),
                        (&k1.buffer, None),
                        (&v1.buffer, None),
                        (&k2.buffer, None),
                        (&v2.buffer, None),
                        (&out.buffer, None),
                    ],
                    cacheable,
                )
            };
            return device.submit_pass_or_batch_retained(
                "hephaestus-flash-decode-two-tier-single",
                meta_binding.into_retained(),
                |pass| {
                    pass.set_pipeline(&p1);
                    pass.set_bind_group(0, &bg1, &[u_off]);
                    pass.dispatch_workgroups(1, meta.n_q, batch_u32);
                },
            );
        }

        let partial_bytes_u64 =
            splitk_partials_bytes(device, cfg.batch, cfg.n_q, num_splits, cfg.d_head)?;
        let merge_bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeMerge);
        let p2 = cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<FlashDecodeMergeKernel>(),
                TypeId::of::<T>(),
                d_cap_u32,
            ),
            "hephaestus-flash-decode-merge",
            merge_bgl,
            || flash_decode_merge_shader::<T>(d_cap),
        );
        // Stage uniform BEFORE acquiring batch scratch so any arena-overflow
        // auto-flush completes before attaching the scratch buffer to this batch.
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (partials_buf, scratch_cacheable) = device.acquire_batch_scratch(partial_bytes_u64)?;
        let (u_buf, u_size, u_off, u_cacheable) = meta_binding.dynamic_binding();
        let cacheable = u_cacheable && scratch_cacheable;
        let bg1 = if let Some(bt) = block_indices {
            device.cached_dynamic_bind_group(
                layout_kind,
                "hephaestus-flash-decode-paged-two-tier-split",
                &[
                    (u_buf, u_size),
                    (&q.buffer, None),
                    (&k1.buffer, None),
                    (&v1.buffer, None),
                    (&k2.buffer, None),
                    (&v2.buffer, None),
                    (&partials_buf, None),
                    (&bt.buffer, None),
                ],
                cacheable,
            )
        } else {
            device.cached_dynamic_bind_group(
                layout_kind,
                "hephaestus-flash-decode-two-tier-split",
                &[
                    (u_buf, u_size),
                    (&q.buffer, None),
                    (&k1.buffer, None),
                    (&v1.buffer, None),
                    (&k2.buffer, None),
                    (&v2.buffer, None),
                    (&partials_buf, None),
                ],
                cacheable,
            )
        };
        let bg2 = device.cached_dynamic_bind_group(
            DynamicLayoutKind::FlashDecodeMerge,
            "hephaestus-flash-decode-merge",
            &[(u_buf, u_size), (&partials_buf, None), (&out.buffer, None)],
            cacheable,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-flash-decode-two-tier-splitk",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&p1);
                pass.set_bind_group(0, &bg1, &[u_off]);
                pass.dispatch_workgroups(meta.num_splits, meta.n_q, batch_u32);
                pass.set_pipeline(&p2);
                pass.set_bind_group(0, &bg2, &[u_off]);
                pass.dispatch_workgroups(meta.n_q, batch_u32, 1);
            },
        );
    }

    // Downlevel 2-pass Stage 1 + Merge fallback when storage buffer limit is below fused requirement.
    if plan.t1_visible == 0 {
        let tail_cfg = FlashDecodeConfig {
            kv_stride: kv2_stride,
            kv_len: kv2_len,
            window_size: Some(kv2_len.saturating_sub(plan.t2_win_start)),
            num_sink_tokens: plan.t2_sink_end,
            ..cfg
        };
        return dispatch_flash_decode(device, q, k2, v2, None, out, tail_cfg, 0, 1, kv2_len);
    }
    if plan.t2_visible == 0 {
        let tier1_cfg = FlashDecodeConfig {
            window_size: Some(tier1_len.saturating_sub(plan.t1_win_start)),
            num_sink_tokens: plan.t1_sink_end,
            ..cfg
        };
        return dispatch_flash_decode(
            device,
            q,
            k1,
            v1,
            block_indices,
            out,
            tier1_cfg,
            blocks_per_head,
            block_size,
            tier1_len,
        );
    }

    if is_paged && max_storage < 5 {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "flash_decode_paged_two_tier requires max_storage_buffers_per_shader_stage >= 5, device has {max_storage}"
            ),
        });
    }

    let total_splits = plan.t1_splits + plan.t2_splits;
    if cfg.batch > max_wg || cfg.n_q > max_wg || total_splits > max_wg {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_two_tier downlevel grid (splits={total_splits}, n_q={}, batch={}) exceeds max_compute_workgroups_per_dimension={max_wg}",
                cfg.n_q, cfg.batch
            ),
        });
    }
    let total_splits_u32 = to_u32(total_splits, "flash_decode_two_tier total_splits")?;
    let t1_splits_u32 = to_u32(plan.t1_splits, "flash_decode_two_tier t1_splits")?;
    let t2_splits_u32 = to_u32(plan.t2_splits, "flash_decode_two_tier t2_splits")?;
    let meta1 = FlashDecodeMeta {
        n_q: to_u32(cfg.n_q, "flash_decode_two_tier n_q")?,
        n_kv: to_u32(cfg.n_kv, "flash_decode_two_tier n_kv")?,
        d_head: to_u32(cfg.d_head, "flash_decode_two_tier d_head")?,
        kv_stride: to_u32(cfg.kv_stride, "flash_decode_two_tier kv1_stride")?,
        sink_end: to_u32(plan.t1_sink_end, "flash_decode_two_tier t1_sink_end")?,
        win_start: to_u32(plan.t1_win_start, "flash_decode_two_tier t1_win_start")?,
        total_visible: to_u32(plan.t1_visible, "flash_decode_two_tier t1_visible")?,
        num_splits: total_splits_u32,
        split_len: to_u32(
            plan.t1_visible.div_ceil(plan.t1_splits),
            "flash_decode_two_tier t1_split_len",
        )?,
        blocks_per_head: to_u32(blocks_per_head, "flash_decode_two_tier blocks_per_head")?,
        block_size: to_u32(block_size, "flash_decode_two_tier block_size")?,
        scale: cfg.scale,
        kv1_len: 0,
        kv2_stride: 0,
        split_offset: 0,
        _pad: 0,
    };
    let meta2 = FlashDecodeMeta {
        kv_stride: to_u32(kv2_stride, "flash_decode_two_tier kv2_stride")?,
        sink_end: to_u32(plan.t2_sink_end, "flash_decode_two_tier t2_sink_end")?,
        win_start: to_u32(plan.t2_win_start, "flash_decode_two_tier t2_win_start")?,
        total_visible: to_u32(plan.t2_visible, "flash_decode_two_tier t2_visible")?,
        split_len: to_u32(
            plan.t2_visible.div_ceil(plan.t2_splits),
            "flash_decode_two_tier t2_split_len",
        )?,
        blocks_per_head: 0,
        block_size: 1,
        split_offset: t1_splits_u32,
        ..meta1
    };

    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let t1_vec4_aligned = q.raw().size().is_multiple_of(vec4_bytes)
        && k1.raw().size().is_multiple_of(vec4_bytes)
        && v1.raw().size().is_multiple_of(vec4_bytes);
    let t2_vec4_aligned = q.raw().size().is_multiple_of(vec4_bytes)
        && k2.raw().size().is_multiple_of(vec4_bytes)
        && v2.raw().size().is_multiple_of(vec4_bytes);
    let partial_bytes_u64 =
        splitk_partials_bytes(device, cfg.batch, cfg.n_q, total_splits, cfg.d_head)?;
    let p_t1 = stage1_pipeline::<T>(device, cfg.d_head, d_cap, is_paged, true, t1_vec4_aligned);
    let p_t2 = stage1_pipeline::<T>(device, cfg.d_head, d_cap, false, true, t2_vec4_aligned);
    let merge_bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeMerge);
    let p_merge = cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<FlashDecodeMergeKernel>(),
            TypeId::of::<T>(),
            d_cap_u32,
        ),
        "hephaestus-flash-decode-merge",
        merge_bgl,
        || flash_decode_merge_shader::<T>(d_cap),
    );

    // Stage uniforms BEFORE acquiring batch scratch so any arena-overflow
    // auto-flush completes before attaching the scratch buffer to this batch.
    let (meta1_binding, meta2_binding) = device.stage_uniform_pair(
        eunomia::layout::bytes_of(&meta1),
        eunomia::layout::bytes_of(&meta2),
    )?;
    let (partials_buf, scratch_cacheable) = device.acquire_batch_scratch(partial_bytes_u64)?;
    let (u1_buf, u1_size, u1_off, c1) = meta1_binding.dynamic_binding();
    let (u2_buf, u2_size, u2_off, c2) = meta2_binding.dynamic_binding();

    let bg1 = if let Some(bt) = block_indices {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::FlashDecodePaged,
            "hephaestus-flash-decode-two-tier-dl-t1-paged",
            &[
                (u1_buf, u1_size),
                (&q.buffer, None),
                (&k1.buffer, None),
                (&v1.buffer, None),
                (&partials_buf, None),
                (&bt.buffer, None),
            ],
            c1 && scratch_cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::FlashDecodeSingle,
            "hephaestus-flash-decode-two-tier-dl-t1",
            &[
                (u1_buf, u1_size),
                (&q.buffer, None),
                (&k1.buffer, None),
                (&v1.buffer, None),
                (&partials_buf, None),
            ],
            c1 && scratch_cacheable,
        )
    };
    let bg2 = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodeSingle,
        "hephaestus-flash-decode-two-tier-dl-t2",
        &[
            (u2_buf, u2_size),
            (&q.buffer, None),
            (&k2.buffer, None),
            (&v2.buffer, None),
            (&partials_buf, None),
        ],
        c2 && scratch_cacheable,
    );
    let bg_merge = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodeMerge,
        "hephaestus-flash-decode-merge",
        &[
            (u1_buf, u1_size),
            (&partials_buf, None),
            (&out.buffer, None),
        ],
        c1 && scratch_cacheable,
    );

    device.submit_pass_or_batch_retained(
        "hephaestus-flash-decode-two-tier-downlevel",
        [meta1_binding.into_retained(), meta2_binding.into_retained()]
            .into_iter()
            .flatten(),
        |pass| {
            pass.set_pipeline(&p_t1);
            pass.set_bind_group(0, &bg1, &[u1_off]);
            pass.dispatch_workgroups(t1_splits_u32, meta1.n_q, batch_u32);
            pass.set_pipeline(&p_t2);
            pass.set_bind_group(0, &bg2, &[u2_off]);
            pass.dispatch_workgroups(t2_splits_u32, meta2.n_q, batch_u32);
            pass.set_pipeline(&p_merge);
            pass.set_bind_group(0, &bg_merge, &[u1_off]);
            pass.dispatch_workgroups(meta1.n_q, batch_u32, 1);
        },
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FlashDecodeMultiQueryMeta {
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    seq_q: u32,
    window_size: u32,
    sink_tokens: u32,
    scale: f32,
    has_window: u32,
    bidirectional_block: u32,
    _pad2: u32,
}

const _: () = assert!(core::mem::size_of::<FlashDecodeMultiQueryMeta>() == 48);

const WGSL_FLASH_DECODE_MQ_META: &str = r"
struct FlashDecodeMultiQueryMeta {
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    seq_q: u32,
    window_size: u32,
    sink_tokens: u32,
    scale: f32,
    has_window: u32,
    bidirectional_block: u32,
    _pad2: u32,
}
";

fn flash_decode_multi_query_vec4_8sg_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r#"{prelude}{WGSL_FLASH_DECODE_MQ_META}
@group(0) @binding(0) var<uniform> params: FlashDecodeMultiQueryMeta;
@group(0) @binding(1) var<storage, read> q: array<vec4<{ty}>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<{ty}>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<{ty}>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<{ty}>>;

var<workgroup> smem_m: array<f32, 8>;
var<workgroup> smem_l: array<f32, 8>;
var<workgroup> smem_o: array<array<vec4<f32>, 32>, 8>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let qi = wid.x;
    let q_head = wid.y;
    let b = wid.z;
    let tid = lid.x;
    let sg = lid.y;

    let d4 = params.d_head >> 2u;
    let lane_ok = tid < d4;
    let safe_tid = min(tid, d4 - 1u);

    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let qo_base = ((b * params.n_q + q_head) * params.seq_q + qi) * d4;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * d4;

    let end_pos = select(params.kv_len - params.seq_q + 1u + qi, params.kv_len, params.bidirectional_block != 0u);
    let sink_end = select(min(params.sink_tokens, end_pos), end_pos, params.has_window == 0u);
    let win_start = select(max(end_pos - min(end_pos, params.window_size), sink_end), end_pos, params.has_window == 0u);
    let total_visible = sink_end + (end_pos - win_start);

    let qv = select(vec4<f32>(0.0), vec4<f32>(q[qo_base + safe_tid]), lane_ok);
    var ov = vec4<f32>(0.0);
    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

    for (var vi: u32 = sg; vi < total_visible; vi = vi + 8u) {{
        let pos = select(win_start + (vi - sink_end), vi, vi < sink_end);
        let kv_row = kv_base + pos * d4;
        let kv = select(vec4<f32>(0.0), vec4<f32>(k[kv_row + safe_tid]), lane_ok);
        let full_dot = subgroupAdd(dot(qv, kv));
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
        let vv = select(vec4<f32>(0.0), vec4<f32>(v[kv_row + safe_tid]), lane_ok);
        ov = ov * alpha + vv * beta;
    }}

    if (tid == 0u) {{
        smem_m[sg] = m_i;
        smem_l[sg] = l_i;
    }}
    smem_o[sg][tid] = ov;
    workgroupBarrier();

    if (sg == 0u) {{
        var m_max: f32 = -3.402823466e38;
        var has_any: bool = false;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
            if (smem_l[s] > 0.0) {{
                let ms = smem_m[s];
                if (!has_any || ms > m_max) {{
                    m_max = ms;
                    has_any = true;
                }}
            }}
        }}
        var l_total: f32 = 0.0;
        var o_total = vec4<f32>(0.0);
        if (has_any) {{
            for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
                let ls = smem_l[s];
                if (ls > 0.0) {{
                    let ms = smem_m[s];
                    let w = select(exp(ms - m_max), 1.0, ms == m_max);
                    l_total = l_total + w * ls;
                    o_total = o_total + smem_o[s][tid] * w;
                }}
            }}
        }}
        let inv_l = select(1.0 / l_total, 0.0, l_total == 0.0);
        if (lane_ok) {{
            out[qo_base + tid] = vec4<{ty}>(o_total * inv_l);
        }}
    }}
}}
"#
    )
}

fn flash_decode_multi_query_scalar_shader<T: DialectScalar<Wgsl>>(d_cap: usize) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let q_o_decls = unrolled_q_o_decls(d_cap);
    let qk_dot = unrolled_qk_dot(d_cap, "k", "        ");
    let v_acc = unrolled_v_acc(d_cap, "v", "        ");
    let write_out = unrolled_write_out(d_cap, ty);
    format!(
        r#"{prelude}{WGSL_FLASH_DECODE_MQ_META}
@group(0) @binding(0) var<uniform> params: FlashDecodeMultiQueryMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k: array<{ty}>;
@group(0) @binding(3) var<storage, read> v: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;

var<workgroup> smem: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let qi = wid.x;
    let q_head = wid.y;
    let b = wid.z;
    let tid = lid.x;

    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let qo_base = ((b * params.n_q + q_head) * params.seq_q + qi) * params.d_head;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * params.d_head;

    let end_pos = select(params.kv_len - params.seq_q + 1u + qi, params.kv_len, params.bidirectional_block != 0u);
    let sink_end = select(min(params.sink_tokens, end_pos), end_pos, params.has_window == 0u);
    let win_start = select(max(end_pos - min(end_pos, params.window_size), sink_end), end_pos, params.has_window == 0u);

{q_o_decls}
    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

    for (var pos: u32 = 0u; pos < end_pos; pos = pos + 1u) {{
        if (!(pos < sink_end || pos >= win_start)) {{
            continue;
        }}
        let kv_row = kv_base + pos * params.d_head;
        var partial_qk: f32 = 0.0;
{qk_dot}{FLASH_DECODE_SMEM_REDUCE}
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
{v_acc}    }}

{write_out}
}}
"#
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_flash_decode_multi_query<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    k: &WgpuBuffer<T>,
    v: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    cfg: FlashDecodeConfig,
    seq_q: usize,
    bidirectional_block: bool,
) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "F16 flash_decode_multi_query requires DeviceFeature::ShaderF16".to_string(),
        });
    }
    validate_flash_decode_multi_query_config(q.len(), k.len(), v.len(), out.len(), cfg, seq_q)?;
    if out.aliases(q) || out.aliases(k) || out.aliases(v) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "flash_decode_multi_query output must not alias q, k, or v".to_string(),
        });
    }
    if cfg.batch == 0 || cfg.n_q == 0 || cfg.n_kv == 0 || cfg.d_head == 0 || seq_q == 0 {
        return Ok(());
    }
    let meta = FlashDecodeMultiQueryMeta {
        n_q: to_u32(cfg.n_q, "flash_decode_mq n_q")?,
        n_kv: to_u32(cfg.n_kv, "flash_decode_mq n_kv")?,
        d_head: to_u32(cfg.d_head, "flash_decode_mq d_head")?,
        kv_stride: to_u32(cfg.kv_stride, "flash_decode_mq kv_stride")?,
        kv_len: to_u32(cfg.kv_len, "flash_decode_mq kv_len")?,
        seq_q: to_u32(seq_q, "flash_decode_mq seq_q")?,
        window_size: to_u32(cfg.window_size.unwrap_or(0), "flash_decode_mq window_size")?,
        sink_tokens: to_u32(cfg.num_sink_tokens, "flash_decode_mq sink_tokens")?,
        scale: cfg.scale,
        has_window: u32::from(cfg.window_size.is_some()),
        bidirectional_block: u32::from(bidirectional_block),
        _pad2: 0,
    };
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeSingle);
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let use_vec4 = cfg.d_head <= 128
        && cfg.d_head.is_multiple_of(4)
        && supports_fixed_32_subgroups(device)
        && q.raw().size().is_multiple_of(vec4_bytes)
        && k.raw().size().is_multiple_of(vec4_bytes)
        && v.raw().size().is_multiple_of(vec4_bytes)
        && out.raw().size().is_multiple_of(vec4_bytes);

    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension as usize;
    if cfg.batch > max_wg || cfg.n_q > max_wg || seq_q > max_wg {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_multi_query dispatch grid ({seq_q}, {}, {}) exceeds max_compute_workgroups_per_dimension={max_wg}",
                cfg.n_q, cfg.batch
            ),
        });
    }
    let (pipeline, wg_x, wg_y, wg_z) = if use_vec4 {
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<FlashDecodeMultiQueryVec4Kernel>(),
                TypeId::of::<T>(),
                1,
            ),
            "hephaestus-flash-decode-mq-vec4-8sg",
            bgl,
            || flash_decode_multi_query_vec4_8sg_shader::<T>(),
        ) {
            (
                p,
                to_u32(seq_q, "flash_decode_mq wg_x")?,
                to_u32(cfg.n_q, "flash_decode_mq wg_y")?,
                to_u32(cfg.batch, "flash_decode_mq wg_z")?,
            )
        } else {
            let d_cap = cfg.d_head.div_ceil(32);
            let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
            let p = cached_pipeline_with_layout(
                device,
                (
                    TypeId::of::<FlashDecodeMultiQueryScalarKernel>(),
                    TypeId::of::<T>(),
                    d_cap_u32,
                ),
                "hephaestus-flash-decode-mq-scalar",
                bgl,
                || flash_decode_multi_query_scalar_shader::<T>(d_cap),
            );
            (
                p,
                to_u32(seq_q, "flash_decode_mq wg_x")?,
                to_u32(cfg.n_q, "flash_decode_mq wg_y")?,
                to_u32(cfg.batch, "flash_decode_mq wg_z")?,
            )
        }
    } else {
        let d_cap = cfg.d_head.div_ceil(32);
        let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
        let p = cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<FlashDecodeMultiQueryScalarKernel>(),
                TypeId::of::<T>(),
                d_cap_u32,
            ),
            "hephaestus-flash-decode-mq-scalar",
            bgl,
            || flash_decode_multi_query_scalar_shader::<T>(d_cap),
        );
        (
            p,
            to_u32(seq_q, "flash_decode_mq wg_x")?,
            to_u32(cfg.n_q, "flash_decode_mq wg_y")?,
            to_u32(cfg.batch, "flash_decode_mq wg_z")?,
        )
    };

    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bg = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodeSingle,
        "hephaestus-flash-decode-mq",
        &[
            (u_buf, u_size),
            (&q.buffer, None),
            (&k.buffer, None),
            (&v.buffer, None),
            (&out.buffer, None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-flash-decode-mq",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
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

                fn flash_decode_two_tier_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k1: &WgpuBuffer<$ty>,
                    v1: &WgpuBuffer<$ty>,
                    k2: &WgpuBuffer<$ty>,
                    v2: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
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
                    dispatch_flash_decode_two_tier(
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
                    )
                }

                fn flash_decode_paged_two_tier_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k_blocks: &WgpuBuffer<$ty>,
                    v_blocks: &WgpuBuffer<$ty>,
                    block_indices: &WgpuBuffer<u32>,
                    k_tail: &WgpuBuffer<$ty>,
                    v_tail: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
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
                    dispatch_flash_decode_two_tier(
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
                    )
                }

                fn quest_select_blocks_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k_min: &WgpuBuffer<$ty>,
                    k_max: &WgpuBuffer<$ty>,
                    out_indices: &WgpuBuffer<u32>,
                    cfg: QuestSelectConfig,
                ) -> Result<()> {
                    crate::application::quest_select_seam::dispatch_quest_select_blocks(
                        device,
                        q,
                        k_min,
                        k_max,
                        out_indices,
                        cfg,
                    )
                }

                fn flash_decode_multi_query_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k: &WgpuBuffer<$ty>,
                    v: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    dispatch_flash_decode_multi_query(device, q, k, v, out, cfg, seq_q, false)
                }

                fn flash_decode_multi_query_bidirectional_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k: &WgpuBuffer<$ty>,
                    v: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    cfg: FlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    dispatch_flash_decode_multi_query(device, q, k, v, out, cfg, seq_q, true)
                }

                fn flash_decode_head_masked_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k: &WgpuBuffer<$ty>,
                    v: &WgpuBuffer<$ty>,
                    head_weights: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                ) -> Result<()> {
                    crate::application::flash_decode_moh_seam::dispatch_flash_decode_head_masked(
                        device, q, k, v, head_weights, out, cfg,
                    )
                }

                fn flash_decode_multi_query_head_masked_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k: &WgpuBuffer<$ty>,
                    v: &WgpuBuffer<$ty>,
                    head_weights: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    crate::application::flash_decode_moh_seam::dispatch_flash_decode_multi_query_head_masked(
                        device, q, k, v, head_weights, out, cfg, seq_q, false,
                    )
                }

                fn flash_decode_multi_query_head_masked_bidirectional_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k: &WgpuBuffer<$ty>,
                    v: &WgpuBuffer<$ty>,
                    head_weights: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    cfg: HeadMaskedFlashDecodeConfig,
                    seq_q: usize,
                ) -> Result<()> {
                    crate::application::flash_decode_moh_seam::dispatch_flash_decode_multi_query_head_masked(
                        device, q, k, v, head_weights, out, cfg, seq_q, true,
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
    use hephaestus_core::ComputeDevice;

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

        let err2 = WgpuFlashAttentionDecodeOps
            .flash_decode_paged_two_tier_into(
                &device,
                &q,
                &k,
                &v,
                &bt,
                &k,
                &v,
                &out_aliasing_bt,
                cfg,
                2,
                1,
                2,
                2,
                1,
            )
            .expect_err("two-tier out aliasing block_indices must be rejected");
        assert!(matches!(err2, HephaestusError::InvalidConfiguration { .. }));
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

        for is_paged in [false, true] {
            for is_split in [false, true] {
                let src = flash_decode_two_tier_stage1_shader::<F16>(4, is_paged, is_split, true);
                assert!(src.starts_with("enable f16;"), "{src}");
                assert!(!src.contains("enable subgroups;"), "{src}");
                assert!(src.contains("subgroupAdd"), "{src}");
                assert!(src.contains("params.kv1_len"), "{src}");
                assert!(src.contains("params.kv2_stride"), "{src}");
                assert!(
                    src.contains("var<workgroup> smem: array<f32, 32>;"),
                    "{src}"
                );
                if is_paged {
                    assert!(src.contains("@binding(7)"), "{src}");
                }
            }
        }
    }

    #[test]
    fn choose_num_splits_adapts_to_batch_q_heads() {
        // Small batch*n_q (< 64): lower threshold (128) and finer split target (64).
        for bq in [1, 8, 32, 63] {
            assert_eq!(choose_num_splits(0, bq), 1);
            assert_eq!(choose_num_splits(128, bq), 1);
            assert_eq!(choose_num_splits(129, bq), 3);
            assert_eq!(choose_num_splits(384, bq), 6);
            assert_eq!(choose_num_splits(511, bq), 8);
            assert_eq!(choose_num_splits(512, bq), 8);
            assert_eq!(choose_num_splits(513, bq), 9);
            assert_eq!(choose_num_splits(100_000, bq), SPLIT_K_MAX_SPLITS);
        }

        // Large batch*n_q (>= 64): higher threshold (512) and coarser target (128).
        for bq in [64, 128, 512] {
            assert_eq!(choose_num_splits(128, bq), 1);
            assert_eq!(choose_num_splits(129, bq), 1);
            assert_eq!(choose_num_splits(384, bq), 1);
            assert_eq!(choose_num_splits(511, bq), 1);
            assert_eq!(choose_num_splits(512, bq), 1);
            assert_eq!(choose_num_splits(513, bq), 5);
            assert_eq!(choose_num_splits(100_000, bq), SPLIT_K_MAX_SPLITS);
        }
    }

    #[test]
    fn partition_two_tier_visible_covers_boundary_cases() {
        // 1. Full visibility spanning both tiers.
        let p = partition_two_tier_visible(128, 30, None, 0, 64);
        assert_eq!(p.total_visible, 158);
        assert_eq!((p.t1_sink_end, p.t1_win_start, p.t1_visible), (0, 0, 128));
        assert_eq!((p.t2_sink_end, p.t2_win_start, p.t2_visible), (0, 0, 30));
        assert_eq!(p.t1_visible + p.t2_visible, p.total_visible);

        // 2. Window + sink crossing tier boundary.
        let p = partition_two_tier_visible(128, 30, Some(64), 4, 64);
        assert_eq!(p.total_visible, 68);
        assert_eq!((p.t1_sink_end, p.t1_win_start, p.t1_visible), (4, 94, 38));
        assert_eq!((p.t2_sink_end, p.t2_win_start, p.t2_visible), (0, 0, 30));
        assert_eq!(p.t1_visible + p.t2_visible, p.total_visible);

        // 3. Window strictly inside tier 2, sink in tier 1.
        let p = partition_two_tier_visible(128, 30, Some(20), 4, 64);
        assert_eq!(p.total_visible, 24);
        assert_eq!((p.t1_sink_end, p.t1_win_start, p.t1_visible), (4, 128, 4));
        assert_eq!((p.t2_sink_end, p.t2_win_start, p.t2_visible), (0, 10, 20));
        assert_eq!(p.t1_visible + p.t2_visible, p.total_visible);

        // 4. Empty tier 1 visible (no sink, window < kv2_len).
        let p = partition_two_tier_visible(128, 30, Some(15), 0, 64);
        assert_eq!(p.total_visible, 15);
        assert_eq!(p.t1_visible, 0);
        assert_eq!(p.t1_splits, 0);
        assert_eq!((p.t2_sink_end, p.t2_win_start, p.t2_visible), (0, 15, 15));

        // 5. Sink spanning tier boundary.
        let p = partition_two_tier_visible(3, 10, Some(4), 6, 64);
        assert_eq!(p.total_visible, 10);
        assert_eq!((p.t1_sink_end, p.t1_win_start, p.t1_visible), (3, 3, 3));
        assert_eq!((p.t2_sink_end, p.t2_win_start, p.t2_visible), (3, 6, 7));
        assert_eq!(p.t1_visible + p.t2_visible, p.total_visible);

        // 6. Split-K split allocation on large tiers for both small and large batch*n_q.
        for bq in [8, 64] {
            let p = partition_two_tier_visible(1024, 600, None, 0, bq);
            assert_eq!(p.t1_visible + p.t2_visible, 1624);
            assert!(p.t1_splits >= 2 && p.t2_splits >= 2);
            assert!(p.t1_splits + p.t2_splits <= SPLIT_K_MAX_SPLITS);
        }

        // 7. Adaptive 129..=512 band splits when batch_q_heads < 64, stays 1 when >= 64.
        let p_small = partition_two_tier_visible(256, 130, None, 0, 16);
        assert_eq!(p_small.total_visible, 386);
        assert_eq!(p_small.t1_splits, 4);
        assert_eq!(p_small.t2_splits, 3);
        let p_large = partition_two_tier_visible(256, 130, None, 0, 64);
        assert_eq!(p_large.t1_splits, 1);
        assert_eq!(p_large.t2_splits, 1);
    }

    #[test]
    fn subgroup_flash_decode_shader_compiles_when_supported() {
        let Ok(device) =
            WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
                "hephaestus-flash-decode-sg-probe",
                hephaestus_core::DevicePreference::HighPerformance,
                &[DeviceFeature::Subgroups, DeviceFeature::ShaderF16],
                WgpuDevice::default_device_limits(),
            )
        else {
            return;
        };
        if !device.supports_device_feature(DeviceFeature::Subgroups) {
            return;
        }
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeSingle);
        let res = try_cached_pipeline_with_layout(
            &device,
            (
                TypeId::of::<FlashDecodeSingleKernel>(),
                TypeId::of::<f32>(),
                9,
            ),
            "hephaestus-flash-decode-sg-probe",
            bgl,
            || flash_decode_stage1_shader::<f32>(4, false, false, true),
        );
        res.expect("flash_decode f32 subgroup shader must compile cleanly");
        if device.supports_device_feature(DeviceFeature::ShaderF16) {
            let res_f16 = try_cached_pipeline_with_layout(
                &device,
                (
                    TypeId::of::<FlashDecodeSingleKernel>(),
                    TypeId::of::<F16>(),
                    9,
                ),
                "hephaestus-flash-decode-sg-probe-f16",
                bgl,
                || flash_decode_stage1_shader::<F16>(4, false, false, true),
            );
            res_f16.expect("flash_decode f16 subgroup shader must compile cleanly");
            if supports_fixed_32_subgroups(&device) {
                let res_vec4 = try_cached_pipeline_with_layout(
                    &device,
                    (
                        TypeId::of::<FlashDecodeVec4SingleKernel>(),
                        TypeId::of::<F16>(),
                        1,
                    ),
                    "hephaestus-flash-decode-vec4-4sg-probe-f16",
                    bgl,
                    || flash_decode_stage1_vec4_4sg_shader::<F16>(false, false),
                );
                res_vec4.expect("flash_decode f16 vec4 4sg shader must compile cleanly");
            }
        }
    }
}
