//! WGPU implementation of [`hephaestus_core::FlashAttentionDecodeOps::quest_select_blocks_into`].
//!
//! Zero-D2H GPU Quest block selection supporting both `f32` and `eunomia::F16`:
//! - **Fused 1-dispatch fast path** (`middle_avail <= 1024`, up to 65,536-token
//!   context at block size 64): zero scratch buffer, shared memory <= 4,608 B,
//!   100% `BindGroupCache`-cacheable via canonical `[DynUniform, Ro, Ro, Ro, Rw]`.
//! - **2-stage parallel path** (`middle_avail > 1024`, or `!per_kv_head` with
//!   `middle_avail * batch * n_kv >= 16` when scratch and dispatch limits allow):
//!   Stage 1 scores `(middle_avail, n_kv, batch)` into batch-owned scratch
//!   `scores` (or unpooled ephemeral scratch outside a batch), Stage 2 runs
//!   strict-total-order iterative Top-K + insertion sort + replicate. Both
//!   2-stage bind groups hit `BindGroupCache` when batched and using the batch
//!   uniform arena + scratch buffer.
//! - **Pinned fast path** (`middle_pick == 0 || middle_pick == middle_avail`):
//!   skips scoring and scratch allocation regardless of `middle_avail`, writing
//!   pinned indices directly via the fused pipeline.

use std::any::TypeId;

use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, QuestSelectConfig, Result, Wgsl,
    validate_quest_select_config,
};

use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

const FUSED_MAX_MIDDLE_BLOCKS: usize = 1024;
const PARALLEL_GLOBAL_WORK_THRESHOLD: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuestSelectMeta {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    num_blocks: u32,
    sink_end: u32,
    recent_start: u32,
    middle_pick: u32,
    blocks_per_head: u32,
    per_kv_head: u32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = assert!(core::mem::size_of::<QuestSelectMeta>() == 48);

const WGSL_QUEST_COMMON: &str = r"struct QuestSelectMeta {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    num_blocks: u32,
    sink_end: u32,
    recent_start: u32,
    middle_pick: u32,
    blocks_per_head: u32,
    per_kv_head: u32,
    _pad0: u32,
    _pad1: u32,
}

fn is_nan_f32(x: f32) -> bool {
    let bits = bitcast<u32>(x);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn quest_max_nan_prop(a: f32, b: f32) -> f32 {
    let a_nan = is_nan_f32(a);
    let b_nan = is_nan_f32(b);
    let m = select(select(b, a, a >= b), 0.0, a == 0.0 && b == 0.0);
    return select(m, bitcast<f32>(0x7fc00000u), a_nan || b_nan);
}

fn f32_to_total_order_u32(x: f32) -> u32 {
    if (is_nan_f32(x)) {
        return 0u;
    }
    let bits = bitcast<u32>(x);
    let norm = select(bits, 0u, bits == 0x80000000u);
    let mask = select(0x80000000u, 0xffffffffu, (norm & 0x80000000u) != 0u);
    return norm ^ mask;
}
";

struct QuestSelectFusedKernel;
struct QuestSelectStage1Kernel;
struct QuestSelectStage2Kernel;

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

fn dot_reduce_snippets(use_subgroups: bool) -> (&'static str, &'static str) {
    if use_subgroups {
        (
            "\n    @builtin(subgroup_size) sg_size: u32,",
            r"            let sg_sum = subgroupAdd(partial_dot);
            var full_dot: f32 = sg_sum;
            if (sg_size != 32u) {
                smem_f[tid] = partial_dot;
                workgroupBarrier();
                if (tid < 16u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 16u]; }
                workgroupBarrier();
                if (tid < 8u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 8u]; }
                workgroupBarrier();
                if (tid < 4u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 4u]; }
                workgroupBarrier();
                if (tid < 2u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 2u]; }
                workgroupBarrier();
                if (tid == 0u) { smem_f[0] = smem_f[0] + smem_f[1]; }
                workgroupBarrier();
                full_dot = smem_f[0];
                // Wait for every lane to read `smem_f[0]` before the next iteration
                // overwrites `smem_f[tid]` (WAR hazard on <32-wide SIMD).
                workgroupBarrier();
            }",
        )
    } else {
        (
            "",
            r"            smem_f[tid] = partial_dot;
            workgroupBarrier();
            if (tid < 16u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 16u]; }
            workgroupBarrier();
            if (tid < 8u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 8u]; }
            workgroupBarrier();
            if (tid < 4u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 4u]; }
            workgroupBarrier();
            if (tid < 2u) { smem_f[tid] = smem_f[tid] + smem_f[tid + 2u]; }
            workgroupBarrier();
            if (tid == 0u) { smem_f[0] = smem_f[0] + smem_f[1]; }
            workgroupBarrier();
            let full_dot: f32 = smem_f[0];
            // Wait for every lane to read `smem_f[0]` before the next iteration
            // overwrites `smem_f[tid]` (WAR hazard on <32-wide SIMD).
            workgroupBarrier();",
        )
    }
}

fn phase_b_snippet(load_score_key: &str) -> String {
    format!(
        r"    var has_prev: bool = false;
    var prev_key: u32 = 0u;
    var prev_idx: u32 = 0u;

    for (var k: u32 = 0u; k < params.middle_pick; k = k + 1u) {{
        var best_ok: u32 = 0u;
        var best_key: u32 = 0u;
        var best_idx: u32 = 0u;
        for (var mi: u32 = tid; mi < middle_avail; mi = mi + 32u) {{
            let blk = params.sink_end + mi;
            let s_key = {load_score_key};
            let eligible = !has_prev || s_key < prev_key || (s_key == prev_key && blk > prev_idx);
            if (eligible) {{
                let better = (best_ok == 0u) || s_key > best_key || (s_key == best_key && blk < best_idx);
                if (better) {{
                    best_ok = 1u;
                    best_key = s_key;
                    best_idx = blk;
                }}
            }}
        }}

        smem_k[tid] = best_key;
        smem_i[tid] = best_idx;
        smem_ok[tid] = best_ok;
        workgroupBarrier();

        for (var step: u32 = 16u; step > 0u; step = step >> 1u) {{
            if (tid < step) {{
                let o_ok = smem_ok[tid + step];
                let o_key = smem_k[tid + step];
                let o_idx = smem_i[tid + step];
                if (o_ok != 0u) {{
                    let cur_ok = smem_ok[tid];
                    let cur_key = smem_k[tid];
                    let cur_idx = smem_i[tid];
                    if (cur_ok == 0u || o_key > cur_key || (o_key == cur_key && o_idx < cur_idx)) {{
                        smem_ok[tid] = 1u;
                        smem_k[tid] = o_key;
                        smem_i[tid] = o_idx;
                    }}
                }}
            }}
            workgroupBarrier();
        }}

        prev_key = smem_k[0];
        prev_idx = smem_i[0];
        has_prev = true;
        if (tid == 0u) {{
            out_indices[row0_base + params.sink_end + k] = prev_idx;
        }}
        // Wait for every lane to read `smem_*[0]` before the next Top-K step
        // overwrites `smem_*[tid]` (WAR hazard on <32-wide SIMD).
        workgroupBarrier();
    }}

    if (tid == 0u) {{
        for (var i: u32 = 1u; i < params.middle_pick; i = i + 1u) {{
            let val = out_indices[row0_base + params.sink_end + i];
            var j: u32 = i;
            while (j > 0u) {{
                let prev = out_indices[row0_base + params.sink_end + j - 1u];
                if (prev <= val) {{
                    break;
                }}
                out_indices[row0_base + params.sink_end + j] = prev;
                j = j - 1u;
            }}
            out_indices[row0_base + params.sink_end + j] = val;
        }}
    }}
    for (var s: u32 = tid; s < params.sink_end; s = s + 32u) {{
        out_indices[row0_base + s] = s;
    }}
    let recent_len = params.num_blocks - params.recent_start;
    for (var r: u32 = tid; r < recent_len; r = r + 32u) {{
        out_indices[row0_base + params.sink_end + params.middle_pick + r] = params.recent_start + r;
    }}
    workgroupBarrier();

    if (params.per_kv_head == 0u) {{
        for (var g: u32 = 1u; g < bh; g = g + 1u) {{
            let dst_base = g * params.blocks_per_head;
            for (var c: u32 = tid; c < params.blocks_per_head; c = c + 32u) {{
                out_indices[dst_base + c] = out_indices[c];
            }}
        }}
    }}"
    )
}

fn quest_select_fused_shader<T: DialectScalar<Wgsl>>(d_cap: usize, use_subgroups: bool) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let (sg_builtins, reduce_expr) = dot_reduce_snippets(use_subgroups);
    let phase_b = phase_b_snippet("block_scores[mi]");

    format!(
        r#"{prelude}{WGSL_QUEST_COMMON}
@group(0) @binding(0) var<uniform> params: QuestSelectMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k_min: array<{ty}>;
@group(0) @binding(3) var<storage, read> k_max: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> out_indices: array<u32>;

var<workgroup> block_scores: array<u32, 1024>;
var<workgroup> smem_f: array<f32, 32>;
var<workgroup> smem_k: array<u32, 32>;
var<workgroup> smem_i: array<u32, 32>;
var<workgroup> smem_ok: array<u32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let tid = lid.x;
    let bh = params.batch * params.n_kv;
    let middle_avail = params.recent_start - params.sink_end;
    let row0_base = select(0u, (wid.y * params.n_kv + wid.x) * params.blocks_per_head, params.per_kv_head != 0u);

    if (params.middle_pick == 0u || params.middle_pick == middle_avail) {{
        let recent_len = params.num_blocks - params.recent_start;
        for (var s: u32 = tid; s < params.sink_end; s = s + 32u) {{
            out_indices[row0_base + s] = s;
        }}
        for (var m: u32 = tid; m < params.middle_pick; m = m + 32u) {{
            out_indices[row0_base + params.sink_end + m] = params.sink_end + m;
        }}
        for (var r: u32 = tid; r < recent_len; r = r + 32u) {{
            out_indices[row0_base + params.sink_end + params.middle_pick + r] = params.recent_start + r;
        }}
        workgroupBarrier();
        if (params.per_kv_head == 0u) {{
            for (var g: u32 = 1u; g < bh; g = g + 1u) {{
                let dst_base = g * params.blocks_per_head;
                for (var c: u32 = tid; c < params.blocks_per_head; c = c + 32u) {{
                    out_indices[dst_base + c] = out_indices[c];
                }}
            }}
        }}
        return;
    }}

    let n_rep = params.n_q / params.n_kv;
    let g_start = select(0u, wid.y * params.n_kv + wid.x, params.per_kv_head != 0u);
    let g_end = select(bh, g_start + 1u, params.per_kv_head != 0u);

    var k_lo: array<f32, {d_cap}>;
    var k_hi: array<f32, {d_cap}>;

    for (var blk: u32 = params.sink_end; blk < params.recent_start; blk = blk + 1u) {{
        var blk_score: f32 = 0.0;
        for (var g: u32 = g_start; g < g_end; g = g + 1u) {{
            let b = g / params.n_kv;
            let kv_head = g % params.n_kv;
            let k_base = (g * params.num_blocks + blk) * params.d_head;
            for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
                let d = tid + j * 32u;
                if (d < params.d_head) {{
                    k_lo[j] = f32(k_min[k_base + d]);
                    k_hi[j] = f32(k_max[k_base + d]);
                }} else {{
                    k_lo[j] = 0.0;
                    k_hi[j] = 0.0;
                }}
            }}
            var best_rep: f32 = bitcast<f32>(0xff800000u);
            for (var r: u32 = 0u; r < n_rep; r = r + 1u) {{
                let q_head = kv_head * n_rep + r;
                let q_base = (b * params.n_q + q_head) * params.d_head;
                var partial_dot: f32 = 0.0;
                for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
                    let d = tid + j * 32u;
                    if (d < params.d_head) {{
                        let qv = f32(q[q_base + d]);
                        partial_dot = partial_dot + quest_max_nan_prop(qv * k_lo[j], qv * k_hi[j]);
                    }}
                }}
{reduce_expr}
                best_rep = select(quest_max_nan_prop(best_rep, full_dot), full_dot, r == 0u);
            }}
            blk_score = blk_score + best_rep;
        }}
        if (tid == 0u) {{
            block_scores[blk - params.sink_end] = f32_to_total_order_u32(blk_score);
        }}
    }}
    workgroupBarrier();

{phase_b}
}}
"#
    )
}

fn quest_select_stage1_shader<T: DialectScalar<Wgsl>>(d_cap: usize, use_subgroups: bool) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let (sg_builtins, reduce_expr) = dot_reduce_snippets(use_subgroups);

    format!(
        r#"{prelude}{WGSL_QUEST_COMMON}
@group(0) @binding(0) var<uniform> params: QuestSelectMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k_min: array<{ty}>;
@group(0) @binding(3) var<storage, read> k_max: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;

var<workgroup> smem_f: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let mi = wid.x;
    let kv_head = wid.y;
    let b = wid.z;
    let tid = lid.x;

    let middle_avail = params.recent_start - params.sink_end;
    let blk = params.sink_end + mi;
    let g = b * params.n_kv + kv_head;
    let k_base = (g * params.num_blocks + blk) * params.d_head;
    let n_rep = params.n_q / params.n_kv;

    var k_lo: array<f32, {d_cap}>;
    var k_hi: array<f32, {d_cap}>;
    for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
        let d = tid + j * 32u;
        if (d < params.d_head) {{
            k_lo[j] = f32(k_min[k_base + d]);
            k_hi[j] = f32(k_max[k_base + d]);
        }} else {{
            k_lo[j] = 0.0;
            k_hi[j] = 0.0;
        }}
    }}

    var best_rep: f32 = bitcast<f32>(0xff800000u);
    for (var r: u32 = 0u; r < n_rep; r = r + 1u) {{
        let q_head = kv_head * n_rep + r;
        let q_base = (b * params.n_q + q_head) * params.d_head;
        var partial_dot: f32 = 0.0;
        for (var j: u32 = 0u; j < {d_cap}u; j = j + 1u) {{
            let d = tid + j * 32u;
            if (d < params.d_head) {{
                let qv = f32(q[q_base + d]);
                partial_dot = partial_dot + quest_max_nan_prop(qv * k_lo[j], qv * k_hi[j]);
            }}
        }}
{reduce_expr}
        best_rep = select(quest_max_nan_prop(best_rep, full_dot), full_dot, r == 0u);
    }}

    if (tid == 0u) {{
        scores[g * middle_avail + mi] = best_rep;
    }}
}}
"#
    )
}

fn quest_select_stage2_shader(prereduce_global: bool) -> String {
    if prereduce_global {
        let phase_b = phase_b_snippet("block_scores[mi]");
        return format!(
            r"{WGSL_QUEST_COMMON}
@group(0) @binding(0) var<uniform> params: QuestSelectMeta;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;

var<workgroup> block_scores: array<u32, 1024>;
var<workgroup> smem_k: array<u32, 32>;
var<workgroup> smem_i: array<u32, 32>;
var<workgroup> smem_ok: array<u32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let tid = lid.x;
    let bh = params.batch * params.n_kv;
    let middle_avail = params.recent_start - params.sink_end;
    let row0_base = 0u;

    for (var mi: u32 = tid; mi < middle_avail; mi = mi + 32u) {{
        var total: f32 = 0.0;
        for (var g: u32 = 0u; g < bh; g = g + 1u) {{
            total = total + scores[g * middle_avail + mi];
        }}
        block_scores[mi] = f32_to_total_order_u32(total);
    }}
    workgroupBarrier();

{phase_b}
}}
"
        );
    }
    let phase_b = phase_b_snippet("load_score_key(mi, g_self, bh, middle_avail)");
    format!(
        r"{WGSL_QUEST_COMMON}
@group(0) @binding(0) var<uniform> params: QuestSelectMeta;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_indices: array<u32>;

var<workgroup> smem_k: array<u32, 32>;
var<workgroup> smem_i: array<u32, 32>;
var<workgroup> smem_ok: array<u32, 32>;

fn load_score_key(mi: u32, g_self: u32, bh: u32, middle_avail: u32) -> u32 {{
    if (params.per_kv_head != 0u) {{
        return f32_to_total_order_u32(scores[g_self * middle_avail + mi]);
    }}
    var total: f32 = 0.0;
    for (var g: u32 = 0u; g < bh; g = g + 1u) {{
        total = total + scores[g * middle_avail + mi];
    }}
    return f32_to_total_order_u32(total);
}}

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let tid = lid.x;
    let bh = params.batch * params.n_kv;
    let middle_avail = params.recent_start - params.sink_end;
    let g_self = wid.y * params.n_kv + wid.x;
    let row0_base = select(0u, g_self * params.blocks_per_head, params.per_kv_head != 0u);

{phase_b}
}}
"
    )
}

fn fused_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    d_cap: usize,
) -> wgpu::ComputePipeline {
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::QuestSelectFused);
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<QuestSelectFusedKernel>(),
                TypeId::of::<T>(),
                d_cap_u32 * 2 + 1,
            ),
            "hephaestus-quest-select-fused-sg",
            bgl,
            || quest_select_fused_shader::<T>(d_cap, true),
        )
    {
        return pipeline;
    }
    cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<QuestSelectFusedKernel>(),
            TypeId::of::<T>(),
            d_cap_u32 * 2,
        ),
        "hephaestus-quest-select-fused",
        bgl,
        || quest_select_fused_shader::<T>(d_cap, false),
    )
}

fn stage1_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    d_cap: usize,
) -> wgpu::ComputePipeline {
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::QuestSelectFused);
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<QuestSelectStage1Kernel>(),
                TypeId::of::<T>(),
                d_cap_u32 * 2 + 1,
            ),
            "hephaestus-quest-select-stage1-sg",
            bgl,
            || quest_select_stage1_shader::<T>(d_cap, true),
        )
    {
        return pipeline;
    }
    cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<QuestSelectStage1Kernel>(),
            TypeId::of::<T>(),
            d_cap_u32 * 2,
        ),
        "hephaestus-quest-select-stage1",
        bgl,
        || quest_select_stage1_shader::<T>(d_cap, false),
    )
}

fn stage2_pipeline(device: &WgpuDevice, prereduce_global: bool) -> wgpu::ComputePipeline {
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::QuestSelectStage2);
    let variant = u32::from(prereduce_global);
    cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<QuestSelectStage2Kernel>(),
            TypeId::of::<u32>(),
            variant,
        ),
        if prereduce_global {
            "hephaestus-quest-select-stage2-prereduced"
        } else {
            "hephaestus-quest-select-stage2"
        },
        bgl,
        || quest_select_stage2_shader(prereduce_global),
    )
}

pub(crate) fn dispatch_quest_select_blocks<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    k_min: &WgpuBuffer<T>,
    k_max: &WgpuBuffer<T>,
    out_indices: &WgpuBuffer<u32>,
    cfg: QuestSelectConfig,
) -> Result<()> {
    let blocks_per_head =
        validate_quest_select_config(q.len(), k_min.len(), k_max.len(), out_indices.len(), cfg)?;
    if out_indices.aliases(q) || out_indices.aliases(k_min) || out_indices.aliases(k_max) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "quest_select out_indices must not alias q, k_min, or k_max".to_string(),
        });
    }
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
    let d_cap = d_cap_for_head_dim(cfg.d_head);
    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension as usize;
    let (grid_x, grid_y) = if cfg.per_kv_head {
        (cfg.n_kv, cfg.batch)
    } else {
        (1, 1)
    };
    if grid_x > max_wg || grid_y > max_wg {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quest_select dispatch grid ({grid_x}, {grid_y}, 1) exceeds max_compute_workgroups_per_dimension={max_wg}"
            ),
        });
    }

    let _ = to_u32(q.len(), "quest_select q.len")?;
    let _ = to_u32(k_min.len(), "quest_select k_min.len")?;
    let _ = to_u32(k_max.len(), "quest_select k_max.len")?;
    let _ = to_u32(out_indices.len(), "quest_select out_indices.len")?;

    let meta = QuestSelectMeta {
        batch: to_u32(cfg.batch, "quest_select batch")?,
        n_q: to_u32(cfg.n_q, "quest_select n_q")?,
        n_kv: to_u32(cfg.n_kv, "quest_select n_kv")?,
        d_head: to_u32(cfg.d_head, "quest_select d_head")?,
        num_blocks: to_u32(cfg.num_blocks, "quest_select num_blocks")?,
        sink_end: to_u32(sink_end, "quest_select sink_end")?,
        recent_start: to_u32(recent_start, "quest_select recent_start")?,
        middle_pick: to_u32(middle_pick, "quest_select middle_pick")?,
        blocks_per_head: to_u32(blocks_per_head, "quest_select blocks_per_head")?,
        per_kv_head: u32::from(cfg.per_kv_head),
        _pad0: 0,
        _pad1: 0,
    };

    let grid_x_u32 = to_u32(grid_x, "quest_select grid_x")?;
    let grid_y_u32 = to_u32(grid_y, "quest_select grid_y")?;

    let is_pinned = middle_pick == 0 || middle_pick == middle_avail;
    let bh = cfg.batch.saturating_mul(cfg.n_kv);
    let max_scratch = device
        .limits()
        .max_storage_buffer_binding_size
        .min(device.cached_limits().max_buffer_size);
    let scores_bytes_opt = cfg
        .batch
        .checked_mul(cfg.n_kv)
        .and_then(|v| v.checked_mul(middle_avail))
        .and_then(|l| u32::try_from(l).ok())
        .and_then(|l| (l as usize).checked_mul(core::mem::size_of::<f32>()))
        .and_then(|b| u64::try_from(b).ok());
    let two_stage_supported = middle_avail <= max_wg
        && cfg.n_kv <= max_wg
        && cfg.batch <= max_wg
        && scores_bytes_opt.is_some_and(|b| b <= max_scratch);
    let use_parallel_global = !cfg.per_kv_head
        && !is_pinned
        && middle_avail.saturating_mul(bh) >= PARALLEL_GLOBAL_WORK_THRESHOLD
        && two_stage_supported;
    let use_pinned_or_fused =
        is_pinned || (!use_parallel_global && middle_avail <= FUSED_MAX_MIDDLE_BLOCKS);
    if use_pinned_or_fused {
        let pipeline = fused_pipeline::<T>(device, d_cap);
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
        let bg = device.cached_dynamic_bind_group(
            DynamicLayoutKind::QuestSelectFused,
            "hephaestus-quest-select-fused",
            &[
                (u_buf, u_size),
                (&q.buffer, None),
                (&k_min.buffer, None),
                (&k_max.buffer, None),
                (&out_indices.buffer, None),
            ],
            cacheable,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-quest-select-fused",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[u_off]);
                pass.dispatch_workgroups(grid_x_u32, grid_y_u32, 1);
            },
        );
    }

    // 2-stage parallel path (unbounded context or parallel global reduction).
    if middle_avail > max_wg || cfg.n_kv > max_wg || cfg.batch > max_wg {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "quest_select 2-stage grid ({middle_avail}, {}, {}) exceeds max_compute_workgroups_per_dimension={max_wg}",
                cfg.n_kv, cfg.batch
            ),
        });
    }
    let scores_bytes_u64 =
        scores_bytes_opt.ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "quest_select scores scratch size overflows u32/u64".to_string(),
        })?;
    if scores_bytes_u64 > max_scratch {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "batch scratch request ({scores_bytes_u64} bytes) exceeds device storage limit ({max_scratch} bytes)"
            ),
        });
    }

    let prereduce_global = !cfg.per_kv_head && middle_avail <= FUSED_MAX_MIDDLE_BLOCKS;
    let p1 = stage1_pipeline::<T>(device, d_cap);
    let p2 = stage2_pipeline(device, prereduce_global);
    // Stage uniform BEFORE acquiring batch scratch so any arena-overflow
    // auto-flush completes before attaching the scratch buffer to this batch.
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (scores_buf, scratch_cacheable) = device.acquire_batch_scratch(scores_bytes_u64)?;
    let (u_buf, u_size, u_off, u_cacheable) = meta_binding.dynamic_binding();
    let cacheable = u_cacheable && scratch_cacheable;
    let bg1 = device.cached_dynamic_bind_group(
        DynamicLayoutKind::QuestSelectFused,
        "hephaestus-quest-select-stage1",
        &[
            (u_buf, u_size),
            (&q.buffer, None),
            (&k_min.buffer, None),
            (&k_max.buffer, None),
            (&scores_buf, None),
        ],
        cacheable,
    );
    let bg2 = device.cached_dynamic_bind_group(
        DynamicLayoutKind::QuestSelectStage2,
        "hephaestus-quest-select-stage2",
        &[
            (u_buf, u_size),
            (&scores_buf, None),
            (&out_indices.buffer, None),
        ],
        cacheable,
    );
    let middle_avail_u32 = to_u32(middle_avail, "quest_select middle_avail")?;
    device.submit_pass_or_batch_retained(
        "hephaestus-quest-select-2stage",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&p1);
            pass.set_bind_group(0, &bg1, &[u_off]);
            pass.dispatch_workgroups(middle_avail_u32, meta.n_kv, meta.batch);
            pass.set_pipeline(&p2);
            pass.set_bind_group(0, &bg2, &[u_off]);
            pass.dispatch_workgroups(grid_x_u32, grid_y_u32, 1);
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use eunomia::F16;
    use hephaestus_core::ComputeDevice;

    #[test]
    fn quest_select_shaders_emit_prelude_and_no_enable_subgroups() {
        let fused_sg = quest_select_fused_shader::<F16>(4, true);
        assert!(fused_sg.starts_with("enable f16;"), "{fused_sg}");
        assert!(!fused_sg.contains("enable subgroups;"), "{fused_sg}");
        assert!(fused_sg.contains("subgroupAdd"), "{fused_sg}");
        assert!(
            fused_sg.contains("block_scores: array<u32, 1024>"),
            "{fused_sg}"
        );

        let s1 = quest_select_stage1_shader::<F16>(4, true);
        assert!(s1.starts_with("enable f16;"), "{s1}");
        assert!(!s1.contains("enable subgroups;"), "{s1}");
        assert!(s1.contains("subgroupAdd"), "{s1}");

        let s2 = quest_select_stage2_shader(false);
        assert!(!s2.contains("enable subgroups;"), "{s2}");
        assert!(s2.contains("f32_to_total_order_u32"), "{s2}");

        let s2_pre = quest_select_stage2_shader(true);
        assert!(!s2_pre.contains("enable subgroups;"), "{s2_pre}");
        assert!(
            s2_pre.contains("block_scores: array<u32, 1024>"),
            "{s2_pre}"
        );
        assert!(s2_pre.contains("workgroupBarrier()"), "{s2_pre}");
    }

    #[test]
    fn quest_select_rejects_output_aliasing_inputs() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-quest-alias-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let q = device.upload(&[1.0_f32; 4]).expect("q");
        let k_min = device.upload(&[0.5_f32; 16]).expect("k_min");
        let k_max = device.upload(&[1.5_f32; 16]).expect("k_max");
        let alias_of = |buf: &WgpuBuffer<f32>| -> WgpuBuffer<u32> {
            WgpuBuffer {
                buffer: buf.buffer.clone(),
                len: 4,
                tier: buf.tier,
                owner: buf.owner.clone(),
                marker: core::marker::PhantomData,
            }
        };
        let cfg = QuestSelectConfig {
            batch: 1,
            n_q: 1,
            n_kv: 1,
            d_head: 4,
            num_blocks: 4,
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        };
        for out_alias in [alias_of(&q), alias_of(&k_min), alias_of(&k_max)] {
            let err = dispatch_quest_select_blocks(&device, &q, &k_min, &k_max, &out_alias, cfg)
                .expect_err("aliasing must be rejected");
            assert!(matches!(err, HephaestusError::InvalidConfiguration { .. }));
        }
    }
}
