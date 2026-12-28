//! WGSL shaders for zero-D2H SparseMoL halting, SparseMoD token routing,
//! device-side MoL state initialization, row gather/scatter-add, and row-indexed Flash-Decode.

use hephaestus_core::{DialectScalar, Wgsl};

pub(super) fn init_mol_state_shader() -> String {
    r"
struct InitMolMeta {
    batch: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<uniform> params: InitMolMeta;
@group(0) @binding(1) var<storage, read_write> remain: array<f32>;
@group(0) @binding(2) var<storage, read_write> cum_halt: array<f32>;
@group(0) @binding(3) var<storage, read_write> active_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> active_rows: array<u32>;
@group(0) @binding(5) var<storage, read_write> active_count: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let i = lid.x;
    for (var r: u32 = i; r < params.batch; r = r + 64u) {
        remain[r] = 1.0;
        cum_halt[r] = 0.0;
        active_mask[r] = 1u;
        active_rows[r] = r;
    }
    if (i == 0u) {
        active_count[0] = params.batch;
        active_count[1] = 1u;
        active_count[2] = 1u;
        active_count[3] = 0u;
    }
}
"
    .to_owned()
}

pub(super) fn mol_halt_step_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r"{prelude}
struct MolMeta {{
    rows: u32,
    hidden: u32,
    is_last_loop: u32,
    hard_exit: u32,
    allow_exit: u32,
    is_first_accum: u32,
    has_pre_norm: u32,
    _pad: u32,
    gate_b: f32,
    exit_threshold: f32,
    norm_eps: f32,
    norm_feature_weight: f32,
}}
@group(0) @binding(0) var<uniform> params: MolMeta;
@group(0) @binding(1) var<storage, read> h_in: array<{ty}>;
@group(0) @binding(2) var<storage, read> pre_norm_w: array<{ty}>;
@group(0) @binding(3) var<storage, read> gate_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> remain: array<f32>;
@group(0) @binding(5) var<storage, read_write> cum_halt: array<f32>;
@group(0) @binding(6) var<storage, read_write> active_mask: array<u32>;
@group(0) @binding(7) var<storage, read_write> mol_weighted: array<{ty}>;
@group(0) @binding(8) var<storage, read_write> out_active_rows: array<u32>;
@group(0) @binding(9) var<storage, read_write> out_active_count: array<u32>;

var<workgroup> smem_sq: array<f32, 256>;
var<workgroup> smem_dot: array<f32, 256>;
var<workgroup> smem_wr: f32;

fn sigmoid_stable(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return 1.0 / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return e / (1.0 + e);
}}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {{
    let tid = lid.x;
    var n_active: u32 = 0u;
    let h_dim = params.hidden;
    let inv_h = 1.0 / f32(h_dim);
    for (var row: u32 = 0u; row < params.rows; row = row + 1u) {{
        let rbase = row * h_dim;
        let need_score = (params.is_last_loop == 0u)
            && !(params.hard_exit != 0u && active_mask[row] == 0u && params.is_first_accum == 0u);
        var sq_part: f32 = 0.0;
        var dot_part: f32 = 0.0;
        if (need_score) {{
            for (var c: u32 = tid; c < h_dim; c = c + 256u) {{
                let v = f32(h_in[rbase + c]);
                sq_part = sq_part + v * v;
            }}
        }}
        smem_sq[tid] = sq_part;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {{
            if (tid < s) {{ smem_sq[tid] = smem_sq[tid] + smem_sq[tid + s]; }}
            workgroupBarrier();
        }}
        let rms = sqrt(smem_sq[0] * inv_h + params.norm_eps);
        let inv_rms = select(0.0, 1.0 / rms, rms > 0.0);
        if (need_score) {{
            for (var c: u32 = tid; c < h_dim; c = c + 256u) {{
                let xv = f32(h_in[rbase + c]);
                let nv = select(xv, xv * inv_rms * f32(pre_norm_w[c]), params.has_pre_norm != 0u);
                dot_part = dot_part + nv * gate_w[c];
            }}
        }}
        smem_dot[tid] = dot_part;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {{
            if (tid < s) {{ smem_dot[tid] = smem_dot[tid] + smem_dot[tid + s]; }}
            workgroupBarrier();
        }}
        if (tid == 0u) {{
            var w_r: f32 = 0.0;
            if (params.is_last_loop != 0u) {{
                if (active_mask[row] != 0u || params.is_first_accum != 0u) {{
                    w_r = remain[row];
                    remain[row] = 0.0;
                    active_mask[row] = 0u;
                }}
            }} else if (need_score) {{
                var logit = params.gate_b + smem_dot[0];
                if (params.norm_feature_weight != 0.0) {{
                    logit = logit + params.norm_feature_weight * log(rms + params.norm_eps);
                }}
                let p = sigmoid_stable(logit);
                let r_cur = remain[row];
                if (params.hard_exit != 0u) {{
                    let next_cum = cum_halt[row] + r_cur * p;
                    cum_halt[row] = next_cum;
                    if (params.allow_exit != 0u && next_cum >= params.exit_threshold) {{
                        w_r = r_cur;
                        remain[row] = 0.0;
                        active_mask[row] = 0u;
                    }} else {{
                        w_r = r_cur * p;
                        remain[row] = r_cur * (1.0 - p);
                        active_mask[row] = 1u;
                    }}
                }} else {{
                    w_r = r_cur * p;
                    remain[row] = r_cur * (1.0 - p);
                    active_mask[row] = 1u;
                }}
            }}
            smem_wr = w_r;
            if (active_mask[row] != 0u) {{
                out_active_rows[n_active] = row;
                n_active = n_active + 1u;
            }}
        }}
        workgroupBarrier();
        let w_r = smem_wr;
        if (params.is_first_accum != 0u) {{
            for (var c: u32 = tid; c < h_dim; c = c + 256u) {{
                mol_weighted[rbase + c] = {ty}(w_r * f32(h_in[rbase + c]));
            }}
        }} else if (w_r != 0.0) {{
            for (var c: u32 = tid; c < h_dim; c = c + 256u) {{
                mol_weighted[rbase + c] = {ty}(f32(mol_weighted[rbase + c]) + w_r * f32(h_in[rbase + c]));
            }}
        }}
        workgroupBarrier();
    }}
    if (tid == 0u) {{
        out_active_count[0] = n_active;
        out_active_count[1] = 1u;
        out_active_count[2] = 1u;
        out_active_count[3] = 0u;
    }}
}}
"
    )
}

pub(super) fn mod_route_tokens_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r"{prelude}
struct ModMeta {{
    batch: u32,
    seq_len: u32,
    hidden: u32,
    capacity: u32,
    use_threshold: u32,
    has_parent_active: u32,
    has_pre_norm: u32,
    _pad: u32,
    router_b: f32,
    threshold: f32,
    norm_eps: f32,
    norm_feature_weight: f32,
}}
@group(0) @binding(0) var<uniform> params: ModMeta;
@group(0) @binding(1) var<storage, read> x_in: array<{ty}>;
@group(0) @binding(2) var<storage, read> pre_norm_w: array<{ty}>;
@group(0) @binding(3) var<storage, read> router_w: array<f32>;
@group(0) @binding(4) var<storage, read> parent_active: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_rows: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_weights: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_count: array<u32>;

const MAX_SEQ_PICK: u32 = 512u;
var<workgroup> smem_sq: array<f32, 256>;
var<workgroup> smem_dot: array<f32, 256>;
var<workgroup> smem_picked: array<u32, 512>;
var<workgroup> smem_scores: array<f32, 512>;

fn sigmoid_stable(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return 1.0 / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return e / (1.0 + e);
}}

fn score_row_parallel(row: u32, tid: u32, do_score: bool) -> f32 {{
    let h_dim = params.hidden;
    let rbase = row * h_dim;
    var sq_part: f32 = 0.0;
    if (do_score) {{
        for (var c: u32 = tid; c < h_dim; c = c + 256u) {{
            let v = f32(x_in[rbase + c]);
            sq_part = sq_part + v * v;
        }}
    }}
    smem_sq[tid] = sq_part;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {{
        if (tid < s) {{ smem_sq[tid] = smem_sq[tid] + smem_sq[tid + s]; }}
        workgroupBarrier();
    }}
    let rms = sqrt(smem_sq[0] * (1.0 / f32(h_dim)) + params.norm_eps);
    let inv_rms = select(0.0, 1.0 / rms, rms > 0.0);
    var dot_part: f32 = 0.0;
    if (do_score) {{
        for (var c: u32 = tid; c < h_dim; c = c + 256u) {{
            let xv = f32(x_in[rbase + c]);
            let nv = select(xv, xv * inv_rms * f32(pre_norm_w[c]), params.has_pre_norm != 0u);
            dot_part = dot_part + nv * router_w[c];
        }}
    }}
    smem_dot[tid] = dot_part;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {{
        if (tid < s) {{ smem_dot[tid] = smem_dot[tid] + smem_dot[tid + s]; }}
        workgroupBarrier();
    }}
    var logit = params.router_b + smem_dot[0];
    if (params.norm_feature_weight != 0.0) {{
        logit = logit + params.norm_feature_weight * log(rms + params.norm_eps);
    }}
    return sigmoid_stable(logit);
}}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {{
    let tid = lid.x;
    var n_active: u32 = 0u;
    for (var b: u32 = 0u; b < params.batch; b = b + 1u) {{
        let base = b * params.seq_len;
        if (params.use_threshold != 0u) {{
            for (var s: u32 = 0u; s < params.seq_len; s = s + 1u) {{
                let row = base + s;
                let do_score = !(params.has_parent_active != 0u && parent_active[row] == 0u);
                let p = score_row_parallel(row, tid, do_score);
                if (do_score && tid == 0u && p >= params.threshold) {{
                    out_rows[n_active] = row;
                    out_weights[n_active] = p;
                    n_active = n_active + 1u;
                }}
            }}
        }} else {{
            let seq = min(params.seq_len, MAX_SEQ_PICK);
            for (var s: u32 = 0u; s < seq; s = s + 1u) {{
                let row = base + s;
                let skip = (params.has_parent_active != 0u && parent_active[row] == 0u);
                if (tid == 0u) {{
                    smem_picked[s] = select(0u, 1u, skip);
                }}
                let p = score_row_parallel(row, tid, !skip);
                if (!skip && tid == 0u) {{
                    smem_scores[s] = p;
                }}
            }}
            workgroupBarrier();
            if (tid == 0u) {{
                for (var k_i: u32 = 0u; k_i < params.capacity; k_i = k_i + 1u) {{
                    var best_s: u32 = 0u;
                    var best_p: f32 = -1e38;
                    var found: bool = false;
                    for (var s: u32 = 0u; s < seq; s = s + 1u) {{
                        if (smem_picked[s] != 0u) {{
                            continue;
                        }}
                        let p = smem_scores[s];
                        if (!found || p > best_p) {{
                            best_p = p;
                            best_s = s;
                            found = true;
                        }}
                    }}
                    if (!found) {{
                        break;
                    }}
                    smem_picked[best_s] = 1u;
                    out_rows[n_active] = base + best_s;
                    out_weights[n_active] = best_p;
                    n_active = n_active + 1u;
                }}
            }}
            workgroupBarrier();
        }}
    }}
    if (tid == 0u) {{
        out_count[0] = n_active;
        out_count[1] = 1u;
        out_count[2] = 1u;
        out_count[3] = 0u;
    }}
}}
"
    )
}

pub(super) fn gather_rows_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r"{prelude}
struct RowMeta {{
    max_rows: u32,
    hidden: u32,
    _pad0: u32,
    _pad1: u32,
}}
@group(0) @binding(0) var<uniform> params: RowMeta;
@group(0) @binding(1) var<storage, read> src: array<{ty}>;
@group(0) @binding(2) var<storage, read> row_ids: array<u32>;
@group(0) @binding(3) var<storage, read> active_count: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<{ty}>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let idx = wid.y;
    let n = min(active_count[0], params.max_rows);
    if (idx >= n) {{
        return;
    }}
    let src_row = row_ids[idx];
    if (src_row >= params.max_rows) {{
        return;
    }}
    let sb = src_row * params.hidden;
    let db = idx * params.hidden;
    for (var c: u32 = lid.x; c < params.hidden; c = c + 256u) {{
        dst[db + c] = src[sb + c];
    }}
}}
"
    )
}

pub(super) fn scatter_add_weighted_rows_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r"{prelude}
struct RowMeta {{
    max_rows: u32,
    hidden: u32,
    scale: f32,
    _pad1: u32,
}}
@group(0) @binding(0) var<uniform> params: RowMeta;
@group(0) @binding(1) var<storage, read> src_delta: array<{ty}>;
@group(0) @binding(2) var<storage, read> row_ids: array<u32>;
@group(0) @binding(3) var<storage, read> row_weights: array<f32>;
@group(0) @binding(4) var<storage, read> active_count: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<{ty}>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let idx = wid.y;
    let n = min(active_count[0], params.max_rows);
    if (idx >= n) {{
        return;
    }}
    let dst_row = row_ids[idx];
    if (dst_row >= params.max_rows) {{
        return;
    }}
    let w = row_weights[idx] * params.scale;
    let sb = idx * params.hidden;
    let db = dst_row * params.hidden;
    for (var c: u32 = lid.x; c < params.hidden; c = c + 256u) {{
        dst[db + c] = {ty}(f32(dst[db + c]) + w * f32(src_delta[sb + c]));
    }}
}}
"
    )
}

pub(super) fn flash_decode_row_indexed_vec4_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r"{prelude}
struct FdRowMeta {{
    batch: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    max_rows: u32,
    head_masked: u32,
    shared_window_size: u32,
    shared_sink_tokens: u32,
    shared_has_window: u32,
    routed_window_size: u32,
    routed_sink_tokens: u32,
    routed_has_window: u32,
    num_shared_kv_heads: u32,
    scale: f32,
}}
@group(0) @binding(0) var<uniform> params: FdRowMeta;
@group(0) @binding(1) var<storage, read> q: array<vec4<{ty}>>;
@group(0) @binding(2) var<storage, read> k_cache: array<vec4<{ty}>>;
@group(0) @binding(3) var<storage, read> v_cache: array<vec4<{ty}>>;
@group(0) @binding(4) var<storage, read> head_weights: array<{ty}>;
@group(0) @binding(5) var<storage, read> row_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<vec4<{ty}>>;
@group(0) @binding(7) var<storage, read> active_count: array<u32>;

var<workgroup> smem_m: array<f32, 8>;
var<workgroup> smem_l: array<f32, 8>;
var<workgroup> smem_bad: array<u32, 8>;
var<workgroup> smem_o: array<array<vec4<f32>, 32>, 8>;

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let h = wid.x;
    let i = wid.z;
    let n_eff = min(active_count[0], params.max_rows);
    if (h >= params.n_q || i >= n_eff) {{
        return;
    }}
    let b = row_ids[i];
    let b_valid = b < params.batch;
    let safe_b = select(0u, b, b_valid);
    let tid = lid.x;
    let sg = lid.y;
    let d4 = params.d_head >> 2u;
    let lane_ok = tid < d4;
    let qo_base = (i * params.n_q + h) * d4;
    var hw: f32 = 1.0;
    if (params.head_masked != 0u) {{
        hw = f32(head_weights[i * params.n_q + h]);
    }}
    let is_masked_zero = (params.head_masked != 0u) && (hw == 0.0);
    let skip_kv = !b_valid || is_masked_zero;

    let safe_tid = min(tid, max(d4, 1u) - 1u);
    let n_rep = params.n_q / params.n_kv;
    let kv_h = h / n_rep;
    let use_routed = (params.head_masked != 0u)
        && (kv_h >= params.num_shared_kv_heads)
        && (params.routed_has_window != 0u);
    let has_win = select(params.shared_has_window, params.routed_has_window, use_routed);
    let win_sz = select(params.shared_window_size, params.routed_window_size, use_routed);
    let sink_tk = select(params.shared_sink_tokens, params.routed_sink_tokens, use_routed);
    let end_pos = params.kv_len;
    let sink_end = select(min(sink_tk, end_pos), end_pos, has_win == 0u);
    let win_start = select(max(end_pos - min(end_pos, win_sz), sink_end), end_pos, has_win == 0u);
    let raw_visible = sink_end + (end_pos - win_start);
    let total_visible = select(raw_visible, 0u, skip_kv);
    let kv_base = (safe_b * params.n_kv + kv_h) * params.kv_stride * d4;

    let qv = select(vec4<f32>(0.0), vec4<f32>(q[qo_base + safe_tid]), lane_ok && !skip_kv);
    var ov = vec4<f32>(0.0);
    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;
    var bad_score: bool = false;

    for (var vi: u32 = sg; vi < total_visible; vi = vi + 8u) {{
        let pos = select(win_start + (vi - sink_end), vi, vi < sink_end);
        let kv_row = kv_base + pos * d4;
        let kv = select(vec4<f32>(0.0), vec4<f32>(k_cache[kv_row + safe_tid]), lane_ok);
        let full_dot = subgroupAdd(dot(qv, kv));
        let score = full_dot * params.scale;
        let is_bad = !(score == score) || abs(score) > 3.4e38;
        if (is_bad) {{
            bad_score = true;
        }} else if (!bad_score) {{
            let is_first = l_i == 0.0;
            let m_new = select(max(m_i, score), score, is_first);
            let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
            let beta = select(exp(score - m_new), 1.0, score == m_new);
            m_i = m_new;
            l_i = l_i * alpha + beta;
            let vv = select(vec4<f32>(0.0), vec4<f32>(v_cache[kv_row + safe_tid]), lane_ok);
            ov = ov * alpha + vv * beta;
        }}
    }}

    if (tid == 0u) {{
        smem_m[sg] = m_i;
        smem_l[sg] = l_i;
        smem_bad[sg] = select(0u, 1u, bad_score);
    }}
    smem_o[sg][tid] = ov;
    workgroupBarrier();
    if (sg == 0u && b_valid) {{
        var any_bad: bool = false;
        var m_max: f32 = -3.402823466e38;
        var has_any: bool = false;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
            if (smem_bad[s] != 0u) {{
                any_bad = true;
            }}
            if (smem_l[s] > 0.0) {{
                let ms = smem_m[s];
                if (!has_any || ms > m_max) {{ m_max = ms; has_any = true; }}
            }}
        }}
        var l_total: f32 = 0.0;
        var o_total = vec4<f32>(0.0);
        if (has_any && !any_bad) {{
            for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
                let ls = smem_l[s];
                if (ls > 0.0) {{
                    let w = select(exp(smem_m[s] - m_max), 1.0, smem_m[s] == m_max);
                    l_total = l_total + w * ls;
                    o_total = o_total + smem_o[s][tid] * w;
                }}
            }}
        }}
        let scale_out = select(0.0, hw / l_total, !any_bad && !is_masked_zero && l_total > 0.0);
        if (lane_ok) {{
            out_buf[qo_base + tid] = vec4<{ty}>(o_total * scale_out);
        }}
    }}
}}
"
    )
}

pub(super) fn flash_decode_row_indexed_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r"{prelude}
struct FdRowMeta {{
    batch: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    max_rows: u32,
    head_masked: u32,
    shared_window_size: u32,
    shared_sink_tokens: u32,
    shared_has_window: u32,
    routed_window_size: u32,
    routed_sink_tokens: u32,
    routed_has_window: u32,
    num_shared_kv_heads: u32,
    scale: f32,
}}
@group(0) @binding(0) var<uniform> params: FdRowMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k_cache: array<{ty}>;
@group(0) @binding(3) var<storage, read> v_cache: array<{ty}>;
@group(0) @binding(4) var<storage, read> head_weights: array<{ty}>;
@group(0) @binding(5) var<storage, read> row_ids: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<{ty}>;
@group(0) @binding(7) var<storage, read> active_count: array<u32>;

var<workgroup> smem_dot: array<f32, 64>;

fn is_visible(ki: u32, kv_len: u32, has_win: u32, win: u32, sink: u32) -> bool {{
    if (has_win == 0u) {{
        return true;
    }}
    let sink_end = min(sink, kv_len);
    let win_start = max(select(0u, kv_len - win, kv_len > win), sink_end);
    return ki < sink_end || ki >= win_start;
}}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let h = wid.x;
    let i = wid.z;
    let n_eff = min(active_count[0], params.max_rows);
    if (h >= params.n_q || i >= n_eff) {{
        return;
    }}
    let b = row_ids[i];
    let b_valid = b < params.batch;
    let safe_b = select(0u, b, b_valid);
    let out_base = (i * params.n_q + h) * params.d_head;
    var hw: f32 = 1.0;
    if (params.head_masked != 0u) {{
        hw = f32(head_weights[i * params.n_q + h]);
    }}
    let is_masked_zero = (params.head_masked != 0u) && (hw == 0.0);
    let skip_kv = !b_valid || is_masked_zero;
    let n_rep = params.n_q / params.n_kv;
    let kv_h = h / n_rep;
    let use_routed = (params.head_masked != 0u)
        && (kv_h >= params.num_shared_kv_heads)
        && (params.routed_has_window != 0u);
    let has_win = select(params.shared_has_window, params.routed_has_window, use_routed);
    let win = select(params.shared_window_size, params.routed_window_size, use_routed);
    let sink = select(params.shared_sink_tokens, params.routed_sink_tokens, use_routed);
    let kv_base = (safe_b * params.n_kv + kv_h) * params.kv_stride * params.d_head;

    var q_vals: array<f32, 4>;
    var acc_vals: array<f32, 4>;
    for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
        let c = lid.x + t * 64u;
        q_vals[t] = select(0.0, f32(q[out_base + min(c, max(params.d_head, 1u) - 1u)]), c < params.d_head && !skip_kv);
        acc_vals[t] = 0.0;
    }}
    var has_any: bool = false;
    var bad_score: bool = false;
    var m_cur: f32 = 0.0;
    var l_cur: f32 = 0.0;
    for (var ki: u32 = 0u; ki < params.kv_len; ki = ki + 1u) {{
        if (!is_visible(ki, params.kv_len, has_win, win, sink)) {{
            continue;
        }}
        let k_off = kv_base + ki * params.d_head;
        var partial: f32 = 0.0;
        if (!skip_kv) {{
            for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
                let c = lid.x + t * 64u;
                if (c < params.d_head) {{
                    partial = fma(q_vals[t], f32(k_cache[k_off + c]), partial);
                }}
            }}
        }}
        smem_dot[lid.x] = partial;
        workgroupBarrier();
        if (lid.x < 32u) {{ smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + 32u]; }}
        workgroupBarrier();
        if (lid.x < 16u) {{ smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + 16u]; }}
        workgroupBarrier();
        if (lid.x < 8u) {{ smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + 8u]; }}
        workgroupBarrier();
        if (lid.x < 4u) {{ smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + 4u]; }}
        workgroupBarrier();
        if (lid.x < 2u) {{ smem_dot[lid.x] = smem_dot[lid.x] + smem_dot[lid.x + 2u]; }}
        workgroupBarrier();
        let s = (smem_dot[0] + smem_dot[1]) * params.scale;
        workgroupBarrier();
        if (!skip_kv) {{
            if (!(s == s) || abs(s) > 3.4e38) {{
                bad_score = true;
            }} else if (!bad_score) {{
                if (!has_any) {{
                    m_cur = s;
                    l_cur = 1.0;
                    for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
                        let c = lid.x + t * 64u;
                        if (c < params.d_head) {{
                            acc_vals[t] = f32(v_cache[k_off + c]);
                        }}
                    }}
                    has_any = true;
                }} else {{
                    let m_new = max(m_cur, s);
                    let alpha = exp(m_cur - m_new);
                    let p = exp(s - m_new);
                    l_cur = l_cur * alpha + p;
                    for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
                        let c = lid.x + t * 64u;
                        if (c < params.d_head) {{
                            acc_vals[t] = acc_vals[t] * alpha + p * f32(v_cache[k_off + c]);
                        }}
                    }}
                    m_cur = m_new;
                }}
            }}
        }}
    }}
    if (b_valid) {{
        let scale_out = select(0.0, hw / l_cur, has_any && !bad_score && !is_masked_zero && l_cur > 0.0);
        for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
            let c = lid.x + t * 64u;
            if (c < params.d_head) {{
                out_buf[out_base + c] = {ty}(acc_vals[t] * scale_out);
            }}
        }}
    }}
}}
"
    )
}
