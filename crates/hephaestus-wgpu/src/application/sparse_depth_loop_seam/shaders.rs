//! WGSL shaders for zero-D2H SparseMoL halting, SparseMoD token routing,
//! indirect grid generation, row gather/scatter-add, and row-indexed Flash-Decode.

use hephaestus_core::{DialectScalar, Wgsl};

pub(super) fn write_indirect_grid_shader() -> String {
    r"
struct GridMeta {
    wx: u32,
    wz: u32,
    max_rows: u32,
    slot_idx: u32,
    y_is_active: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<uniform> params: GridMeta;
@group(0) @binding(1) var<storage, read> active_count: array<u32>;
@group(0) @binding(2) var<storage, read_write> indirect_out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    let n = min(active_count[0], params.max_rows);
    let base = params.slot_idx * 4u;
    if (n == 0u) {
        indirect_out[base] = 0u;
        indirect_out[base + 1u] = 0u;
        indirect_out[base + 2u] = 0u;
        indirect_out[base + 3u] = 0u;
    } else if (params.y_is_active != 0u) {
        indirect_out[base] = params.wx;
        indirect_out[base + 1u] = n;
        indirect_out[base + 2u] = params.wz;
        indirect_out[base + 3u] = 0u;
    } else {
        // Flash-Decode row-indexed: [n_q, 1, n_active].
        indirect_out[base] = params.wx;
        indirect_out[base + 1u] = 1u;
        indirect_out[base + 2u] = n;
        indirect_out[base + 3u] = 0u;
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

fn sigmoid_stable(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return 1.0 / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return e / (1.0 + e);
}}

@compute @workgroup_size(1)
fn main() {{
    var n_active: u32 = 0u;
    let h_dim = params.hidden;
    let inv_h = 1.0 / f32(h_dim);
    for (var row: u32 = 0u; row < params.rows; row = row + 1u) {{
        let rbase = row * h_dim;
        var w_r: f32 = 0.0;
        if (params.is_last_loop != 0u) {{
            if (active_mask[row] != 0u || params.is_first_accum != 0u) {{
                w_r = remain[row];
                remain[row] = 0.0;
                active_mask[row] = 0u;
            }}
        }} else if (params.hard_exit != 0u && active_mask[row] == 0u && params.is_first_accum == 0u) {{
            w_r = 0.0;
        }} else {{
            var sq_sum: f32 = 0.0;
            for (var c: u32 = 0u; c < h_dim; c = c + 1u) {{
                let v = f32(h_in[rbase + c]);
                sq_sum = sq_sum + v * v;
            }}
            let rms = sqrt(sq_sum * inv_h + params.norm_eps);
            let inv_rms = select(0.0, 1.0 / rms, rms > 0.0);
            var logit = params.gate_b;
            for (var c: u32 = 0u; c < h_dim; c = c + 1u) {{
                let xv = f32(h_in[rbase + c]);
                var nv = xv;
                if (params.has_pre_norm != 0u) {{
                    nv = xv * inv_rms * f32(pre_norm_w[c]);
                }}
                logit = logit + nv * gate_w[c];
            }}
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

        if (params.is_first_accum != 0u) {{
            for (var c: u32 = 0u; c < h_dim; c = c + 1u) {{
                mol_weighted[rbase + c] = {ty}(w_r * f32(h_in[rbase + c]));
            }}
        }} else if (w_r != 0.0) {{
            for (var c: u32 = 0u; c < h_dim; c = c + 1u) {{
                mol_weighted[rbase + c] = {ty}(f32(mol_weighted[rbase + c]) + w_r * f32(h_in[rbase + c]));
            }}
        }}

        if (active_mask[row] != 0u) {{
            out_active_rows[n_active] = row;
            n_active = n_active + 1u;
        }}
    }}
    out_active_count[0] = n_active;
    out_active_count[1] = 1u;
    out_active_count[2] = 1u;
    out_active_count[3] = 0u;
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
var<private> picked_flags: array<u32, 512>;

fn sigmoid_stable(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return 1.0 / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return e / (1.0 + e);
}}

fn score_row(row: u32) -> f32 {{
    let h_dim = params.hidden;
    let rbase = row * h_dim;
    var sq_sum: f32 = 0.0;
    for (var c: u32 = 0u; c < h_dim; c = c + 1u) {{
        let v = f32(x_in[rbase + c]);
        sq_sum = sq_sum + v * v;
    }}
    let rms = sqrt(sq_sum / f32(h_dim) + params.norm_eps);
    let inv_rms = select(0.0, 1.0 / rms, rms > 0.0);
    var logit = params.router_b;
    for (var c: u32 = 0u; c < h_dim; c = c + 1u) {{
        let xv = f32(x_in[rbase + c]);
        var nv = xv;
        if (params.has_pre_norm != 0u) {{
            nv = xv * inv_rms * f32(pre_norm_w[c]);
        }}
        logit = logit + nv * router_w[c];
    }}
    if (params.norm_feature_weight != 0.0) {{
        logit = logit + params.norm_feature_weight * log(rms + params.norm_eps);
    }}
    return sigmoid_stable(logit);
}}

@compute @workgroup_size(1)
fn main() {{
    var n_active: u32 = 0u;
    for (var b: u32 = 0u; b < params.batch; b = b + 1u) {{
        let base = b * params.seq_len;
        if (params.use_threshold != 0u) {{
            for (var s: u32 = 0u; s < params.seq_len; s = s + 1u) {{
                let row = base + s;
                if (params.has_parent_active != 0u && parent_active[row] == 0u) {{
                    continue;
                }}
                let p = score_row(row);
                if (p >= params.threshold) {{
                    out_rows[n_active] = row;
                    out_weights[n_active] = p;
                    n_active = n_active + 1u;
                }}
            }}
        }} else {{
            let seq = min(params.seq_len, MAX_SEQ_PICK);
            for (var s: u32 = 0u; s < seq; s = s + 1u) {{
                picked_flags[s] = 0u;
            }}
            for (var k_i: u32 = 0u; k_i < params.capacity; k_i = k_i + 1u) {{
                var best_s: u32 = 0u;
                var best_p: f32 = -1e38;
                var found: bool = false;
                for (var s: u32 = 0u; s < seq; s = s + 1u) {{
                    if (picked_flags[s] != 0u) {{
                        continue;
                    }}
                    let row = base + s;
                    if (params.has_parent_active != 0u && parent_active[row] == 0u) {{
                        continue;
                    }}
                    let p = score_row(row);
                    if (!found || p > best_p) {{
                        best_p = p;
                        best_s = s;
                        found = true;
                    }}
                }}
                if (!found) {{
                    break;
                }}
                picked_flags[best_s] = 1u;
                out_rows[n_active] = base + best_s;
                out_weights[n_active] = best_p;
                n_active = n_active + 1u;
            }}
        }}
    }}
    out_count[0] = n_active;
    out_count[1] = 1u;
    out_count[2] = 1u;
    out_count[3] = 0u;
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
    _pad0: u32,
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
    let w = row_weights[idx];
    let sb = idx * params.hidden;
    let db = dst_row * params.hidden;
    for (var c: u32 = lid.x; c < params.hidden; c = c + 256u) {{
        dst[db + c] = {ty}(f32(dst[db + c]) + w * f32(src_delta[sb + c]));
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
    if (h >= params.n_q || i >= params.max_rows) {{
        return;
    }}
    let b = row_ids[i];
    if (b >= params.batch) {{
        return;
    }}
    let out_base = (i * params.n_q + h) * params.d_head;
    if (params.head_masked != 0u) {{
        let hw = f32(head_weights[i * params.n_q + h]);
        if (hw == 0.0) {{
            for (var c: u32 = lid.x; c < params.d_head; c = c + 64u) {{
                out_buf[out_base + c] = {ty}(0.0);
            }}
            return;
        }}
    }}
    let n_rep = params.n_q / params.n_kv;
    let kv_h = h / n_rep;
    let use_routed = (params.head_masked != 0u)
        && (kv_h >= params.num_shared_kv_heads)
        && (params.routed_has_window != 0u);
    let has_win = select(params.shared_has_window, params.routed_has_window, use_routed);
    let win = select(params.shared_window_size, params.routed_window_size, use_routed);
    let sink = select(params.shared_sink_tokens, params.routed_sink_tokens, use_routed);
    let kv_base = (b * params.n_kv + kv_h) * params.kv_stride * params.d_head;

    // Each thread computes output dimensions `c = lid.x, lid.x + 64, ...` using exact online softmax.
    var acc_vals: array<f32, 4>;
    for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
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
        var dot: f32 = 0.0;
        for (var d: u32 = 0u; d < params.d_head; d = d + 1u) {{
            dot = dot + f32(q[out_base + d]) * f32(k_cache[k_off + d]);
        }}
        let s = dot * params.scale;
        if (!(s == s) || abs(s) > 3.4e38) {{
            bad_score = true;
            break;
        }}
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
    let inv_l = select(0.0, 1.0 / l_cur, has_any && !bad_score && l_cur > 0.0);
    for (var t: u32 = 0u; t < 4u; t = t + 1u) {{
        let c = lid.x + t * 64u;
        if (c < params.d_head) {{
            out_buf[out_base + c] = {ty}(acc_vals[t] * inv_l);
        }}
    }}
}}
"
    )
}
