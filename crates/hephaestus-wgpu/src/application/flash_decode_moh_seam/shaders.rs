use std::fmt::Write as _;

use hephaestus_core::{DialectScalar, Wgsl};

use crate::application::flash_decode_seam::FLASH_DECODE_SMEM_REDUCE;

const WGSL_MOH_FD_META: &str = r"struct MohFlashDecodeMeta {
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    seq_q: u32,
    shared_window_size: u32,
    shared_sink_tokens: u32,
    shared_has_window: u32,
    routed_window_size: u32,
    routed_sink_tokens: u32,
    routed_has_window: u32,
    num_shared_kv_heads: u32,
    num_splits: u32,
    split_len: u32,
    scale: f32,
    bidirectional_block: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
";
fn head_window_wgsl(end_pos_expr: &str) -> String {
    format!(
        r"    let is_shared = kv_head < params.num_shared_kv_heads;
    let use_win = select(params.routed_has_window, params.shared_has_window, is_shared);
    let win_sz = select(params.routed_window_size, params.shared_window_size, is_shared);
    let sink_tk = select(params.routed_sink_tokens, params.shared_sink_tokens, is_shared);
    let end_pos = {end_pos_expr};
    let sink_end = select(min(sink_tk, end_pos), end_pos, use_win == 0u);
    let win_start = select(max(end_pos - min(end_pos, win_sz), sink_end), end_pos, use_win == 0u);
    let total_visible = sink_end + (end_pos - win_start);"
    )
}

pub(super) fn moh_fd_single_vec4_shader<T: DialectScalar<Wgsl>>(is_split: bool) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let win_calc = head_window_wgsl("params.kv_len");
    let (out_decl_s, early_zero_s, write_out_s) = if is_split {
        (
            "@group(0) @binding(4) var<storage, read_write> partials: array<f32>;".to_owned(),
            r"        if (tid == 0u && sg == 0u) {
            let split_slot = ((b * params.n_q + q_head) * params.num_splits) + split_id;
            let p_base = split_slot * (params.d_head + 2u);
            partials[p_base] = -3.402823466e38;
            partials[p_base + 1u] = 0.0;
        }
        return;"
                .to_owned(),
            r"        let split_slot = ((b * params.n_q + q_head) * params.num_splits) + split_id;
        let p_base = split_slot * (params.d_head + 2u);
        if (tid == 0u) {
            partials[p_base] = m_max;
            partials[p_base + 1u] = l_total;
        }
        if (lane_ok) {
            let scaled = o_total * hw;
            let o_dst = p_base + 2u + tid * 4u;
            partials[o_dst] = scaled.x;
            partials[o_dst + 1u] = scaled.y;
            partials[o_dst + 2u] = scaled.z;
            partials[o_dst + 3u] = scaled.w;
        }"
            .to_owned(),
        )
    } else {
        (
            format!("@group(0) @binding(4) var<storage, read_write> out: array<vec4<{ty}>>;"),
            format!(
                r"        if (sg == 0u && lane_ok) {{
            out[qo_base + tid] = vec4<{ty}>(0.0);
        }}
        return;"
            ),
            format!(
                r"        let scale_out = select(hw / l_total, 0.0, l_total == 0.0);
        if (lane_ok) {{
            out[qo_base + tid] = vec4<{ty}>(o_total * scale_out);
        }}"
            ),
        )
    };

    format!(
        r#"{prelude}{WGSL_MOH_FD_META}
@group(0) @binding(0) var<uniform> params: MohFlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<vec4<{ty}>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<{ty}>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<{ty}>>;
{out_decl_s}
@group(0) @binding(5) var<storage, read> head_weights: array<{ty}>;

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
    let qo_base = (b * params.n_q + q_head) * d4;

    let hw = f32(head_weights[b * params.n_q + q_head]);
    if (hw == 0.0) {{
{early_zero_s}
    }}

    let safe_tid = min(tid, d4 - 1u);
    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * d4;
{win_calc}
    let split_start = split_id * params.split_len;
    let split_end = min(split_start + params.split_len, total_visible);

    let qv = select(vec4<f32>(0.0), vec4<f32>(q[qo_base + safe_tid]), lane_ok);
    var ov = vec4<f32>(0.0);
    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;

    for (var vi: u32 = split_start + sg; vi < split_end; vi = vi + 8u) {{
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

    if (tid == 0u) {{ smem_m[sg] = m_i; smem_l[sg] = l_i; }}
    smem_o[sg][tid] = ov;
    workgroupBarrier();
    if (sg == 0u) {{
        var m_max: f32 = -3.402823466e38;
        var has_any: bool = false;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
            if (smem_l[s] > 0.0) {{
                let ms = smem_m[s];
                if (!has_any || ms > m_max) {{ m_max = ms; has_any = true; }}
            }}
        }}
        var l_total: f32 = 0.0;
        var o_total = vec4<f32>(0.0);
        if (has_any) {{
            for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
                let ls = smem_l[s];
                if (ls > 0.0) {{
                    let w = select(exp(smem_m[s] - m_max), 1.0, smem_m[s] == m_max);
                    l_total = l_total + w * ls;
                    o_total = o_total + smem_o[s][tid] * w;
                }}
            }}
        }}
{write_out_s}
    }}
}}
"#
    )
}

fn scalar_decls(d_cap: usize, read_q: bool) -> (String, String, String, String, String) {
    let mut q_d = String::new();
    let mut qk = String::new();
    let mut va = String::new();
    let mut wz = String::new();
    let mut wo = String::new();
    for j in 0..d_cap {
        let off = j * 32;
        if read_q {
            let _ = write!(
                q_d,
                "    var q{j}: f32 = select(0.0, f32(q[qo_base + tid + {off}u]), tid + {off}u < params.d_head);\n    var o{j}: f32 = 0.0;\n"
            );
        }
        let _ = writeln!(
            qk,
            "        if (tid + {off}u < params.d_head) {{ partial_qk = fma(q{j}, f32(k[kv_row + tid + {off}u]), partial_qk); }}"
        );
        let _ = writeln!(
            va,
            "        if (tid + {off}u < params.d_head) {{ o{j} = fma(beta, f32(v[kv_row + tid + {off}u]), o{j} * alpha); }}"
        );
        let _ = writeln!(
            wz,
            "        if (tid + {off}u < params.d_head) {{ out[qo_base + tid + {off}u] = T_TOK(0.0); }}"
        );
        let _ = writeln!(
            wo,
            "    if (tid + {off}u < params.d_head) {{ out[qo_base + tid + {off}u] = T_TOK(o{j} * scale_out); }}"
        );
    }
    (q_d, qk, va, wz, wo)
}

pub(super) fn moh_fd_single_scalar_shader<T: DialectScalar<Wgsl>>(
    d_cap: usize,
    is_split: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let win_calc = head_window_wgsl("params.kv_len");
    let (q_d, qk, va, wz_raw, wo_raw) = scalar_decls(d_cap, true);
    let wz = wz_raw.replace("T_TOK", ty);
    let wo = wo_raw.replace("T_TOK", ty);
    let (out_decl, early_zero, write_out) = if is_split {
        let mut wp = String::from(
            "    let split_slot = ((b * params.n_q + q_head) * params.num_splits) + split_id;\n\
             \x20   let p_base = split_slot * (params.d_head + 2u);\n\
             \x20   if (tid == 0u) { partials[p_base] = m_i; partials[p_base + 1u] = l_i; }\n",
        );
        for j in 0..d_cap {
            let off = j * 32;
            let _ = writeln!(
                wp,
                "    if (tid + {off}u < params.d_head) {{ partials[p_base + 2u + tid + {off}u] = o{j} * hw; }}"
            );
        }
        (
            "@group(0) @binding(4) var<storage, read_write> partials: array<f32>;".to_owned(),
            r"        if (tid == 0u) {
            let split_slot = ((b * params.n_q + q_head) * params.num_splits) + split_id;
            let p_base = split_slot * (params.d_head + 2u);
            partials[p_base] = -3.402823466e38;
            partials[p_base + 1u] = 0.0;
        }
        return;"
                .to_owned(),
            wp,
        )
    } else {
        (
            format!("@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;"),
            format!("{wz}        return;"),
            format!("    let scale_out = select(hw / l_i, 0.0, l_i == 0.0);\n{wo}"),
        )
    };
    format!(
        r#"{prelude}{WGSL_MOH_FD_META}
@group(0) @binding(0) var<uniform> params: MohFlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k: array<{ty}>;
@group(0) @binding(3) var<storage, read> v: array<{ty}>;
{out_decl}
@group(0) @binding(5) var<storage, read> head_weights: array<{ty}>;

var<workgroup> smem: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let split_id = wid.x;
    let q_head = wid.y;
    let b = wid.z;
    let tid = lid.x;
    let qo_base = (b * params.n_q + q_head) * params.d_head;

    let hw = f32(head_weights[b * params.n_q + q_head]);
    if (hw == 0.0) {{
{early_zero}
    }}

    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * params.d_head;
{win_calc}
    let split_start = split_id * params.split_len;
    let split_end = min(split_start + params.split_len, total_visible);
{q_d}
    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;
    for (var vi: u32 = split_start; vi < split_end; vi = vi + 1u) {{
        let pos = select(win_start + (vi - sink_end), vi, vi < sink_end);
        let kv_row = kv_base + pos * params.d_head;
        var partial_qk: f32 = 0.0;
{qk}{FLASH_DECODE_SMEM_REDUCE}
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
{va}    }}
{write_out}
}}
"#
    )
}

pub(super) fn moh_fd_mq_vec4_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let win_calc = head_window_wgsl(
        "select(params.kv_len - params.seq_q + 1u + qi, params.kv_len, params.bidirectional_block != 0u)",
    );
    format!(
        r#"{prelude}{WGSL_MOH_FD_META}
@group(0) @binding(0) var<uniform> params: MohFlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<vec4<{ty}>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<{ty}>>;
@group(0) @binding(3) var<storage, read> v: array<vec4<{ty}>>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<{ty}>>;
@group(0) @binding(5) var<storage, read> head_weights: array<{ty}>;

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
    let qo_base = ((b * params.n_q + q_head) * params.seq_q + qi) * d4;

    let hw = f32(head_weights[(b * params.seq_q + qi) * params.n_q + q_head]);
    if (hw == 0.0) {{
        if (sg == 0u && lane_ok) {{ out[qo_base + tid] = vec4<{ty}>(0.0); }}
        return;
    }}

    let safe_tid = min(tid, d4 - 1u);
    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * d4;
{win_calc}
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

    if (tid == 0u) {{ smem_m[sg] = m_i; smem_l[sg] = l_i; }}
    smem_o[sg][tid] = ov;
    workgroupBarrier();
    if (sg == 0u) {{
        var m_max: f32 = -3.402823466e38;
        var has_any: bool = false;
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
            if (smem_l[s] > 0.0) {{
                let ms = smem_m[s];
                if (!has_any || ms > m_max) {{ m_max = ms; has_any = true; }}
            }}
        }}
        var l_total: f32 = 0.0;
        var o_total = vec4<f32>(0.0);
        if (has_any) {{
            for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
                let ls = smem_l[s];
                if (ls > 0.0) {{
                    let w = select(exp(smem_m[s] - m_max), 1.0, smem_m[s] == m_max);
                    l_total = l_total + w * ls;
                    o_total = o_total + smem_o[s][tid] * w;
                }}
            }}
        }}
        let scale_out = select(hw / l_total, 0.0, l_total == 0.0);
        if (lane_ok) {{ out[qo_base + tid] = vec4<{ty}>(o_total * scale_out); }}
    }}
}}
"#
    )
}

pub(super) fn moh_fd_mq_scalar_shader<T: DialectScalar<Wgsl>>(d_cap: usize) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let win_calc = head_window_wgsl(
        "select(params.kv_len - params.seq_q + 1u + qi, params.kv_len, params.bidirectional_block != 0u)",
    );
    let (q_d, qk, va, wz_raw, wo_raw) = scalar_decls(d_cap, true);
    let wz = wz_raw.replace("T_TOK", ty);
    let wo = wo_raw.replace("T_TOK", ty);
    format!(
        r#"{prelude}{WGSL_MOH_FD_META}
@group(0) @binding(0) var<uniform> params: MohFlashDecodeMeta;
@group(0) @binding(1) var<storage, read> q: array<{ty}>;
@group(0) @binding(2) var<storage, read> k: array<{ty}>;
@group(0) @binding(3) var<storage, read> v: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;
@group(0) @binding(5) var<storage, read> head_weights: array<{ty}>;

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
    let qo_base = ((b * params.n_q + q_head) * params.seq_q + qi) * params.d_head;

    let hw = f32(head_weights[(b * params.seq_q + qi) * params.n_q + q_head]);
    if (hw == 0.0) {{
{wz}        return;
    }}

    let n_rep = params.n_q / params.n_kv;
    let kv_head = q_head / n_rep;
    let kv_base = (b * params.n_kv + kv_head) * params.kv_stride * params.d_head;
{win_calc}
{q_d}
    var m_i: f32 = -3.402823466e38;
    var l_i: f32 = 0.0;
    for (var vi: u32 = 0u; vi < total_visible; vi = vi + 1u) {{
        let pos = select(win_start + (vi - sink_end), vi, vi < sink_end);
        let kv_row = kv_base + pos * params.d_head;
        var partial_qk: f32 = 0.0;
{qk}{FLASH_DECODE_SMEM_REDUCE}
        let score = full_dot * params.scale;
        let is_first = l_i == 0.0;
        let m_new = select(max(m_i, score), score, is_first);
        let alpha = select(select(exp(m_i - m_new), 1.0, m_i == m_new), 0.0, is_first);
        let beta = select(exp(score - m_new), 1.0, score == m_new);
        m_i = m_new;
        l_i = l_i * alpha + beta;
{va}    }}
    let scale_out = select(hw / l_i, 0.0, l_i == 0.0);
{wo}}}
"#
    )
}
