use std::fmt::Write as _;

use hephaestus_core::{DialectScalar, Wgsl};

fn quant_chunk_dot_fn(is_q8: bool, is_f16: bool) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<u32>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let (load_fn, dot_body) = if is_q8 {
        let load = if is_f16 {
            r"let a_raw = a[a_row_base + chunk * 2u + hi];
            let a_lo = vec4<f32>(unpack2x16float(a_raw.x), unpack2x16float(a_raw.y));
            let a_hi = vec4<f32>(unpack2x16float(a_raw.z), unpack2x16float(a_raw.w));"
        } else {
            r"let a_lo = a[a_row_base + chunk * 4u + hi * 2u];
            let a_hi = a[a_row_base + chunk * 4u + hi * 2u + 1u];"
        };
        let body = format!(
            r"fn dot_chunk_q(a_row_base: u32, chunk: u32, qw: vec4<u32>, sb: vec2<f32>) -> f32 {{
    var dv: f32 = 0.0;
    var sv: vec4<f32> = vec4<f32>(0.0);
    for (var hi: u32 = 0u; hi < 2u; hi = hi + 1u) {{
        {load}
        let w_lo = select(qw.z, qw.x, hi == 0u);
        let w_hi = select(qw.w, qw.y, hi == 0u);
        let ql = vec4<f32>((vec4<u32>(w_lo) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));
        let qh = vec4<f32>((vec4<u32>(w_hi) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));
        dv = dv + dot(a_lo, ql) + dot(a_hi, qh);
        sv = sv + a_lo + a_hi;
    }}
    let s = sv.x + sv.y + sv.z + sv.w;
    return fma(dv, sb.x, s * sb.y);
}}"
        );
        (a_binding, body)
    } else {
        let load = if is_f16 {
            r"let a_raw = a[a_row_base + chunk * 4u + wi];
            let a_lo = vec4<f32>(unpack2x16float(a_raw.x), unpack2x16float(a_raw.y));
            let a_hi = vec4<f32>(unpack2x16float(a_raw.z), unpack2x16float(a_raw.w));"
        } else {
            r"let a_lo = a[a_row_base + chunk * 8u + wi * 2u];
            let a_hi = a[a_row_base + chunk * 8u + wi * 2u + 1u];"
        };
        let body = format!(
            r"fn dot_chunk_q(a_row_base: u32, chunk: u32, qw: vec4<u32>, sb: vec2<f32>) -> f32 {{
    var dv: f32 = 0.0;
    var sv: vec4<f32> = vec4<f32>(0.0);
    for (var wi: u32 = 0u; wi < 4u; wi = wi + 1u) {{
        {load}
        var word: u32 = qw.x;
        if (wi == 1u) {{ word = qw.y; }} else if (wi == 2u) {{ word = qw.z; }} else if (wi == 3u) {{ word = qw.w; }}
        let wv = vec4<u32>(word);
        let ql = vec4<f32>((wv >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));
        let qh = vec4<f32>((wv >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));
        dv = dv + dot(a_lo, ql) + dot(a_hi, qh);
        sv = sv + a_lo + a_hi;
    }}
    let s = sv.x + sv.y + sv.z + sv.w;
    return fma(dv, sb.x, s * sb.y);
}}"
        );
        (a_binding, body)
    };
    format!("{load_fn}\n{dot_body}")
}

fn smem_helper(
    use_subgroups: bool,
    fixed_32_sg: bool,
) -> (&'static str, &'static str, &'static str) {
    if use_subgroups && fixed_32_sg {
        ("", "", "subgroupAdd")
    } else if use_subgroups {
        (
            "var<workgroup> smem_q: array<array<f32, 32>, 4>;\n\
             fn sg_or_wg_sum(v: f32, tid: u32, lane_col: u32, sg_size: u32) -> f32 {\n\
             \x20   let s = subgroupAdd(v);\n\
             \x20   if (sg_size == 32u) { return s; }\n\
             \x20   smem_q[lane_col][tid] = v; workgroupBarrier();\n\
             \x20   if (tid < 16u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 16u]; } workgroupBarrier();\n\
             \x20   if (tid < 8u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 8u]; } workgroupBarrier();\n\
             \x20   if (tid < 4u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 4u]; } workgroupBarrier();\n\
             \x20   if (tid < 2u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 2u]; } workgroupBarrier();\n\
             \x20   let r = smem_q[lane_col][0] + smem_q[lane_col][1]; workgroupBarrier();\n\
             \x20   return r;\n\
             }\n",
            "\n    @builtin(subgroup_size) sg_size: u32,",
            "sg_or_wg_sum",
        )
    } else {
        (
            "var<workgroup> smem_q: array<array<f32, 32>, 4>;\n\
             fn wg_sum(v: f32, tid: u32, lane_col: u32) -> f32 {\n\
             \x20   smem_q[lane_col][tid] = v; workgroupBarrier();\n\
             \x20   if (tid < 16u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 16u]; } workgroupBarrier();\n\
             \x20   if (tid < 8u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 8u]; } workgroupBarrier();\n\
             \x20   if (tid < 4u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 4u]; } workgroupBarrier();\n\
             \x20   if (tid < 2u) { smem_q[lane_col][tid] = smem_q[lane_col][tid] + smem_q[lane_col][tid + 2u]; } workgroupBarrier();\n\
             \x20   let r = smem_q[lane_col][0] + smem_q[lane_col][1]; workgroupBarrier();\n\
             \x20   return r;\n\
             }\n",
            "",
            "wg_sum",
        )
    }
}

fn reduce_expr(red_fn: &str, var: &str) -> String {
    match red_fn {
        "subgroupAdd" => format!("subgroupAdd({var})"),
        "sg_or_wg_sum" => format!("sg_or_wg_sum({var}, tid, lane_col, sg_size)"),
        _ => format!("wg_sum({var}, tid, lane_col)"),
    }
}

const WGSL_META: &str = r"struct MoeQuantMeta {
    m: u32,
    n: u32,
    k: u32,
    num_experts: u32,
    top_k: u32,
    accumulate: u32,
    n_heads: u32,
    d_head: u32,
}
";

#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn moe_gate_up_swiglu_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let chunk_shift = if is_q8 { 4 } else { 5 };
    let sb_shift = if is_q8 { 2 } else { 1 };
    let k_a_stride = if is_f16 {
        "params.k >> 3u"
    } else {
        "params.k >> 2u"
    };
    let dot_helpers = quant_chunk_dot_fn(is_q8, is_f16);
    let (smem_decl, sg_builtin, red_fn) = smem_helper(use_subgroups, fixed_32_sg);
    let red_g = reduce_expr(red_fn, "acc_g");
    let red_u = reduce_expr(red_fn, "acc_u");
    let (extra_bindings, m_eff_expr) = if has_active_count {
        (
            format!(
                "@group(0) @binding(7) var<storage, read> active_count: array<u32>;\n\
                 @group(0) @binding(8) var<storage, read_write> out: array<{ty}>;"
            ),
            "min(active_count[0], params.m)",
        )
    } else {
        (
            format!("@group(0) @binding(7) var<storage, read_write> out: array<{ty}>;"),
            "params.m",
        )
    };
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> gate_q: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> gate_sb: array<u32>;
@group(0) @binding(5) var<storage, read> up_q: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> up_sb: array<u32>;
{extra_bindings}
{smem_decl}
@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let m_eff = {m_eff_expr};
    let wg_col_base = wid.x * 4u;
    let row = wid.y;
    let k_slot = wid.z;
    if (wg_col_base >= params.n || row >= m_eff || k_slot >= params.top_k) {{
        return;
    }}
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wg_col_base + lane_col;
    let in_bounds = col < params.n;
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
    let a_row_base = row * ({k_a_stride});
    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    if (in_bounds) {{
        let e = min(expert_indices[row * params.top_k + k_slot], params.num_experts - 1u);
        let q_row = (e * params.n + col) * k_chunks;
        let sb_row = (e * params.n + col) * groups_per_row;
        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
            let sb_i = sb_row + (chunk >> {sb_shift}u);
            acc_g = acc_g + dot_chunk_q(a_row_base, chunk, gate_q[q_row + chunk], unpack2x16float(gate_sb[sb_i]));
            acc_u = acc_u + dot_chunk_q(a_row_base, chunk, up_q[q_row + chunk], unpack2x16float(up_sb[sb_i]));
        }}
    }}
    let sum_g = {red_g};
    let sum_u = {red_u};
    if (tid == 0u && in_bounds) {{
        let silu_g = select(sum_g / (1.0 + exp(clamp(-sum_g, -88.0, 88.0))), 0.0, sum_g < -80.0);
        out[(row * params.top_k + k_slot) * params.n + col] = {ty}(silu_g * sum_u);
    }}
}}
"#
    )
}

/// Expert-grouped dynamic-skip MoE Gate+Up+SwiGLU for `2 <= m <= 8, num_experts <= 32, m*top_k <= 64`.
/// Grid: `(ceil(n / 4), num_experts, 1)`. Loads each active expert's weights at most once per
/// 4 matched `(row, k_slot)` pairs and skips unused experts with zero weight DRAM reads.
#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn moe_gate_up_swiglu_grouped_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let chunk_shift = if is_q8 { 4 } else { 5 };
    let sb_shift = if is_q8 { 2 } else { 1 };
    let k_a_stride = if is_f16 {
        "params.k >> 3u"
    } else {
        "params.k >> 2u"
    };
    let dot_helpers = quant_chunk_dot_fn(is_q8, is_f16);
    let (smem_decl, sg_builtin, red_fn) = smem_helper(use_subgroups, fixed_32_sg);
    let (extra_bindings, m_eff_expr) = if has_active_count {
        (
            format!(
                "@group(0) @binding(7) var<storage, read> active_count: array<u32>;\n\
                 @group(0) @binding(8) var<storage, read_write> out: array<{ty}>;"
            ),
            "min(active_count[0], params.m)",
        )
    } else {
        (
            format!("@group(0) @binding(7) var<storage, read_write> out: array<{ty}>;"),
            "params.m",
        )
    };
    let mut reduce_and_store = String::new();
    for p in 0..4u32 {
        let rg = reduce_expr(red_fn, &format!("acc_g_{p}"));
        let ru = reduce_expr(red_fn, &format!("acc_u_{p}"));
        let _ = write!(
            reduce_and_store,
            "        let sg_{p} = {rg};\n\
             \x20       let su_{p} = {ru};\n\
             \x20       if (tid == 0u && in_bounds && (base_p + {p}u) < mc) {{\n\
             \x20           let silu_g = select(sg_{p} / (1.0 + exp(clamp(-sg_{p}, -88.0, 88.0))), 0.0, sg_{p} < -80.0);\n\
             \x20           out[idx_{p} * params.n + col] = {ty}(silu_g * su_{p});\n\
             \x20       }}\n"
        );
    }
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> gate_q: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> gate_sb: array<u32>;
@group(0) @binding(5) var<storage, read> up_q: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> up_sb: array<u32>;
{extra_bindings}
{smem_decl}
var<workgroup> wg_match_count: u32;
var<workgroup> wg_match_idx: array<u32, 64>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let m_eff = {m_eff_expr};
    let wg_col_base = wid.x * 4u;
    let e = wid.y;
    if (wg_col_base >= params.n || e >= params.num_experts) {{
        return;
    }}
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wg_col_base + lane_col;
    let in_bounds = col < params.n;
    if (tid == 0u && lane_col == 0u) {{
        var c: u32 = 0u;
        let total_slots = m_eff * params.top_k;
        for (var idx_pos: u32 = 0u; idx_pos < total_slots; idx_pos = idx_pos + 1u) {{
            let ee = min(expert_indices[idx_pos], params.num_experts - 1u);
            if (ee == e) {{
                wg_match_idx[c] = idx_pos;
                c = c + 1u;
            }}
        }}
        wg_match_count = c;
    }}
    let mc = workgroupUniformLoad(&wg_match_count);
    if (mc == 0u) {{
        return;
    }}
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
    let a_stride = {k_a_stride};
    let q_row = (e * params.n + min(col, params.n - 1u)) * k_chunks;
    let sb_row = (e * params.n + min(col, params.n - 1u)) * groups_per_row;
    for (var base_p: u32 = 0u; base_p < mc; base_p = base_p + 4u) {{
        let idx_0 = wg_match_idx[base_p];
        let idx_1 = select(idx_0, wg_match_idx[min(base_p + 1u, mc - 1u)], (base_p + 1u) < mc);
        let idx_2 = select(idx_0, wg_match_idx[min(base_p + 2u, mc - 1u)], (base_p + 2u) < mc);
        let idx_3 = select(idx_0, wg_match_idx[min(base_p + 3u, mc - 1u)], (base_p + 3u) < mc);
        let ar_0 = (idx_0 / params.top_k) * a_stride;
        let ar_1 = (idx_1 / params.top_k) * a_stride;
        let ar_2 = (idx_2 / params.top_k) * a_stride;
        let ar_3 = (idx_3 / params.top_k) * a_stride;
        var acc_g_0: f32 = 0.0; var acc_u_0: f32 = 0.0;
        var acc_g_1: f32 = 0.0; var acc_u_1: f32 = 0.0;
        var acc_g_2: f32 = 0.0; var acc_u_2: f32 = 0.0;
        var acc_g_3: f32 = 0.0; var acc_u_3: f32 = 0.0;
        if (in_bounds) {{
            for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
                let sb_i = sb_row + (chunk >> {sb_shift}u);
                let gq = gate_q[q_row + chunk];
                let gsb = unpack2x16float(gate_sb[sb_i]);
                let uq = up_q[q_row + chunk];
                let usb = unpack2x16float(up_sb[sb_i]);
                acc_g_0 = acc_g_0 + dot_chunk_q(ar_0, chunk, gq, gsb);
                acc_u_0 = acc_u_0 + dot_chunk_q(ar_0, chunk, uq, usb);
                if ((base_p + 1u) < mc) {{
                    acc_g_1 = acc_g_1 + dot_chunk_q(ar_1, chunk, gq, gsb);
                    acc_u_1 = acc_u_1 + dot_chunk_q(ar_1, chunk, uq, usb);
                }}
                if ((base_p + 2u) < mc) {{
                    acc_g_2 = acc_g_2 + dot_chunk_q(ar_2, chunk, gq, gsb);
                    acc_u_2 = acc_u_2 + dot_chunk_q(ar_2, chunk, uq, usb);
                }}
                if ((base_p + 3u) < mc) {{
                    acc_g_3 = acc_g_3 + dot_chunk_q(ar_3, chunk, gq, gsb);
                    acc_u_3 = acc_u_3 + dot_chunk_q(ar_3, chunk, uq, usb);
                }}
            }}
        }}
{reduce_and_store}    }}
}}
"#
    )
}

#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn moe_down_reduce_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let chunk_shift = if is_q8 { 4 } else { 5 };
    let sb_shift = if is_q8 { 2 } else { 1 };
    let k_a_stride = if is_f16 {
        "params.k >> 3u"
    } else {
        "params.k >> 2u"
    };
    let dot_helpers = quant_chunk_dot_fn(is_q8, is_f16);
    let (smem_decl, sg_builtin, red_fn) = smem_helper(use_subgroups, fixed_32_sg);
    let red_acc = reduce_expr(red_fn, "acc");
    let (extra_bindings, m_eff_expr) = if has_active_count {
        (
            format!(
                "@group(0) @binding(6) var<storage, read> active_count: array<u32>;\n\
                 @group(0) @binding(7) var<storage, read_write> out: array<{ty}>;"
            ),
            "min(active_count[0], params.m)",
        )
    } else {
        (
            format!("@group(0) @binding(6) var<storage, read_write> out: array<{ty}>;"),
            "params.m",
        )
    };
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> expert_weights: array<f32>;
@group(0) @binding(4) var<storage, read> down_q: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> down_sb: array<u32>;
{extra_bindings}
{smem_decl}
@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let m_eff = {m_eff_expr};
    let wg_col_base = wid.x * 4u;
    let row = wid.y;
    if (wg_col_base >= params.n || row >= m_eff) {{
        return;
    }}
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wg_col_base + lane_col;
    let in_bounds = col < params.n;
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
    var total: f32 = 0.0;
    for (var k_slot: u32 = 0u; k_slot < params.top_k; k_slot = k_slot + 1u) {{
        let idx_pos = row * params.top_k + k_slot;
        let w = expert_weights[idx_pos];
        var acc: f32 = 0.0;
        if (w != 0.0 && in_bounds) {{
            let e = min(expert_indices[idx_pos], params.num_experts - 1u);
            let a_row_base = idx_pos * ({k_a_stride});
            let q_row = (e * params.n + col) * k_chunks;
            let sb_row = (e * params.n + col) * groups_per_row;
            for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
                acc = acc + dot_chunk_q(a_row_base, chunk, down_q[q_row + chunk], unpack2x16float(down_sb[sb_row + (chunk >> {sb_shift}u)]));
            }}
        }}
        let s = {red_acc};
        if (w != 0.0) {{
            total = fma(w, s, total);
        }}
    }}
    if (tid == 0u && in_bounds) {{
        let dst = row * params.n + col;
        let prev = select(0.0, f32(out[dst]), params.accumulate != 0u);
        out[dst] = {ty}(prev + total);
    }}
}}
"#
    )
}

/// Expert-grouped dynamic-skip MoE Down+Reduce for `2 <= m <= 8, num_experts <= 32, m*top_k <= 64`.
/// Grid: `(ceil(n / 4), 1, 1)`. Streams each active expert's weights once across all matched
/// `(row, k_slot)` pairs in groups of 4, skipping unused experts with zero weight DRAM reads,
/// and accumulates per-row weighted sums in workgroup memory (`tid == 0u`, zero atomics).
#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn moe_down_reduce_grouped_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let chunk_shift = if is_q8 { 4 } else { 5 };
    let sb_shift = if is_q8 { 2 } else { 1 };
    let k_a_stride = if is_f16 {
        "params.k >> 3u"
    } else {
        "params.k >> 2u"
    };
    let dot_helpers = quant_chunk_dot_fn(is_q8, is_f16);
    let (smem_decl, sg_builtin, red_fn) = smem_helper(use_subgroups, fixed_32_sg);
    let (extra_bindings, m_eff_expr) = if has_active_count {
        (
            format!(
                "@group(0) @binding(6) var<storage, read> active_count: array<u32>;\n\
                 @group(0) @binding(7) var<storage, read_write> out: array<{ty}>;"
            ),
            "min(active_count[0], params.m)",
        )
    } else {
        (
            format!("@group(0) @binding(6) var<storage, read_write> out: array<{ty}>;"),
            "params.m",
        )
    };
    let mut reduce_and_accum = String::new();
    for p in 0..4u32 {
        let ra = reduce_expr(red_fn, &format!("acc_{p}"));
        let _ = write!(
            reduce_and_accum,
            "                let s_{p} = {ra};\n\
             \x20               if (tid == 0u && in_bounds && (base_p + {p}u) < mc) {{\n\
             \x20                   let r = idx_{p} / params.top_k;\n\
             \x20                   totals[lane_col][r] = fma(w_{p}, s_{p}, totals[lane_col][r]);\n\
             \x20               }}\n"
        );
    }
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> expert_weights: array<f32>;
@group(0) @binding(4) var<storage, read> down_q: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> down_sb: array<u32>;
{extra_bindings}
{smem_decl}
var<workgroup> wg_match_count: u32;
var<workgroup> wg_match_idx: array<u32, 64>;
var<workgroup> wg_match_w: array<f32, 64>;
var<workgroup> totals: array<array<f32, 8>, 4>;

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let m_eff = {m_eff_expr};
    let wg_col_base = wid.x * 4u;
    if (wg_col_base >= params.n) {{
        return;
    }}
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wg_col_base + lane_col;
    let in_bounds = col < params.n;
    if (tid == 0u) {{
        for (var r: u32 = 0u; r < 8u; r = r + 1u) {{
            totals[lane_col][r] = 0.0;
        }}
    }}
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
    let a_stride = {k_a_stride};
    let total_slots = m_eff * params.top_k;
    for (var e: u32 = 0u; e < params.num_experts; e = e + 1u) {{
        if (tid == 0u && lane_col == 0u) {{
            var c: u32 = 0u;
            for (var idx_pos: u32 = 0u; idx_pos < total_slots; idx_pos = idx_pos + 1u) {{
                let ee = min(expert_indices[idx_pos], params.num_experts - 1u);
                let w = expert_weights[idx_pos];
                if (ee == e && w != 0.0) {{
                    wg_match_idx[c] = idx_pos;
                    wg_match_w[c] = w;
                    c = c + 1u;
                }}
            }}
            wg_match_count = c;
        }}
        let mc = workgroupUniformLoad(&wg_match_count);
        if (mc > 0u) {{
            let q_row = (e * params.n + min(col, params.n - 1u)) * k_chunks;
            let sb_row = (e * params.n + min(col, params.n - 1u)) * groups_per_row;
            for (var base_p: u32 = 0u; base_p < mc; base_p = base_p + 4u) {{
                let idx_0 = wg_match_idx[base_p];
                let w_0 = wg_match_w[base_p];
                let idx_1 = select(idx_0, wg_match_idx[min(base_p + 1u, mc - 1u)], (base_p + 1u) < mc);
                let w_1 = select(0.0, wg_match_w[min(base_p + 1u, mc - 1u)], (base_p + 1u) < mc);
                let idx_2 = select(idx_0, wg_match_idx[min(base_p + 2u, mc - 1u)], (base_p + 2u) < mc);
                let w_2 = select(0.0, wg_match_w[min(base_p + 2u, mc - 1u)], (base_p + 2u) < mc);
                let idx_3 = select(idx_0, wg_match_idx[min(base_p + 3u, mc - 1u)], (base_p + 3u) < mc);
                let w_3 = select(0.0, wg_match_w[min(base_p + 3u, mc - 1u)], (base_p + 3u) < mc);
                let ar_0 = idx_0 * a_stride;
                let ar_1 = idx_1 * a_stride;
                let ar_2 = idx_2 * a_stride;
                let ar_3 = idx_3 * a_stride;
                var acc_0: f32 = 0.0;
                var acc_1: f32 = 0.0;
                var acc_2: f32 = 0.0;
                var acc_3: f32 = 0.0;
                if (in_bounds) {{
                    for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
                        let dq = down_q[q_row + chunk];
                        let dsb = unpack2x16float(down_sb[sb_row + (chunk >> {sb_shift}u)]);
                        acc_0 = acc_0 + dot_chunk_q(ar_0, chunk, dq, dsb);
                        if ((base_p + 1u) < mc) {{
                            acc_1 = acc_1 + dot_chunk_q(ar_1, chunk, dq, dsb);
                        }}
                        if ((base_p + 2u) < mc) {{
                            acc_2 = acc_2 + dot_chunk_q(ar_2, chunk, dq, dsb);
                        }}
                        if ((base_p + 3u) < mc) {{
                            acc_3 = acc_3 + dot_chunk_q(ar_3, chunk, dq, dsb);
                        }}
                    }}
                }}
{reduce_and_accum}            }}
        }}
        workgroupBarrier();
    }}
    if (tid == 0u && in_bounds) {{
        for (var r: u32 = 0u; r < m_eff; r = r + 1u) {{
            let dst = r * params.n + col;
            let prev = select(0.0, f32(out[dst]), params.accumulate != 0u);
            out[dst] = {ty}(prev + totals[lane_col][r]);
        }}
    }}
}}
"#
    )
}

#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn matmul_head_masked_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    mask_output_heads: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
    m_tile: u32,
    has_active_count: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let chunk_shift = if is_q8 { 4 } else { 5 };
    let elems_per_chunk = if is_q8 { 16 } else { 32 };
    let sb_shift = if is_q8 { 2 } else { 1 };
    let k_a_stride = if is_f16 {
        "params.k >> 3u"
    } else {
        "params.k >> 2u"
    };
    let n_per_sg = 2u32;
    let wg_y_threads = 4u32;
    let cols_per_wg = n_per_sg * wg_y_threads;
    let dot_helpers = quant_chunk_dot_fn(is_q8, is_f16);
    let (smem_decl, sg_builtin, red_fn) = smem_helper(use_subgroups, fixed_32_sg);

    let (tail_bindings, m_eff_expr) = if has_active_count {
        (
            format!(
                "@group(0) @binding(4) var<storage, read> head_weights: array<{ty}>;\n\
                 @group(0) @binding(5) var<storage, read> active_count: array<u32>;\n\
                 @group(0) @binding(6) var<storage, read_write> out: array<{ty}>;"
            ),
            "min(active_count[0], params.m)",
        )
    } else {
        (
            format!(
                "@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;\n\
                 @group(0) @binding(5) var<storage, read> head_weights: array<{ty}>;"
            ),
            "params.m",
        )
    };

    let mut body = String::new();
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(body, "    var acc_{c}_{r}: f32 = 0.0;");
        }
    }
    for c in 0..n_per_sg {
        let _ = writeln!(body, "    let col_{c} = col_base + {c}u;");
        let _ = writeln!(body, "    let c_in_{c} = col_{c} < params.n;");
        let _ = writeln!(body, "    let c_clamped_{c} = min(col_{c}, params.n - 1u);");
        let _ = writeln!(body, "    let q_row_{c} = c_clamped_{c} * k_chunks;");
        let _ = writeln!(body, "    let sb_row_{c} = c_clamped_{c} * groups_per_row;");
    }
    for r in 0..m_tile {
        let _ = writeln!(body, "    let r_{r} = row_base + {r}u;");
        let _ = writeln!(body, "    let r_in_{r} = r_{r} < m_eff;");
        let _ = writeln!(body, "    let r_clamped_{r} = min(r_{r}, m_eff - 1u);");
        let _ = writeln!(body, "    let a_row_{r} = r_clamped_{r} * ({k_a_stride});");
    }

    if mask_output_heads {
        for c in 0..n_per_sg {
            let _ = writeln!(body, "    var any_c_{c}: bool = false;");
            for r in 0..m_tile {
                let _ = writeln!(
                    body,
                    "    let ha_{c}_{r} = c_in_{c} && r_in_{r} && f32(head_weights[r_clamped_{r} * params.n_heads + (c_clamped_{c} / params.d_head)]) != 0.0;\n\
                     \x20   any_c_{c} = any_c_{c} || ha_{c}_{r};"
                );
            }
        }
        body.push_str("    if (any_c_0 || any_c_1) {\n");
        body.push_str(
            "        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {\n",
        );
        for c in 0..n_per_sg {
            let _ = write!(
                body,
                "            if (any_c_{c}) {{\n\
                 \x20               let qw_{c} = q_weights[q_row_{c} + chunk];\n\
                 \x20               let sb_{c} = unpack2x16float(scales_biases[sb_row_{c} + (chunk >> {sb_shift}u)]);\n"
            );
            for r in 0..m_tile {
                let _ = writeln!(
                    body,
                    "                if (ha_{c}_{r}) {{ acc_{c}_{r} = acc_{c}_{r} + dot_chunk_q(a_row_{r}, chunk, qw_{c}, sb_{c}); }}"
                );
            }
            body.push_str("            }\n");
        }
        body.push_str("        }\n    }\n");
        for c in 0..n_per_sg {
            for r in 0..m_tile {
                let red = reduce_expr(red_fn, &format!("acc_{c}_{r}"));
                let _ = write!(
                    body,
                    "    let s_{c}_{r} = {red};\n\
                     \x20   if (tid == 0u && c_in_{c} && r_in_{r}) {{\n\
                     \x20       out[r_{r} * params.n + col_{c}] = {ty}(select(0.0, s_{c}_{r}, ha_{c}_{r}));\n\
                     \x20   }}\n"
                );
            }
        }
    } else {
        for r in 0..m_tile {
            let _ = writeln!(
                body,
                "    let hw_base_{r} = r_clamped_{r} * params.n_heads;"
            );
        }
        body.push_str("    if (col_base < params.n) {\n");
        body.push_str(
            "        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {\n",
        );
        let _ = writeln!(
            body,
            "            let h = (chunk * {elems_per_chunk}u) / params.d_head;"
        );
        let mut any_terms = Vec::new();
        for r in 0..m_tile {
            let _ = writeln!(
                body,
                "            let hw_{r} = r_in_{r} && f32(head_weights[hw_base_{r} + h]) != 0.0;"
            );
            any_terms.push(format!("hw_{r}"));
        }
        let _ = writeln!(
            body,
            "            if (!({})) {{ continue; }}",
            any_terms.join(" || ")
        );
        for c in 0..n_per_sg {
            let _ = write!(
                body,
                "            if (c_in_{c}) {{\n\
                 \x20               let qw_{c} = q_weights[q_row_{c} + chunk];\n\
                 \x20               let sb_{c} = unpack2x16float(scales_biases[sb_row_{c} + (chunk >> {sb_shift}u)]);\n"
            );
            for r in 0..m_tile {
                let _ = writeln!(
                    body,
                    "                if (hw_{r}) {{ acc_{c}_{r} = acc_{c}_{r} + dot_chunk_q(a_row_{r}, chunk, qw_{c}, sb_{c}); }}"
                );
            }
            body.push_str("            }\n");
        }
        body.push_str("        }\n    }\n");
        for c in 0..n_per_sg {
            for r in 0..m_tile {
                let red = reduce_expr(red_fn, &format!("acc_{c}_{r}"));
                let _ = write!(
                    body,
                    "    let s_{c}_{r} = {red};\n\
                     \x20   if (tid == 0u && c_in_{c} && r_in_{r}) {{\n\
                     \x20       out[r_{r} * params.n + col_{c}] = {ty}(s_{c}_{r});\n\
                     \x20   }}\n"
                );
            }
        }
    }

    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> q_weights: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales_biases: array<u32>;
{tail_bindings}
{smem_decl}
@compute @workgroup_size(32, {wg_y_threads}, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let m_eff = {m_eff_expr};
    let wg_col_base = wid.x * {cols_per_wg}u;
    let row_base = wid.y * {m_tile}u;
    if (wg_col_base >= params.n || row_base >= m_eff) {{
        return;
    }}
    let tid = lid.x;
    let lane_col = lid.y;
    let col_base = wg_col_base + lane_col * {n_per_sg}u;
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
{body}
}}
"#
    )
}

pub(super) fn zero_active_rows_shader<T: DialectScalar<Wgsl>>() -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r#"{prelude}
struct ZeroRowsMeta {{
    max_rows: u32,
    n: u32,
    _pad0: u32,
    _pad1: u32,
}}
@group(0) @binding(0) var<uniform> params: ZeroRowsMeta;
@group(0) @binding(1) var<storage, read> active_count: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let m_eff = min(active_count[0], params.max_rows);
    let row = wid.y;
    if (row >= m_eff) {{
        return;
    }}
    let col = wid.x * 64u + lid.x;
    if (col < params.n) {{
        out[row * params.n + col] = {ty}(0.0);
    }}
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use eunomia::F16;
    use wgpu::naga::{
        front::wgsl::parse_str,
        valid::{Capabilities, ValidationFlags, Validator},
    };

    fn validate_wgsl(src: &str, label: &str, use_sg: bool) {
        let module = parse_str(src).unwrap_or_else(|e| panic!("{label} parse failed: {e}\n{src}"));
        let mut caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        if src.contains("enable f16;") {
            caps |= Capabilities::SHADER_FLOAT16;
        }
        if use_sg {
            caps |= Capabilities::SUBGROUP;
        }
        let mut validator = Validator::new(ValidationFlags::all(), caps);
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} validate failed: {e:?}\n{src}"));
    }

    #[test]
    fn all_moe_and_moh_shader_variants_validate_under_naga() {
        for is_q8 in [false, true] {
            for has_active in [false, true] {
                for (use_sg, fixed_32) in [(false, false), (true, false), (true, true)] {
                    validate_wgsl(
                        &moe_gate_up_swiglu_shader::<f32>(
                            is_q8, false, use_sg, fixed_32, has_active,
                        ),
                        "moe_gate_up_f32",
                        use_sg,
                    );
                    validate_wgsl(
                        &moe_gate_up_swiglu_grouped_shader::<F16>(
                            is_q8, true, use_sg, fixed_32, has_active,
                        ),
                        "moe_gate_up_grouped_f16",
                        use_sg,
                    );
                    validate_wgsl(
                        &moe_down_reduce_shader::<f32>(is_q8, false, use_sg, fixed_32, has_active),
                        "moe_down_f32",
                        use_sg,
                    );
                    validate_wgsl(
                        &moe_down_reduce_grouped_shader::<F16>(
                            is_q8, true, use_sg, fixed_32, has_active,
                        ),
                        "moe_down_grouped_f16",
                        use_sg,
                    );
                    for m_tile in [1, 4] {
                        for mask_out in [false, true] {
                            validate_wgsl(
                                &matmul_head_masked_shader::<F16>(
                                    is_q8, true, mask_out, use_sg, fixed_32, m_tile, has_active,
                                ),
                                "matmul_head_masked_f16",
                                use_sg,
                            );
                        }
                    }
                }
            }
        }
    }
}
