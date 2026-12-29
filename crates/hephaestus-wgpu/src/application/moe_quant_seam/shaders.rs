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
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> gate_q: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> gate_sb: array<u32>;
@group(0) @binding(5) var<storage, read> up_q: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> up_sb: array<u32>;
@group(0) @binding(7) var<storage, read_write> out: array<{ty}>;
{smem_decl}
@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wid.x * 4u + lane_col;
    let row = wid.y;
    let k_slot = wid.z;
    let in_bounds = col < params.n && row < params.m && k_slot < params.top_k;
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

#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn moe_down_reduce_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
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
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> expert_weights: array<f32>;
@group(0) @binding(4) var<storage, read> down_q: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> down_sb: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<{ty}>;
{smem_decl}
@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wid.x * 4u + lane_col;
    let row = wid.y;
    let in_bounds = col < params.n && row < params.m;
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
    var total: f32 = 0.0;
    for (var k_slot: u32 = 0u; k_slot < params.top_k; k_slot = k_slot + 1u) {{
        let idx_pos = row * params.top_k + k_slot;
        var w: f32 = 0.0;
        if (row < params.m) {{
            w = expert_weights[idx_pos];
        }}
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

#[allow(clippy::fn_params_excessive_bools)]
pub(super) fn matmul_head_masked_shader<T: DialectScalar<Wgsl>>(
    is_q8: bool,
    is_f16: bool,
    mask_output_heads: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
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
    let dot_helpers = quant_chunk_dot_fn(is_q8, is_f16);
    let (smem_decl, sg_builtin, red_fn) = smem_helper(use_subgroups, fixed_32_sg);
    let red_acc = reduce_expr(red_fn, "acc");
    let body = if mask_output_heads {
        format!(
            r"    let head_active = in_bounds && f32(head_weights[row * params.n_heads + (col / params.d_head)]) != 0.0;
    var acc: f32 = 0.0;
    if (head_active) {{
        let a_row_base = row * ({k_a_stride});
        let q_row = col * k_chunks;
        let sb_row = col * groups_per_row;
        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
            acc = acc + dot_chunk_q(a_row_base, chunk, q_weights[q_row + chunk], unpack2x16float(scales_biases[sb_row + (chunk >> {sb_shift}u)]));
        }}
    }}
    let s = {red_acc};
    if (tid == 0u && in_bounds) {{
        out[row * params.n + col] = {ty}(select(0.0, s, head_active));
    }}"
        )
    } else {
        format!(
            r"    var acc: f32 = 0.0;
    if (in_bounds) {{
        let a_row_base = row * ({k_a_stride});
        let q_row = col * k_chunks;
        let sb_row = col * groups_per_row;
        let hw_base = row * params.n_heads;
        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
            let h = (chunk * {elems_per_chunk}u) / params.d_head;
            if (f32(head_weights[hw_base + h]) == 0.0) {{ continue; }}
            acc = acc + dot_chunk_q(a_row_base, chunk, q_weights[q_row + chunk], unpack2x16float(scales_biases[sb_row + (chunk >> {sb_shift}u)]));
        }}
    }}
    let s = {red_acc};
    if (tid == 0u && in_bounds) {{
        out[row * params.n + col] = {ty}(s);
    }}"
        )
    };
    format!(
        r#"{prelude}{WGSL_META}
@group(0) @binding(0) var<uniform> params: MoeQuantMeta;
{dot_helpers}
@group(0) @binding(2) var<storage, read> q_weights: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales_biases: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;
@group(0) @binding(5) var<storage, read> head_weights: array<{ty}>;
{smem_decl}
@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wid.x * 4u + lane_col;
    let row = wid.y;
    let in_bounds = col < params.n && row < params.m;
    let k_chunks = params.k >> {chunk_shift}u;
    let groups_per_row = params.k >> 6u;
{body}
}}
"#
    )
}
