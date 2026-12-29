//! WGPU implementation of [`hephaestus_core::QuantizedMatmulOps`] for affine
//! 4-bit group-64 (`Q4Group64`) weights with `f32` and `eunomia::F16`
//! activations.
//!
//! Each group of 64 weights along `K` occupies 8 `u32` words (four 8-byte
//! `vec2<u32>` loads) in `q_weights` plus 1 `u32` word packing
//! `(scale_f16, bias_f16)` in `scales_biases` (`4.50` bits/weight = `0.5625`
//! bytes/weight, 3.56× smaller than `F16`).
//!
//! Using 16-weight `vec2<u32>` chunks halves the inner-loop live range under
//! multi-row tiling (`m_tile in {1, 4}`), avoiding Metal register spilling
//! during batched decode and speculative verification. For `eunomia::F16`
//! activations, `vec4<f16>` loads widen directly to `vec4<f32>` while keeping
//! all dot products, sums, and accumulators in `f32`.

use std::any::TypeId;
use std::fmt::Write as _;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, QuantizedMatmulOps, Result, Wgsl,
    validate_q4_gate_up_swiglu_shapes, validate_q4_matmul_shapes,
    validate_q8_gate_up_swiglu_shapes, validate_q8_matmul_shapes,
};

use crate::application::pipeline::{
    MAX_WORKGROUPS_PER_DIM, cached_pipeline_with_layout, try_cached_pipeline_with_layout,
};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q4MatmulMeta {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

const _: () = assert!(core::mem::size_of::<Q4MatmulMeta>() == 16);

struct Q4MatmulKernel;
struct Q4GateUpSwiGluKernel;
struct Q8MatmulKernel;
struct Q8GateUpSwiGluKernel;

fn a_load_snippet(is_f16: bool, row_expr: &str, wi: u32) -> String {
    let base_lo = wi * 2;
    let base_hi = wi * 2 + 1;
    if is_f16 {
        format!(
            "let a_lo = vec4<f32>(a[{row_expr} * k_a_stride + chunk * 4u + {base_lo}u]);\n\
             \x20                   let a_hi = vec4<f32>(a[{row_expr} * k_a_stride + chunk * 4u + {base_hi}u]);"
        )
    } else {
        format!(
            "let a_lo = a[{row_expr} * k_a_stride + chunk * 4u + {base_lo}u];\n\
             \x20                   let a_hi = a[{row_expr} * k_a_stride + chunk * 4u + {base_hi}u];"
        )
    }
}

#[allow(clippy::fn_params_excessive_bools)]
fn q4_matmul_shader<T: DialectScalar<Wgsl>>(
    is_f16: bool,
    m_tile: u32,
    n_per_sg: u32,
    wg_y_threads: u32,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f16>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let k_a_stride_expr = "let k_a_stride = params.k >> 2u;";

    let mut acc_decls = String::new();
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(acc_decls, "    var acc_{c}_{r}: f32 = 0.0;");
        }
    }

    let mut row_col_decls = String::new();
    for r in 0..m_tile {
        let _ = writeln!(
            row_col_decls,
            "        let r{r} = min(row_base + {r}u, m_eff - 1u);"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            row_col_decls,
            "        let c{c} = min(col_base + {c}u, params.n - 1u);\n\
             \x20       let q_row_base{c} = c{c} * k_chunks;\n\
             \x20       let sb_row_base{c} = c{c} * groups_per_row;"
        );
    }

    let mut chunk_body = String::new();
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let qw{c} = q_weights[q_row_base{c} + chunk];"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let sb{c} = unpack2x16float(scales_biases[sb_row_base{c} + (chunk >> 2u)]);"
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(chunk_body, "            var dot_{c}_{r}: f32 = 0.0;");
        }
    }
    if m_tile == 1 {
        chunk_body.push_str("            var sum_vec0 = vec4<f32>(0.0);\n");
    } else {
        for r in 0..m_tile {
            let _ = writeln!(chunk_body, "            var sum_{r}: f32 = 0.0;");
        }
    }

    let word_fields = ["x", "y"];
    for (wi_usize, field) in word_fields.iter().enumerate() {
        let wi = u32::try_from(wi_usize).expect("invariant: 2 words");
        chunk_body.push_str("            {\n");
        if m_tile == 1 {
            let load_a = a_load_snippet(is_f16, "r0", wi);
            let _ = writeln!(
                chunk_body,
                "                {load_a}\n\
                 \x20               sum_vec0 = sum_vec0 + a_lo + a_hi;"
            );
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                {{\n\
                     \x20                   let wv = vec4<u32>(qw{c}.{field});\n\
                     \x20                   let ql = vec4<f32>((wv >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));\n\
                     \x20                   let qh = vec4<f32>((wv >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));\n\
                     \x20                   dot_{c}_0 = dot_{c}_0 + dot(a_lo, ql) + dot(a_hi, qh);\n\
                     \x20               }}\n"
                );
            }
        } else {
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                let wv{c} = vec4<u32>(qw{c}.{field});\n\
                     \x20               let ql{c} = vec4<f32>((wv{c} >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));\n\
                     \x20               let qh{c} = vec4<f32>((wv{c} >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));\n"
                );
            }
            for r in 0..m_tile {
                let row_var = format!("r{r}");
                let load_a = a_load_snippet(is_f16, &row_var, wi);
                let _ = writeln!(
                    chunk_body,
                    "                {{\n\
                     \x20                   {load_a}\n\
                     \x20                   sum_{r} = sum_{r} + dot(a_lo + a_hi, vec4<f32>(1.0));"
                );
                for c in 0..n_per_sg {
                    let _ = writeln!(
                        chunk_body,
                        "                    dot_{c}_{r} = dot_{c}_{r} + dot(a_lo, ql{c}) + dot(a_hi, qh{c});"
                    );
                }
                chunk_body.push_str("                }\n");
            }
        }
        chunk_body.push_str("            }\n");
    }
    if m_tile == 1 {
        chunk_body.push_str(
            "            let sum_0 = sum_vec0.x + sum_vec0.y + sum_vec0.z + sum_vec0.w;\n",
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(
                chunk_body,
                "            acc_{c}_{r} = fma(dot_{c}_{r}, sb{c}.x, fma(sum_{r}, sb{c}.y, acc_{c}_{r}));"
            );
        }
    }

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    let mut sg_store = String::new();
    let mut smem_store = String::new();
    let mut smem_step16 = String::new();
    let mut smem_step8 = String::new();
    let mut smem_step4 = String::new();
    let mut smem_step2 = String::new();
    let mut smem_write = String::new();
    let slots_per_sg = n_per_sg * m_tile;
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let local_idx = c * m_tile + r;
            let slot = format!("lane_col * {slots_per_sg}u + {local_idx}u");
            let _ = writeln!(
                sg_reduce,
                "    let sg_sum_{c}_{r} = subgroupAdd(acc_{c}_{r});"
            );
            let _ = write!(
                sg_store,
                "            if (col_base + {c}u < params.n && row_base + {r}u < m_eff) {{\n\
                 \x20               out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(sg_sum_{c}_{r});\n\
                 \x20           }}\n"
            );
            let _ = writeln!(smem_store, "    smem[{slot}][tid] = acc_{c}_{r};");
            let _ = writeln!(
                smem_step16,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 16u];"
            );
            let _ = writeln!(
                smem_step8,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 8u];"
            );
            let _ = writeln!(
                smem_step4,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 4u];"
            );
            let _ = writeln!(
                smem_step2,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 2u];"
            );
            let _ = write!(
                smem_write,
                "        if ((col_base + {c}u) < params.n && (row_base + {r}u) < m_eff) {{\n\
                 \x20           out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(smem[{slot}][0] + smem[{slot}][1]);\n\
                 \x20       }}\n"
            );
        }
    }
    let smem_reduce = format!(
        "{smem_store}\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 16u) {{\n\
         {smem_step16}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 8u) {{\n\
         {smem_step8}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 4u) {{\n\
         {smem_step4}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 2u) {{\n\
         {smem_step2}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid == 0u) {{\n\
         {smem_write}\
         \x20   }}\n"
    );

    let smem_rows = wg_y_threads * slots_per_sg;
    let smem_str = format!("var<workgroup> smem: array<array<f32, 32>, {smem_rows}>;\n\n");
    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups && fixed_32_sg {
        (
            String::new(),
            "",
            format!(
                "{sg_reduce}\
                 \x20   if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20   }}\n"
            ),
        )
    } else if use_subgroups {
        (
            smem_str,
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (smem_str, "", smem_reduce)
    };

    let active_binding = if has_active_count {
        "@group(0) @binding(5) var<storage, read> active_count: array<u32>;\n"
    } else {
        ""
    };
    let m_eff_expr = if has_active_count {
        "min(active_count[0], params.m)"
    } else {
        "params.m"
    };
    let cols_per_wg = wg_y_threads * n_per_sg;
    format!(
        r#"{prelude}
struct Q4MatmulMeta {{
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}}

@group(0) @binding(0) var<uniform> params: Q4MatmulMeta;
{a_binding}
@group(0) @binding(2) var<storage, read> q_weights: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> scales_biases: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;
{active_binding}
{smem_decl}@compute @workgroup_size(32, {wg_y_threads}, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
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
    let k_chunks = params.k >> 4u;
    let groups_per_row = params.k >> 6u;
    {k_a_stride_expr}

{acc_decls}    if (col_base < params.n) {{
{row_col_decls}        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
{chunk_body}        }}
    }}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

#[allow(clippy::fn_params_excessive_bools)]
fn q4_gate_up_swiglu_shader<T: DialectScalar<Wgsl>>(
    is_f16: bool,
    m_tile: u32,
    n_per_sg: u32,
    wg_y_threads: u32,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f16>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let k_a_stride_expr = "let k_a_stride = params.k >> 2u;";

    let mut acc_decls = String::new();
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = write!(
                acc_decls,
                "    var acc_g_{c}_{r}: f32 = 0.0;\n    var acc_u_{c}_{r}: f32 = 0.0;\n"
            );
        }
    }

    let mut row_col_decls = String::new();
    for r in 0..m_tile {
        let _ = writeln!(
            row_col_decls,
            "        let r{r} = min(row_base + {r}u, m_eff - 1u);"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            row_col_decls,
            "        let c{c} = min(col_base + {c}u, params.n - 1u);\n\
             \x20       let q_row_base{c} = c{c} * k_chunks;\n\
             \x20       let sb_row_base{c} = c{c} * groups_per_row;"
        );
    }

    let mut chunk_body = String::new();
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let gqw{c} = gate_q[q_row_base{c} + chunk];\n\
             \x20           let uqw{c} = up_q[q_row_base{c} + chunk];"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let gsb{c} = unpack2x16float(gate_sb[sb_row_base{c} + (chunk >> 2u)]);\n\
             \x20           let usb{c} = unpack2x16float(up_sb[sb_row_base{c} + (chunk >> 2u)]);"
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = write!(
                chunk_body,
                "            var dot_g_{c}_{r}: f32 = 0.0;\n\
                 \x20           var dot_u_{c}_{r}: f32 = 0.0;\n"
            );
        }
    }
    if m_tile == 1 {
        chunk_body.push_str("            var sum_vec0 = vec4<f32>(0.0);\n");
    } else {
        for r in 0..m_tile {
            let _ = writeln!(chunk_body, "            var sum_a_{r}: f32 = 0.0;");
        }
    }

    let word_fields = ["x", "y"];
    for (wi_usize, field) in word_fields.iter().enumerate() {
        let wi = u32::try_from(wi_usize).expect("invariant: 2 words");
        chunk_body.push_str("            {\n");
        if m_tile == 1 {
            let load_a = a_load_snippet(is_f16, "r0", wi);
            let _ = writeln!(
                chunk_body,
                "                {load_a}\n\
                 \x20               sum_vec0 = sum_vec0 + a_lo + a_hi;"
            );
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                {{\n\
                     \x20                   let gwv = vec4<u32>(gqw{c}.{field});\n\
                     \x20                   let gql = vec4<f32>((gwv >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));\n\
                     \x20                   let gqh = vec4<f32>((gwv >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));\n\
                     \x20                   dot_g_{c}_0 = dot_g_{c}_0 + dot(a_lo, gql) + dot(a_hi, gqh);\n\
                     \x20                   let uwv = vec4<u32>(uqw{c}.{field});\n\
                     \x20                   let uql = vec4<f32>((uwv >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));\n\
                     \x20                   let uqh = vec4<f32>((uwv >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));\n\
                     \x20                   dot_u_{c}_0 = dot_u_{c}_0 + dot(a_lo, uql) + dot(a_hi, uqh);\n\
                     \x20               }}\n"
                );
            }
        } else {
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                let gwv{c} = vec4<u32>(gqw{c}.{field});\n\
                     \x20               let gql{c} = vec4<f32>((gwv{c} >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));\n\
                     \x20               let gqh{c} = vec4<f32>((gwv{c} >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));\n\
                     \x20               let uwv{c} = vec4<u32>(uqw{c}.{field});\n\
                     \x20               let uql{c} = vec4<f32>((uwv{c} >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(0xFu));\n\
                     \x20               let uqh{c} = vec4<f32>((uwv{c} >> vec4<u32>(16u, 20u, 24u, 28u)) & vec4<u32>(0xFu));\n"
                );
            }
            for r in 0..m_tile {
                let row_var = format!("r{r}");
                let load_a = a_load_snippet(is_f16, &row_var, wi);
                let _ = writeln!(
                    chunk_body,
                    "                {{\n\
                     \x20                   {load_a}\n\
                     \x20                   sum_a_{r} = sum_a_{r} + dot(a_lo + a_hi, vec4<f32>(1.0));"
                );
                for c in 0..n_per_sg {
                    let _ = write!(
                        chunk_body,
                        "                    dot_g_{c}_{r} = dot_g_{c}_{r} + dot(a_lo, gql{c}) + dot(a_hi, gqh{c});\n\
                         \x20                   dot_u_{c}_{r} = dot_u_{c}_{r} + dot(a_lo, uql{c}) + dot(a_hi, uqh{c});\n"
                    );
                }
                chunk_body.push_str("                }\n");
            }
        }
        chunk_body.push_str("            }\n");
    }
    if m_tile == 1 {
        chunk_body.push_str(
            "            let sum_a_0 = sum_vec0.x + sum_vec0.y + sum_vec0.z + sum_vec0.w;\n",
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = write!(
                chunk_body,
                "            acc_g_{c}_{r} = fma(dot_g_{c}_{r}, gsb{c}.x, fma(sum_a_{r}, gsb{c}.y, acc_g_{c}_{r}));\n\
                 \x20           acc_u_{c}_{r} = fma(dot_u_{c}_{r}, usb{c}.x, fma(sum_a_{r}, usb{c}.y, acc_u_{c}_{r}));\n"
            );
        }
    }

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    let mut sg_store = String::new();
    let mut smem_store = String::new();
    let mut smem_step16 = String::new();
    let mut smem_step8 = String::new();
    let mut smem_step4 = String::new();
    let mut smem_step2 = String::new();
    let mut smem_write = String::new();
    let slots_per_sg = n_per_sg * m_tile;
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let local_idx = c * m_tile + r;
            let slot = format!("lane_col * {slots_per_sg}u + {local_idx}u");
            let _ = write!(
                sg_reduce,
                "    let sg_g_{c}_{r} = subgroupAdd(acc_g_{c}_{r});\n    let sg_u_{c}_{r} = subgroupAdd(acc_u_{c}_{r});\n"
            );
            let _ = write!(
                sg_store,
                "            if (col_base + {c}u < params.n && row_base + {r}u < m_eff) {{\n\
                 \x20               let silu_g = select(sg_g_{c}_{r} / (1.0 + exp(-sg_g_{c}_{r})), 0.0, sg_g_{c}_{r} < -80.0);\n\
                 \x20               out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(silu_g * sg_u_{c}_{r});\n\
                 \x20           }}\n"
            );
            let _ = write!(
                smem_store,
                "    smem_g[{slot}][tid] = acc_g_{c}_{r};\n    smem_u[{slot}][tid] = acc_u_{c}_{r};\n"
            );
            let _ = writeln!(
                smem_step16,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 16u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 16u];"
            );
            let _ = writeln!(
                smem_step8,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 8u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 8u];"
            );
            let _ = writeln!(
                smem_step4,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 4u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 4u];"
            );
            let _ = writeln!(
                smem_step2,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 2u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 2u];"
            );
            let _ = write!(
                smem_write,
                "        if ((col_base + {c}u) < params.n && (row_base + {r}u) < m_eff) {{\n\
                 \x20           let g = smem_g[{slot}][0] + smem_g[{slot}][1];\n\
                 \x20           let u = smem_u[{slot}][0] + smem_u[{slot}][1];\n\
                 \x20           let silu_g = select(g / (1.0 + exp(-g)), 0.0, g < -80.0);\n\
                 \x20           out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(silu_g * u);\n\
                 \x20       }}\n"
            );
        }
    }
    let smem_reduce = format!(
        "{smem_store}\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 16u) {{\n\
         {smem_step16}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 8u) {{\n\
         {smem_step8}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 4u) {{\n\
         {smem_step4}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 2u) {{\n\
         {smem_step2}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid == 0u) {{\n\
         {smem_write}\
         \x20   }}\n"
    );

    let smem_rows = wg_y_threads * slots_per_sg;
    let smem_str = format!(
        "var<workgroup> smem_g: array<array<f32, 32>, {smem_rows}>;\n\
         var<workgroup> smem_u: array<array<f32, 32>, {smem_rows}>;\n\n"
    );
    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups && fixed_32_sg {
        (
            String::new(),
            "",
            format!(
                "{sg_reduce}\
                 \x20   if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20   }}\n"
            ),
        )
    } else if use_subgroups {
        (
            smem_str,
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (smem_str, "", smem_reduce)
    };

    let active_binding = if has_active_count {
        "@group(0) @binding(7) var<storage, read> active_count: array<u32>;\n"
    } else {
        ""
    };
    let m_eff_expr = if has_active_count {
        "min(active_count[0], params.m)"
    } else {
        "params.m"
    };
    let cols_per_wg = wg_y_threads * n_per_sg;
    format!(
        r#"{prelude}
struct Q4MatmulMeta {{
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}}

@group(0) @binding(0) var<uniform> params: Q4MatmulMeta;
{a_binding}
@group(0) @binding(2) var<storage, read> gate_q: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> gate_sb: array<u32>;
@group(0) @binding(4) var<storage, read> up_q: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> up_sb: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<{ty}>;
{active_binding}
{smem_decl}@compute @workgroup_size(32, {wg_y_threads}, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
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
    let k_chunks = params.k >> 4u;
    let groups_per_row = params.k >> 6u;
    {k_a_stride_expr}

{acc_decls}    if (col_base < params.n) {{
{row_col_decls}        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
{chunk_body}        }}
    }}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

fn select_matmul_tiling(m: usize) -> (u32, u32, u32) {
    // Returns (m_tile, n_per_sg, wg_y_threads)
    if m <= 1 {
        (1, 2, 4) // 8 cols/WG, 4 simdgroups/WG, 2x A reuse + 2x Q4 MLP, low regs
    } else {
        (4, 2, 4) // 8 cols/WG, 4 rows/WG, 2x A reuse, zero register spill
    }
}

fn select_swiglu_tiling(m: usize) -> (u32, u32, u32) {
    // Returns (m_tile, n_per_sg, wg_y_threads)
    if m <= 1 {
        (1, 1, 4) // 4 cols/WG, 4 simdgroups/WG, already loads gate+up (2x A reuse + 2x MLP)
    } else {
        (4, 1, 4) // 4 cols/WG, 4 rows/WG, zero register spill
    }
}

fn ensure_f16_supported<T: 'static>(device: &WgpuDevice, op: &str) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: format!("F16 {op} requires DeviceFeature::ShaderF16"),
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q4_matmul<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    q_weights: &WgpuBuffer<u32>,
    scales_biases: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    dispatch_q4_matmul_opt(device, a, q_weights, scales_biases, out, m, n, k, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_q4_matmul_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    q_weights: &WgpuBuffer<u32>,
    scales_biases: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    ensure_f16_supported::<T>(device, "q4_matmul")?;
    validate_q4_matmul_shapes(
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        out.len(),
        m,
        n,
        k,
    )?;
    if a.aliases(out) || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw()) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q4_matmul output buffer must not alias activation or active_count buffer"
                .to_string(),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (m_tile, n_per_sg, wg_y_threads) = select_matmul_tiling(m);
    let has_active_count = indirect_active_count.is_some();
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q4_matmul active_count buffer must have len >= 4".to_string(),
        });
    }
    let cols_per_wg = (n_per_sg * wg_y_threads) as usize;
    let wg_x = to_u32(n.div_ceil(cols_per_wg), "q4_matmul workgroups_x")?;
    let wg_y = to_u32(m.div_ceil(m_tile as usize), "q4_matmul workgroups_y")?;
    if wg_x > MAX_WORKGROUPS_PER_DIM || wg_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "q4_matmul grid ({wg_x}, {wg_y}, 1) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::FlashDecodePaged
    } else {
        DynamicLayoutKind::Q4Matmul
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    let cfg_bits =
        (u32::from(has_active_count) << 12) | (m_tile << 8) | (n_per_sg << 5) | (wg_y_threads << 2);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_mode = if fixed_32_sg { 2 } else { 1 };
        let sg_key = (
            TypeId::of::<Q4MatmulKernel>(),
            TypeId::of::<T>(),
            cfg_bits | sg_mode,
        );
        if let Ok(p) =
            try_cached_pipeline_with_layout(device, sg_key, "hephaestus-q4-matmul-sg", bgl, || {
                q4_matmul_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    true,
                    fixed_32_sg,
                    has_active_count,
                )
            })
        {
            p
        } else {
            let fb_key = (TypeId::of::<Q4MatmulKernel>(), TypeId::of::<T>(), cfg_bits);
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-matmul", bgl, || {
                q4_matmul_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    false,
                    false,
                    has_active_count,
                )
            })
        }
    } else {
        let fb_key = (TypeId::of::<Q4MatmulKernel>(), TypeId::of::<T>(), cfg_bits);
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-matmul", bgl, || {
            q4_matmul_shader::<T>(
                is_f16,
                m_tile,
                n_per_sg,
                wg_y_threads,
                false,
                false,
                has_active_count,
            )
        })
    };

    let meta = Q4MatmulMeta {
        m: to_u32(m, "q4_matmul m")?,
        n: to_u32(n, "q4_matmul n")?,
        k: to_u32(k, "q4_matmul k")?,
        _pad: 0,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bind_group = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q4-matmul-active-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (q_weights.raw(), None),
                (scales_biases.raw(), None),
                (out.raw(), None),
                (active_count.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q4-matmul-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (q_weights.raw(), None),
                (scales_biases.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    };

    device.submit_pass_or_batch_retained(
        if has_active_count {
            "hephaestus-q4-matmul-active"
        } else {
            "hephaestus-q4-matmul"
        },
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q4_gate_up_swiglu<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    gate_q: &WgpuBuffer<u32>,
    gate_sb: &WgpuBuffer<u32>,
    up_q: &WgpuBuffer<u32>,
    up_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    dispatch_q4_gate_up_swiglu_opt(device, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_q4_gate_up_swiglu_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    gate_q: &WgpuBuffer<u32>,
    gate_sb: &WgpuBuffer<u32>,
    up_q: &WgpuBuffer<u32>,
    up_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    ensure_f16_supported::<T>(device, "q4_gate_up_swiglu")?;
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
    if a.aliases(out) || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw()) {
        return Err(HephaestusError::InvalidConfiguration {
            message:
                "q4_gate_up_swiglu output buffer must not alias activation or active_count buffer"
                    .to_string(),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let has_active_count = indirect_active_count.is_some();
    let required_storage = if has_active_count { 7 } else { 6 };
    let max_storage = device.limits().max_storage_buffers_per_shader_stage;
    if max_storage < required_storage {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "q4_gate_up_swiglu requires max_storage_buffers_per_shader_stage >= {required_storage}, device has {max_storage}"
            ),
        });
    }
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q4_gate_up_swiglu active_count buffer must have len >= 4".to_string(),
        });
    }
    let (m_tile, n_per_sg, wg_y_threads) = select_swiglu_tiling(m);
    let cols_per_wg = (n_per_sg * wg_y_threads) as usize;
    let wg_x = to_u32(n.div_ceil(cols_per_wg), "q4_gate_up_swiglu workgroups_x")?;
    let wg_y = to_u32(
        m.div_ceil(m_tile as usize),
        "q4_gate_up_swiglu workgroups_y",
    )?;
    if wg_x > MAX_WORKGROUPS_PER_DIM || wg_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "q4_gate_up_swiglu grid ({wg_x}, {wg_y}, 1) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::FlashDecodePagedTwoTier
    } else {
        DynamicLayoutKind::Q4GateUpSwiGlu
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    let cfg_bits =
        (u32::from(has_active_count) << 12) | (m_tile << 8) | (n_per_sg << 5) | (wg_y_threads << 2);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_mode = if fixed_32_sg { 2 } else { 1 };
        let sg_key = (
            TypeId::of::<Q4GateUpSwiGluKernel>(),
            TypeId::of::<T>(),
            cfg_bits | sg_mode,
        );
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            sg_key,
            "hephaestus-q4-gate-up-swiglu-sg",
            bgl,
            || {
                q4_gate_up_swiglu_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    true,
                    fixed_32_sg,
                    has_active_count,
                )
            },
        ) {
            p
        } else {
            let fb_key = (
                TypeId::of::<Q4GateUpSwiGluKernel>(),
                TypeId::of::<T>(),
                cfg_bits,
            );
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-gate-up-swiglu", bgl, || {
                q4_gate_up_swiglu_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    false,
                    false,
                    has_active_count,
                )
            })
        }
    } else {
        let fb_key = (
            TypeId::of::<Q4GateUpSwiGluKernel>(),
            TypeId::of::<T>(),
            cfg_bits,
        );
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-gate-up-swiglu", bgl, || {
            q4_gate_up_swiglu_shader::<T>(
                is_f16,
                m_tile,
                n_per_sg,
                wg_y_threads,
                false,
                false,
                has_active_count,
            )
        })
    };

    let meta = Q4MatmulMeta {
        m: to_u32(m, "q4_gate_up_swiglu m")?,
        n: to_u32(n, "q4_gate_up_swiglu n")?,
        k: to_u32(k, "q4_gate_up_swiglu k")?,
        _pad: 0,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bind_group = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q4-gate-up-swiglu-active-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (gate_q.raw(), None),
                (gate_sb.raw(), None),
                (up_q.raw(), None),
                (up_sb.raw(), None),
                (out.raw(), None),
                (active_count.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q4-gate-up-swiglu-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (gate_q.raw(), None),
                (gate_sb.raw(), None),
                (up_q.raw(), None),
                (up_sb.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    };

    device.submit_pass_or_batch_retained(
        if has_active_count {
            "hephaestus-q4-gate-up-swiglu-active"
        } else {
            "hephaestus-q4-gate-up-swiglu"
        },
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        },
    )
}

fn q8_a_load_pair_snippet(is_f16: bool, row_expr: &str, half_idx: u32) -> String {
    let base_lo = half_idx * 2;
    let base_hi = half_idx * 2 + 1;
    if is_f16 {
        format!(
            "let a_lo = vec4<f32>(a[{row_expr} * k_a_stride + chunk * 4u + {base_lo}u]);\n\
             \x20                   let a_hi = vec4<f32>(a[{row_expr} * k_a_stride + chunk * 4u + {base_hi}u]);"
        )
    } else {
        format!(
            "let a_lo = a[{row_expr} * k_a_stride + chunk * 4u + {base_lo}u];\n\
             \x20                   let a_hi = a[{row_expr} * k_a_stride + chunk * 4u + {base_hi}u];"
        )
    }
}

#[allow(clippy::fn_params_excessive_bools)]
fn q8_matmul_shader<T: DialectScalar<Wgsl>>(
    is_f16: bool,
    m_tile: u32,
    n_per_sg: u32,
    wg_y_threads: u32,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f16>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let k_a_stride_expr = "let k_a_stride = params.k >> 2u;";

    let mut acc_decls = String::new();
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(acc_decls, "    var acc_{c}_{r}: f32 = 0.0;");
        }
    }

    let mut row_col_decls = String::new();
    for r in 0..m_tile {
        let _ = writeln!(
            row_col_decls,
            "        let r{r} = min(row_base + {r}u, m_eff - 1u);"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            row_col_decls,
            "        let c{c} = min(col_base + {c}u, params.n - 1u);\n\
             \x20       let q_row_base{c} = c{c} * k_chunks;\n\
             \x20       let sb_row_base{c} = c{c} * groups_per_row;"
        );
    }

    let mut chunk_body = String::new();
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let qw{c} = q_weights[q_row_base{c} + chunk];"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let sb{c} = unpack2x16float(scales_biases[sb_row_base{c} + (chunk >> 2u)]);"
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(chunk_body, "            var dot_{c}_{r}: f32 = 0.0;");
        }
    }
    if m_tile == 1 {
        chunk_body.push_str("            var sum_vec0 = vec4<f32>(0.0);\n");
    } else {
        for r in 0..m_tile {
            let _ = writeln!(chunk_body, "            var sum_{r}: f32 = 0.0;");
        }
    }

    let word_pairs = [("x", "y"), ("z", "w")];
    for (hi_usize, &(f_lo, f_hi)) in word_pairs.iter().enumerate() {
        let hi = u32::try_from(hi_usize).expect("invariant: 2 pairs");
        chunk_body.push_str("            {\n");
        if m_tile == 1 {
            let load_a = q8_a_load_pair_snippet(is_f16, "r0", hi);
            let _ = writeln!(
                chunk_body,
                "                {load_a}\n\
                 \x20               sum_vec0 = sum_vec0 + a_lo + a_hi;"
            );
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                {{\n\
                     \x20                   let ql = vec4<f32>((vec4<u32>(qw{c}.{f_lo}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20                   let qh = vec4<f32>((vec4<u32>(qw{c}.{f_hi}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20                   dot_{c}_0 = dot_{c}_0 + dot(a_lo, ql) + dot(a_hi, qh);\n\
                     \x20               }}\n"
                );
            }
        } else {
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                let ql{c} = vec4<f32>((vec4<u32>(qw{c}.{f_lo}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20               let qh{c} = vec4<f32>((vec4<u32>(qw{c}.{f_hi}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n"
                );
            }
            for r in 0..m_tile {
                let row_var = format!("r{r}");
                let load_a = q8_a_load_pair_snippet(is_f16, &row_var, hi);
                let _ = writeln!(
                    chunk_body,
                    "                {{\n\
                     \x20                   {load_a}\n\
                     \x20                   sum_{r} = sum_{r} + dot(a_lo + a_hi, vec4<f32>(1.0));"
                );
                for c in 0..n_per_sg {
                    let _ = writeln!(
                        chunk_body,
                        "                    dot_{c}_{r} = dot_{c}_{r} + dot(a_lo, ql{c}) + dot(a_hi, qh{c});"
                    );
                }
                chunk_body.push_str("                }\n");
            }
        }
        chunk_body.push_str("            }\n");
    }
    if m_tile == 1 {
        chunk_body.push_str(
            "            let sum_0 = sum_vec0.x + sum_vec0.y + sum_vec0.z + sum_vec0.w;\n",
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = writeln!(
                chunk_body,
                "            acc_{c}_{r} = fma(dot_{c}_{r}, sb{c}.x, fma(sum_{r}, sb{c}.y, acc_{c}_{r}));"
            );
        }
    }

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    let mut sg_store = String::new();
    let mut smem_store = String::new();
    let mut smem_step16 = String::new();
    let mut smem_step8 = String::new();
    let mut smem_step4 = String::new();
    let mut smem_step2 = String::new();
    let mut smem_write = String::new();
    let slots_per_sg = n_per_sg * m_tile;
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let local_idx = c * m_tile + r;
            let slot = format!("lane_col * {slots_per_sg}u + {local_idx}u");
            let _ = writeln!(
                sg_reduce,
                "    let sg_sum_{c}_{r} = subgroupAdd(acc_{c}_{r});"
            );
            let _ = write!(
                sg_store,
                "            if (col_base + {c}u < params.n && row_base + {r}u < m_eff) {{\n\
                 \x20               out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(sg_sum_{c}_{r});\n\
                 \x20           }}\n"
            );
            let _ = writeln!(smem_store, "    smem[{slot}][tid] = acc_{c}_{r};");
            let _ = writeln!(
                smem_step16,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 16u];"
            );
            let _ = writeln!(
                smem_step8,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 8u];"
            );
            let _ = writeln!(
                smem_step4,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 4u];"
            );
            let _ = writeln!(
                smem_step2,
                "        smem[{slot}][tid] = smem[{slot}][tid] + smem[{slot}][tid + 2u];"
            );
            let _ = write!(
                smem_write,
                "        if ((col_base + {c}u) < params.n && (row_base + {r}u) < m_eff) {{\n\
                 \x20           out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(smem[{slot}][0] + smem[{slot}][1]);\n\
                 \x20       }}\n"
            );
        }
    }
    let smem_reduce = format!(
        "{smem_store}\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 16u) {{\n\
         {smem_step16}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 8u) {{\n\
         {smem_step8}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 4u) {{\n\
         {smem_step4}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 2u) {{\n\
         {smem_step2}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid == 0u) {{\n\
         {smem_write}\
         \x20   }}\n"
    );

    let smem_rows = wg_y_threads * slots_per_sg;
    let smem_str = format!("var<workgroup> smem: array<array<f32, 32>, {smem_rows}>;\n\n");
    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups && fixed_32_sg {
        (
            String::new(),
            "",
            format!(
                "{sg_reduce}\
                 \x20   if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20   }}\n"
            ),
        )
    } else if use_subgroups {
        (
            smem_str,
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (smem_str, "", smem_reduce)
    };

    let active_binding = if has_active_count {
        "@group(0) @binding(5) var<storage, read> active_count: array<u32>;\n"
    } else {
        ""
    };
    let m_eff_expr = if has_active_count {
        "min(active_count[0], params.m)"
    } else {
        "params.m"
    };
    let cols_per_wg = wg_y_threads * n_per_sg;
    format!(
        r#"{prelude}
struct Q4MatmulMeta {{
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}}

@group(0) @binding(0) var<uniform> params: Q4MatmulMeta;
{a_binding}
@group(0) @binding(2) var<storage, read> q_weights: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales_biases: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<{ty}>;
{active_binding}
{smem_decl}@compute @workgroup_size(32, {wg_y_threads}, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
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
    let k_chunks = params.k >> 4u;
    let groups_per_row = params.k >> 6u;
    {k_a_stride_expr}

{acc_decls}    if (col_base < params.n) {{
{row_col_decls}        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
{chunk_body}        }}
    }}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

#[allow(clippy::fn_params_excessive_bools)]
fn q8_gate_up_swiglu_shader<T: DialectScalar<Wgsl>>(
    is_f16: bool,
    m_tile: u32,
    n_per_sg: u32,
    wg_y_threads: u32,
    use_subgroups: bool,
    fixed_32_sg: bool,
    has_active_count: bool,
) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f16>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let k_a_stride_expr = "let k_a_stride = params.k >> 2u;";

    let mut acc_decls = String::new();
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = write!(
                acc_decls,
                "    var acc_g_{c}_{r}: f32 = 0.0;\n    var acc_u_{c}_{r}: f32 = 0.0;\n"
            );
        }
    }

    let mut row_col_decls = String::new();
    for r in 0..m_tile {
        let _ = writeln!(
            row_col_decls,
            "        let r{r} = min(row_base + {r}u, m_eff - 1u);"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            row_col_decls,
            "        let c{c} = min(col_base + {c}u, params.n - 1u);\n\
             \x20       let q_row_base{c} = c{c} * k_chunks;\n\
             \x20       let sb_row_base{c} = c{c} * groups_per_row;"
        );
    }

    let mut chunk_body = String::new();
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let gqw{c} = gate_q[q_row_base{c} + chunk];\n\
             \x20           let uqw{c} = up_q[q_row_base{c} + chunk];"
        );
    }
    for c in 0..n_per_sg {
        let _ = writeln!(
            chunk_body,
            "            let gsb{c} = unpack2x16float(gate_sb[sb_row_base{c} + (chunk >> 2u)]);\n\
             \x20           let usb{c} = unpack2x16float(up_sb[sb_row_base{c} + (chunk >> 2u)]);"
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = write!(
                chunk_body,
                "            var dot_g_{c}_{r}: f32 = 0.0;\n\
                 \x20           var dot_u_{c}_{r}: f32 = 0.0;\n"
            );
        }
    }
    if m_tile == 1 {
        chunk_body.push_str("            var sum_vec0 = vec4<f32>(0.0);\n");
    } else {
        for r in 0..m_tile {
            let _ = writeln!(chunk_body, "            var sum_a_{r}: f32 = 0.0;");
        }
    }

    let word_pairs = [("x", "y"), ("z", "w")];
    for (hi_usize, &(f_lo, f_hi)) in word_pairs.iter().enumerate() {
        let hi = u32::try_from(hi_usize).expect("invariant: 2 pairs");
        chunk_body.push_str("            {\n");
        if m_tile == 1 {
            let load_a = q8_a_load_pair_snippet(is_f16, "r0", hi);
            let _ = writeln!(
                chunk_body,
                "                {load_a}\n\
                 \x20               sum_vec0 = sum_vec0 + a_lo + a_hi;"
            );
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                {{\n\
                     \x20                   let gql = vec4<f32>((vec4<u32>(gqw{c}.{f_lo}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20                   let gqh = vec4<f32>((vec4<u32>(gqw{c}.{f_hi}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20                   dot_g_{c}_0 = dot_g_{c}_0 + dot(a_lo, gql) + dot(a_hi, gqh);\n\
                     \x20                   let uql = vec4<f32>((vec4<u32>(uqw{c}.{f_lo}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20                   let uqh = vec4<f32>((vec4<u32>(uqw{c}.{f_hi}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20                   dot_u_{c}_0 = dot_u_{c}_0 + dot(a_lo, uql) + dot(a_hi, uqh);\n\
                     \x20               }}\n"
                );
            }
        } else {
            for c in 0..n_per_sg {
                let _ = write!(
                    chunk_body,
                    "                let gql{c} = vec4<f32>((vec4<u32>(gqw{c}.{f_lo}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20               let gqh{c} = vec4<f32>((vec4<u32>(gqw{c}.{f_hi}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20               let uql{c} = vec4<f32>((vec4<u32>(uqw{c}.{f_lo}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n\
                     \x20               let uqh{c} = vec4<f32>((vec4<u32>(uqw{c}.{f_hi}) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu));\n"
                );
            }
            for r in 0..m_tile {
                let row_var = format!("r{r}");
                let load_a = q8_a_load_pair_snippet(is_f16, &row_var, hi);
                let _ = writeln!(
                    chunk_body,
                    "                {{\n\
                     \x20                   {load_a}\n\
                     \x20                   sum_a_{r} = sum_a_{r} + dot(a_lo + a_hi, vec4<f32>(1.0));"
                );
                for c in 0..n_per_sg {
                    let _ = write!(
                        chunk_body,
                        "                    dot_g_{c}_{r} = dot_g_{c}_{r} + dot(a_lo, gql{c}) + dot(a_hi, gqh{c});\n\
                         \x20                   dot_u_{c}_{r} = dot_u_{c}_{r} + dot(a_lo, uql{c}) + dot(a_hi, uqh{c});\n"
                    );
                }
                chunk_body.push_str("                }\n");
            }
        }
        chunk_body.push_str("            }\n");
    }
    if m_tile == 1 {
        chunk_body.push_str(
            "            let sum_a_0 = sum_vec0.x + sum_vec0.y + sum_vec0.z + sum_vec0.w;\n",
        );
    }
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let _ = write!(
                chunk_body,
                "            acc_g_{c}_{r} = fma(dot_g_{c}_{r}, gsb{c}.x, fma(sum_a_{r}, gsb{c}.y, acc_g_{c}_{r}));\n\
                 \x20           acc_u_{c}_{r} = fma(dot_u_{c}_{r}, usb{c}.x, fma(sum_a_{r}, usb{c}.y, acc_u_{c}_{r}));\n"
            );
        }
    }

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    let mut sg_store = String::new();
    let mut smem_store = String::new();
    let mut smem_step16 = String::new();
    let mut smem_step8 = String::new();
    let mut smem_step4 = String::new();
    let mut smem_step2 = String::new();
    let mut smem_write = String::new();
    let slots_per_sg = n_per_sg * m_tile;
    for c in 0..n_per_sg {
        for r in 0..m_tile {
            let local_idx = c * m_tile + r;
            let slot = format!("lane_col * {slots_per_sg}u + {local_idx}u");
            let _ = write!(
                sg_reduce,
                "    let sg_g_{c}_{r} = subgroupAdd(acc_g_{c}_{r});\n    let sg_u_{c}_{r} = subgroupAdd(acc_u_{c}_{r});\n"
            );
            let _ = write!(
                sg_store,
                "            if (col_base + {c}u < params.n && row_base + {r}u < m_eff) {{\n\
                 \x20               let silu_g = select(sg_g_{c}_{r} / (1.0 + exp(-sg_g_{c}_{r})), 0.0, sg_g_{c}_{r} < -80.0);\n\
                 \x20               out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(silu_g * sg_u_{c}_{r});\n\
                 \x20           }}\n"
            );
            let _ = write!(
                smem_store,
                "    smem_g[{slot}][tid] = acc_g_{c}_{r};\n    smem_u[{slot}][tid] = acc_u_{c}_{r};\n"
            );
            let _ = writeln!(
                smem_step16,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 16u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 16u];"
            );
            let _ = writeln!(
                smem_step8,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 8u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 8u];"
            );
            let _ = writeln!(
                smem_step4,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 4u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 4u];"
            );
            let _ = writeln!(
                smem_step2,
                "        smem_g[{slot}][tid] += smem_g[{slot}][tid + 2u]; smem_u[{slot}][tid] += smem_u[{slot}][tid + 2u];"
            );
            let _ = write!(
                smem_write,
                "        if ((col_base + {c}u) < params.n && (row_base + {r}u) < m_eff) {{\n\
                 \x20           let g = smem_g[{slot}][0] + smem_g[{slot}][1];\n\
                 \x20           let u = smem_u[{slot}][0] + smem_u[{slot}][1];\n\
                 \x20           let silu_g = select(g / (1.0 + exp(-g)), 0.0, g < -80.0);\n\
                 \x20           out[(row_base + {r}u) * params.n + (col_base + {c}u)] = {ty}(silu_g * u);\n\
                 \x20       }}\n"
            );
        }
    }
    let smem_reduce = format!(
        "{smem_store}\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 16u) {{\n\
         {smem_step16}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 8u) {{\n\
         {smem_step8}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 4u) {{\n\
         {smem_step4}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid < 2u) {{\n\
         {smem_step2}\
         \x20   }}\n\
         \x20   workgroupBarrier();\n\
         \x20   if (tid == 0u) {{\n\
         {smem_write}\
         \x20   }}\n"
    );

    let smem_rows = wg_y_threads * slots_per_sg;
    let smem_str = format!(
        "var<workgroup> smem_g: array<array<f32, 32>, {smem_rows}>;\n\
         var<workgroup> smem_u: array<array<f32, 32>, {smem_rows}>;\n\n"
    );
    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups && fixed_32_sg {
        (
            String::new(),
            "",
            format!(
                "{sg_reduce}\
                 \x20   if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20   }}\n"
            ),
        )
    } else if use_subgroups {
        (
            smem_str,
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (smem_str, "", smem_reduce)
    };

    let active_binding = if has_active_count {
        "@group(0) @binding(7) var<storage, read> active_count: array<u32>;\n"
    } else {
        ""
    };
    let m_eff_expr = if has_active_count {
        "min(active_count[0], params.m)"
    } else {
        "params.m"
    };
    let cols_per_wg = wg_y_threads * n_per_sg;
    format!(
        r#"{prelude}
struct Q4MatmulMeta {{
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}}

@group(0) @binding(0) var<uniform> params: Q4MatmulMeta;
{a_binding}
@group(0) @binding(2) var<storage, read> gate_q: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> gate_sb: array<u32>;
@group(0) @binding(4) var<storage, read> up_q: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> up_sb: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<{ty}>;
{active_binding}
{smem_decl}@compute @workgroup_size(32, {wg_y_threads}, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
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
    let k_chunks = params.k >> 4u;
    let groups_per_row = params.k >> 6u;
    {k_a_stride_expr}

{acc_decls}    if (col_base < params.n) {{
{row_col_decls}        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
{chunk_body}        }}
    }}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q8_matmul<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    q_weights: &WgpuBuffer<u32>,
    scales_biases: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    dispatch_q8_matmul_opt(device, a, q_weights, scales_biases, out, m, n, k, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_q8_matmul_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    q_weights: &WgpuBuffer<u32>,
    scales_biases: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    ensure_f16_supported::<T>(device, "q8_matmul")?;
    validate_q8_matmul_shapes(
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        out.len(),
        m,
        n,
        k,
    )?;
    if a.aliases(out) || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw()) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q8_matmul output buffer must not alias activation or active_count buffer"
                .to_string(),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (m_tile, n_per_sg, wg_y_threads) = select_matmul_tiling(m);
    let has_active_count = indirect_active_count.is_some();
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q8_matmul active_count buffer must have len >= 4".to_string(),
        });
    }
    let cols_per_wg = (n_per_sg * wg_y_threads) as usize;
    let wg_x = to_u32(n.div_ceil(cols_per_wg), "q8_matmul workgroups_x")?;
    let wg_y = to_u32(m.div_ceil(m_tile as usize), "q8_matmul workgroups_y")?;
    if wg_x > MAX_WORKGROUPS_PER_DIM || wg_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "q8_matmul grid ({wg_x}, {wg_y}, 1) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::FlashDecodePaged
    } else {
        DynamicLayoutKind::Q4Matmul
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    let cfg_bits =
        (u32::from(has_active_count) << 12) | (m_tile << 8) | (n_per_sg << 5) | (wg_y_threads << 2);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_mode = if fixed_32_sg { 2 } else { 1 };
        let sg_key = (
            TypeId::of::<Q8MatmulKernel>(),
            TypeId::of::<T>(),
            cfg_bits | sg_mode,
        );
        if let Ok(p) =
            try_cached_pipeline_with_layout(device, sg_key, "hephaestus-q8-matmul-sg", bgl, || {
                q8_matmul_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    true,
                    fixed_32_sg,
                    has_active_count,
                )
            })
        {
            p
        } else {
            let fb_key = (TypeId::of::<Q8MatmulKernel>(), TypeId::of::<T>(), cfg_bits);
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q8-matmul", bgl, || {
                q8_matmul_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    false,
                    false,
                    has_active_count,
                )
            })
        }
    } else {
        let fb_key = (TypeId::of::<Q8MatmulKernel>(), TypeId::of::<T>(), cfg_bits);
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q8-matmul", bgl, || {
            q8_matmul_shader::<T>(
                is_f16,
                m_tile,
                n_per_sg,
                wg_y_threads,
                false,
                false,
                has_active_count,
            )
        })
    };

    let meta = Q4MatmulMeta {
        m: to_u32(m, "q8_matmul m")?,
        n: to_u32(n, "q8_matmul n")?,
        k: to_u32(k, "q8_matmul k")?,
        _pad: 0,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bind_group = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q8-matmul-active-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (q_weights.raw(), None),
                (scales_biases.raw(), None),
                (out.raw(), None),
                (active_count.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q8-matmul-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (q_weights.raw(), None),
                (scales_biases.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    };

    device.submit_pass_or_batch_retained(
        if has_active_count {
            "hephaestus-q8-matmul-active"
        } else {
            "hephaestus-q8-matmul"
        },
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q8_gate_up_swiglu<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    gate_q: &WgpuBuffer<u32>,
    gate_sb: &WgpuBuffer<u32>,
    up_q: &WgpuBuffer<u32>,
    up_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    dispatch_q8_gate_up_swiglu_opt(device, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_q8_gate_up_swiglu_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    gate_q: &WgpuBuffer<u32>,
    gate_sb: &WgpuBuffer<u32>,
    up_q: &WgpuBuffer<u32>,
    up_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    ensure_f16_supported::<T>(device, "q8_gate_up_swiglu")?;
    validate_q8_gate_up_swiglu_shapes(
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
    if a.aliases(out) || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw()) {
        return Err(HephaestusError::InvalidConfiguration {
            message:
                "q8_gate_up_swiglu output buffer must not alias activation or active_count buffer"
                    .to_string(),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let has_active_count = indirect_active_count.is_some();
    let required_storage = if has_active_count { 7 } else { 6 };
    let max_storage = device.limits().max_storage_buffers_per_shader_stage;
    if max_storage < required_storage {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "q8_gate_up_swiglu requires max_storage_buffers_per_shader_stage >= {required_storage}, device has {max_storage}"
            ),
        });
    }
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q8_gate_up_swiglu active_count buffer must have len >= 4".to_string(),
        });
    }
    let (m_tile, n_per_sg, wg_y_threads) = select_swiglu_tiling(m);
    let cols_per_wg = (n_per_sg * wg_y_threads) as usize;
    let wg_x = to_u32(n.div_ceil(cols_per_wg), "q8_gate_up_swiglu workgroups_x")?;
    let wg_y = to_u32(
        m.div_ceil(m_tile as usize),
        "q8_gate_up_swiglu workgroups_y",
    )?;
    if wg_x > MAX_WORKGROUPS_PER_DIM || wg_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "q8_gate_up_swiglu grid ({wg_x}, {wg_y}, 1) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::FlashDecodePagedTwoTier
    } else {
        DynamicLayoutKind::Q4GateUpSwiGlu
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    let cfg_bits =
        (u32::from(has_active_count) << 12) | (m_tile << 8) | (n_per_sg << 5) | (wg_y_threads << 2);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_mode = if fixed_32_sg { 2 } else { 1 };
        let sg_key = (
            TypeId::of::<Q8GateUpSwiGluKernel>(),
            TypeId::of::<T>(),
            cfg_bits | sg_mode,
        );
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            sg_key,
            "hephaestus-q8-gate-up-swiglu-sg",
            bgl,
            || {
                q8_gate_up_swiglu_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    true,
                    fixed_32_sg,
                    has_active_count,
                )
            },
        ) {
            p
        } else {
            let fb_key = (
                TypeId::of::<Q8GateUpSwiGluKernel>(),
                TypeId::of::<T>(),
                cfg_bits,
            );
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q8-gate-up-swiglu", bgl, || {
                q8_gate_up_swiglu_shader::<T>(
                    is_f16,
                    m_tile,
                    n_per_sg,
                    wg_y_threads,
                    false,
                    false,
                    has_active_count,
                )
            })
        }
    } else {
        let fb_key = (
            TypeId::of::<Q8GateUpSwiGluKernel>(),
            TypeId::of::<T>(),
            cfg_bits,
        );
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q8-gate-up-swiglu", bgl, || {
            q8_gate_up_swiglu_shader::<T>(
                is_f16,
                m_tile,
                n_per_sg,
                wg_y_threads,
                false,
                false,
                has_active_count,
            )
        })
    };

    let meta = Q4MatmulMeta {
        m: to_u32(m, "q8_gate_up_swiglu m")?,
        n: to_u32(n, "q8_gate_up_swiglu n")?,
        k: to_u32(k, "q8_gate_up_swiglu k")?,
        _pad: 0,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bind_group = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q8-gate-up-swiglu-active-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (gate_q.raw(), None),
                (gate_sb.raw(), None),
                (up_q.raw(), None),
                (up_sb.raw(), None),
                (out.raw(), None),
                (active_count.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q8-gate-up-swiglu-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (gate_q.raw(), None),
                (gate_sb.raw(), None),
                (up_q.raw(), None),
                (up_sb.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    };

    device.submit_pass_or_batch_retained(
        if has_active_count {
            "hephaestus-q8-gate-up-swiglu-active"
        } else {
            "hephaestus-q8-gate-up-swiglu"
        },
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        },
    )
}

/// WGPU device marker implementing [`hephaestus_core::QuantizedMatmulOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuQuantizedMatmulOps;

macro_rules! impl_wgpu_q4_ops {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl QuantizedMatmulOps<WgpuDevice, $ty> for WgpuQuantizedMatmulOps {
                fn q4_matmul_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    q_weights: &WgpuBuffer<u32>,
                    scales_biases: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    dispatch_q4_matmul(device, a, q_weights, scales_biases, out, m, n, k)
                }

                fn q4_gate_up_swiglu_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    gate_q: &WgpuBuffer<u32>,
                    gate_sb: &WgpuBuffer<u32>,
                    up_q: &WgpuBuffer<u32>,
                    up_sb: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    dispatch_q4_gate_up_swiglu(
                        device, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k,
                    )
                }

                fn q8_matmul_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    q_weights: &WgpuBuffer<u32>,
                    scales_biases: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    dispatch_q8_matmul(device, a, q_weights, scales_biases, out, m, n, k)
                }

                fn q8_gate_up_swiglu_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    gate_q: &WgpuBuffer<u32>,
                    gate_sb: &WgpuBuffer<u32>,
                    up_q: &WgpuBuffer<u32>,
                    up_sb: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    dispatch_q8_gate_up_swiglu(
                        device, a, gate_q, gate_sb, up_q, up_sb, out, m, n, k,
                    )
                }

                fn q4_moe_gate_up_swiglu_indexed_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    expert_indices: &WgpuBuffer<u32>,
                    gate_q: &WgpuBuffer<u32>,
                    gate_sb: &WgpuBuffer<u32>,
                    up_q: &WgpuBuffer<u32>,
                    up_sb: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    crate::application::moe_quant_seam::dispatch_moe_gate_up_swiglu_indexed(
                        device,
                        false,
                        a,
                        expert_indices,
                        gate_q,
                        gate_sb,
                        up_q,
                        up_sb,
                        out,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                    )
                }

                fn q4_moe_down_reduce_indexed_into(
                    &self,
                    device: &WgpuDevice,
                    mlp_in: &WgpuBuffer<$ty>,
                    expert_indices: &WgpuBuffer<u32>,
                    expert_weights: &WgpuBuffer<f32>,
                    down_q: &WgpuBuffer<u32>,
                    down_sb: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                    accumulate: bool,
                ) -> Result<()> {
                    crate::application::moe_quant_seam::dispatch_moe_down_reduce_indexed(
                        device,
                        false,
                        mlp_in,
                        expert_indices,
                        expert_weights,
                        down_q,
                        down_sb,
                        out,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                        accumulate,
                    )
                }

                fn q8_moe_gate_up_swiglu_indexed_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    expert_indices: &WgpuBuffer<u32>,
                    gate_q: &WgpuBuffer<u32>,
                    gate_sb: &WgpuBuffer<u32>,
                    up_q: &WgpuBuffer<u32>,
                    up_sb: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                ) -> Result<()> {
                    crate::application::moe_quant_seam::dispatch_moe_gate_up_swiglu_indexed(
                        device,
                        true,
                        a,
                        expert_indices,
                        gate_q,
                        gate_sb,
                        up_q,
                        up_sb,
                        out,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                    )
                }

                fn q8_moe_down_reduce_indexed_into(
                    &self,
                    device: &WgpuDevice,
                    mlp_in: &WgpuBuffer<$ty>,
                    expert_indices: &WgpuBuffer<u32>,
                    expert_weights: &WgpuBuffer<f32>,
                    down_q: &WgpuBuffer<u32>,
                    down_sb: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    num_experts: usize,
                    top_k: usize,
                    n: usize,
                    k: usize,
                    accumulate: bool,
                ) -> Result<()> {
                    crate::application::moe_quant_seam::dispatch_moe_down_reduce_indexed(
                        device,
                        true,
                        mlp_in,
                        expert_indices,
                        expert_weights,
                        down_q,
                        down_sb,
                        out,
                        m,
                        num_experts,
                        top_k,
                        n,
                        k,
                        accumulate,
                    )
                }

                fn q4_matmul_head_masked_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    q_weights: &WgpuBuffer<u32>,
                    scales_biases: &WgpuBuffer<u32>,
                    head_weights: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                ) -> Result<()> {
                    crate::application::moe_quant_seam::dispatch_matmul_head_masked(
                        device,
                        false,
                        a,
                        q_weights,
                        scales_biases,
                        head_weights,
                        out,
                        m,
                        n,
                        k,
                        n_heads,
                        d_head,
                        mask_output_heads,
                    )
                }

                fn q8_matmul_head_masked_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    q_weights: &WgpuBuffer<u32>,
                    scales_biases: &WgpuBuffer<u32>,
                    head_weights: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    m: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                ) -> Result<()> {
                    crate::application::moe_quant_seam::dispatch_matmul_head_masked(
                        device,
                        true,
                        a,
                        q_weights,
                        scales_biases,
                        head_weights,
                        out,
                        m,
                        n,
                        k,
                        n_heads,
                        d_head,
                        mask_output_heads,
                    )
                }
            }
        )+
    };
}

impl_wgpu_q4_ops!(f32, F16);

#[cfg(test)]
mod tests {
    use super::*;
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
    fn q4_q8_active_row_shaders_validate_under_naga() {
        for m_tile in [1, 4] {
            for has_active in [false, true] {
                for (use_sg, fixed_32) in [(false, false), (true, false), (true, true)] {
                    validate_wgsl(
                        &q4_matmul_shader::<f32>(false, m_tile, 2, 4, use_sg, fixed_32, has_active),
                        "q4_matmul_f32",
                        use_sg,
                    );
                    validate_wgsl(
                        &q4_matmul_shader::<F16>(true, m_tile, 2, 4, use_sg, fixed_32, has_active),
                        "q4_matmul_f16",
                        use_sg,
                    );
                    validate_wgsl(
                        &q4_gate_up_swiglu_shader::<F16>(
                            true, m_tile, 1, 4, use_sg, fixed_32, has_active,
                        ),
                        "q4_swiglu_f16",
                        use_sg,
                    );
                    validate_wgsl(
                        &q8_matmul_shader::<F16>(true, m_tile, 2, 4, use_sg, fixed_32, has_active),
                        "q8_matmul_f16",
                        use_sg,
                    );
                    validate_wgsl(
                        &q8_gate_up_swiglu_shader::<F16>(
                            true, m_tile, 1, 4, use_sg, fixed_32, has_active,
                        ),
                        "q8_swiglu_f16",
                        use_sg,
                    );
                    validate_wgsl(
                        &q8_gate_up_swiglu_shader::<f32>(
                            false, m_tile, 1, 4, use_sg, fixed_32, has_active,
                        ),
                        "q8_swiglu_f32",
                        use_sg,
                    );
                }
            }
        }
    }
}
