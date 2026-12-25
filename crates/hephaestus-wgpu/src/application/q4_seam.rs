//! WGPU implementation of [`hephaestus_core::QuantizedMatmulOps`] for affine
//! 4-bit group-64 (`Q4Group64`) weights with `f32` and `eunomia::F16`
//! activations.
//!
//! Each group of 64 weights along `K` occupies 8 `u32` words (two 16-byte
//! `vec4<u32>` loads) in `q_weights` plus 1 `u32` word packing
//! `(scale_f16, bias_f16)` in `scales_biases` (`4.50` bits/weight = `0.5625`
//! bytes/weight, 3.56× smaller than `F16`).
//!
//! Multi-row register tiling (`m_tile in {1, 4, 8}`) loads quantized weights
//! **once** per tile of up to 8 input rows, eliminating bandwidth amplification
//! during speculative decoding verification and accelerating Q4 prefill.

use std::any::TypeId;
use std::fmt::Write as _;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, QuantizedMatmulOps, Result, Wgsl,
    validate_q4_gate_up_swiglu_shapes, validate_q4_matmul_shapes,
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

fn a_load_snippet(is_f16: bool, row_expr: &str, wi: u32) -> String {
    if is_f16 {
        format!(
            "let a_raw = a[({row_expr}) * k_a_stride + chunk * 4u + {wi}u];\n\
             \x20                   let a_lo = vec4<f32>(unpack2x16float(a_raw.x), unpack2x16float(a_raw.y));\n\
             \x20                   let a_hi = vec4<f32>(unpack2x16float(a_raw.z), unpack2x16float(a_raw.w));"
        )
    } else {
        let base_lo = wi * 2;
        let base_hi = wi * 2 + 1;
        format!(
            "let a_lo = a[({row_expr}) * k_a_stride + chunk * 8u + {base_lo}u];\n\
             \x20                   let a_hi = a[({row_expr}) * k_a_stride + chunk * 8u + {base_hi}u];"
        )
    }
}

fn q4_matmul_shader<T: DialectScalar<Wgsl>>(
    is_f16: bool,
    m_tile: u32,
    use_subgroups: bool,
    fixed_32_sg: bool,
) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<u32>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let k_a_stride_expr = if is_f16 {
        "let k_a_stride = params.k >> 3u;"
    } else {
        "let k_a_stride = params.k >> 2u;"
    };

    let mut acc_decls = String::new();
    for r in 0..m_tile {
        let _ = writeln!(acc_decls, "    var acc{r}: f32 = 0.0;");
    }

    let mut chunk_body = String::new();
    for r in 0..m_tile {
        let _ = write!(
            chunk_body,
            "            var dot{r}: f32 = 0.0;\n            var sum{r}: f32 = 0.0;\n"
        );
    }
    let word_fields = ["x", "y", "z", "w"];
    for (wi_usize, field) in word_fields.iter().enumerate() {
        let wi = u32::try_from(wi_usize).expect("invariant: 4 words");
        let _ = write!(
            chunk_body,
            "            {{\n\
             \x20               let w = qw.{field};\n\
             \x20               let ql = vec4<f32>(f32(w & 0xFu), f32((w >> 4u) & 0xFu), f32((w >> 8u) & 0xFu), f32((w >> 12u) & 0xFu));\n\
             \x20               let qh = vec4<f32>(f32((w >> 16u) & 0xFu), f32((w >> 20u) & 0xFu), f32((w >> 24u) & 0xFu), f32((w >> 28u) & 0xFu));\n"
        );
        for r in 0..m_tile {
            let row_expr = if m_tile == 1 {
                "row_base".to_string()
            } else {
                format!("row_base + {r}u")
            };
            let load_a = a_load_snippet(is_f16, &row_expr, wi);
            if m_tile == 1 {
                let _ = write!(
                    chunk_body,
                    "                {load_a}\n\
                     \x20               dot0 = dot0 + dot(a_lo, ql) + dot(a_hi, qh);\n\
                     \x20               sum0 = sum0 + a_lo.x + a_lo.y + a_lo.z + a_lo.w + a_hi.x + a_hi.y + a_hi.z + a_hi.w;\n"
                );
            } else {
                let _ = write!(
                    chunk_body,
                    "                if ({row_expr} < params.m) {{\n\
                     \x20                   {load_a}\n\
                     \x20                   dot{r} = dot{r} + dot(a_lo, ql) + dot(a_hi, qh);\n\
                     \x20                   sum{r} = sum{r} + a_lo.x + a_lo.y + a_lo.z + a_lo.w + a_hi.x + a_hi.y + a_hi.z + a_hi.w;\n\
                     \x20               }}\n"
                );
            }
        }
        chunk_body.push_str("            }\n");
    }
    for r in 0..m_tile {
        let _ = writeln!(
            chunk_body,
            "            acc{r} = fma(dot{r}, sb.x, fma(sum{r}, sb.y, acc{r}));"
        );
    }

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    let mut sg_store = String::new();
    let mut smem_reduce = String::new();
    for r in 0..m_tile {
        let _ = writeln!(sg_reduce, "    let sg_sum{r} = subgroupAdd(acc{r});");
        let _ = write!(
            sg_store,
            "            if (row_base + {r}u < params.m) {{\n\
             \x20               out[(row_base + {r}u) * params.n + col] = {ty}(sg_sum{r});\n\
             \x20           }}\n"
        );
        let _ = write!(
            smem_reduce,
            "    smem[lane_col][tid] = acc{r};\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 16u) {{ smem[lane_col][tid] = smem[lane_col][tid] + smem[lane_col][tid + 16u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 8u) {{ smem[lane_col][tid] = smem[lane_col][tid] + smem[lane_col][tid + 8u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 4u) {{ smem[lane_col][tid] = smem[lane_col][tid] + smem[lane_col][tid + 4u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 2u) {{ smem[lane_col][tid] = smem[lane_col][tid] + smem[lane_col][tid + 2u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid == 0u && col < params.n && (row_base + {r}u) < params.m) {{\n\
             \x20       out[(row_base + {r}u) * params.n + col] = {ty}(smem[lane_col][0] + smem[lane_col][1]);\n\
             \x20   }}\n\
             \x20   workgroupBarrier();\n"
        );
    }

    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups && fixed_32_sg {
        (
            "",
            "",
            format!(
                "{sg_reduce}\
                 \x20   if (tid == 0u && col < params.n) {{\n\
                 {sg_store}\
                 \x20   }}\n"
            ),
        )
    } else if use_subgroups {
        (
            "var<workgroup> smem: array<array<f32, 32>, 4>;\n\n",
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u && col < params.n) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (
            "var<workgroup> smem: array<array<f32, 32>, 4>;\n\n",
            "",
            smem_reduce,
        )
    };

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

{smem_decl}@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wid.x * 4u + lane_col;
    let row_base = wid.y * {m_tile}u;
    let k_chunks = params.k >> 5u;
    let groups_per_row = params.k >> 6u;
    {k_a_stride_expr}

{acc_decls}    if (col < params.n && row_base < params.m) {{
        let q_row_base = col * k_chunks;
        let sb_row_base = col * groups_per_row;
        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
            let qw = q_weights[q_row_base + chunk];
            let sb = unpack2x16float(scales_biases[sb_row_base + (chunk >> 1u)]);
{chunk_body}        }}
    }}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

fn q4_gate_up_swiglu_shader<T: DialectScalar<Wgsl>>(
    is_f16: bool,
    m_tile: u32,
    use_subgroups: bool,
    fixed_32_sg: bool,
) -> String {
    let a_binding = if is_f16 {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<u32>>;"
    } else {
        "@group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;"
    };
    let k_a_stride_expr = if is_f16 {
        "let k_a_stride = params.k >> 3u;"
    } else {
        "let k_a_stride = params.k >> 2u;"
    };

    let mut acc_decls = String::new();
    for r in 0..m_tile {
        let _ = write!(
            acc_decls,
            "    var acc_g{r}: f32 = 0.0;\n    var acc_u{r}: f32 = 0.0;\n"
        );
    }

    let mut chunk_body = String::new();
    for r in 0..m_tile {
        let _ = write!(
            chunk_body,
            "            var dot_g{r}: f32 = 0.0;\n\
             \x20           var dot_u{r}: f32 = 0.0;\n\
             \x20           var sum_a{r}: f32 = 0.0;\n"
        );
    }
    let word_fields = ["x", "y", "z", "w"];
    for (wi_usize, field) in word_fields.iter().enumerate() {
        let wi = u32::try_from(wi_usize).expect("invariant: 4 words");
        let _ = write!(
            chunk_body,
            "            {{\n\
             \x20               let gw = gqw.{field};\n\
             \x20               let uw = uqw.{field};\n\
             \x20               let gql = vec4<f32>(f32(gw & 0xFu), f32((gw >> 4u) & 0xFu), f32((gw >> 8u) & 0xFu), f32((gw >> 12u) & 0xFu));\n\
             \x20               let gqh = vec4<f32>(f32((gw >> 16u) & 0xFu), f32((gw >> 20u) & 0xFu), f32((gw >> 24u) & 0xFu), f32((gw >> 28u) & 0xFu));\n\
             \x20               let uql = vec4<f32>(f32(uw & 0xFu), f32((uw >> 4u) & 0xFu), f32((uw >> 8u) & 0xFu), f32((uw >> 12u) & 0xFu));\n\
             \x20               let uqh = vec4<f32>(f32((uw >> 16u) & 0xFu), f32((uw >> 20u) & 0xFu), f32((uw >> 24u) & 0xFu), f32((uw >> 28u) & 0xFu));\n"
        );
        for r in 0..m_tile {
            let row_expr = if m_tile == 1 {
                "row_base".to_string()
            } else {
                format!("row_base + {r}u")
            };
            let load_a = a_load_snippet(is_f16, &row_expr, wi);
            if m_tile == 1 {
                let _ = write!(
                    chunk_body,
                    "                {load_a}\n\
                     \x20               dot_g0 = dot_g0 + dot(a_lo, gql) + dot(a_hi, gqh);\n\
                     \x20               dot_u0 = dot_u0 + dot(a_lo, uql) + dot(a_hi, uqh);\n\
                     \x20               sum_a0 = sum_a0 + a_lo.x + a_lo.y + a_lo.z + a_lo.w + a_hi.x + a_hi.y + a_hi.z + a_hi.w;\n"
                );
            } else {
                let _ = write!(
                    chunk_body,
                    "                if ({row_expr} < params.m) {{\n\
                     \x20                   {load_a}\n\
                     \x20                   dot_g{r} = dot_g{r} + dot(a_lo, gql) + dot(a_hi, gqh);\n\
                     \x20                   dot_u{r} = dot_u{r} + dot(a_lo, uql) + dot(a_hi, uqh);\n\
                     \x20                   sum_a{r} = sum_a{r} + a_lo.x + a_lo.y + a_lo.z + a_lo.w + a_hi.x + a_hi.y + a_hi.z + a_hi.w;\n\
                     \x20               }}\n"
                );
            }
        }
        chunk_body.push_str("            }\n");
    }
    for r in 0..m_tile {
        let _ = write!(
            chunk_body,
            "            acc_g{r} = fma(dot_g{r}, gsb.x, fma(sum_a{r}, gsb.y, acc_g{r}));\n\
             \x20           acc_u{r} = fma(dot_u{r}, usb.x, fma(sum_a{r}, usb.y, acc_u{r}));\n"
        );
    }

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    let mut sg_store = String::new();
    let mut smem_reduce = String::new();
    for r in 0..m_tile {
        let _ = write!(
            sg_reduce,
            "    let sg_g{r} = subgroupAdd(acc_g{r});\n    let sg_u{r} = subgroupAdd(acc_u{r});\n"
        );
        let _ = write!(
            sg_store,
            "            if (row_base + {r}u < params.m) {{\n\
             \x20               let silu_g = select(sg_g{r} / (1.0 + exp(-sg_g{r})), 0.0, sg_g{r} < -80.0);\n\
             \x20               out[(row_base + {r}u) * params.n + col] = {ty}(silu_g * sg_u{r});\n\
             \x20           }}\n"
        );
        let _ = write!(
            smem_reduce,
            "    smem_g[lane_col][tid] = acc_g{r};\n\
             \x20   smem_u[lane_col][tid] = acc_u{r};\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 16u) {{ smem_g[lane_col][tid] += smem_g[lane_col][tid + 16u]; smem_u[lane_col][tid] += smem_u[lane_col][tid + 16u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 8u) {{ smem_g[lane_col][tid] += smem_g[lane_col][tid + 8u]; smem_u[lane_col][tid] += smem_u[lane_col][tid + 8u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 4u) {{ smem_g[lane_col][tid] += smem_g[lane_col][tid + 4u]; smem_u[lane_col][tid] += smem_u[lane_col][tid + 4u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid < 2u) {{ smem_g[lane_col][tid] += smem_g[lane_col][tid + 2u]; smem_u[lane_col][tid] += smem_u[lane_col][tid + 2u]; }}\n\
             \x20   workgroupBarrier();\n\
             \x20   if (tid == 0u && col < params.n && (row_base + {r}u) < params.m) {{\n\
             \x20       let g = smem_g[lane_col][0] + smem_g[lane_col][1];\n\
             \x20       let u = smem_u[lane_col][0] + smem_u[lane_col][1];\n\
             \x20       let silu_g = select(g / (1.0 + exp(-g)), 0.0, g < -80.0);\n\
             \x20       out[(row_base + {r}u) * params.n + col] = {ty}(silu_g * u);\n\
             \x20   }}\n\
             \x20   workgroupBarrier();\n"
        );
    }

    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups && fixed_32_sg {
        (
            "",
            "",
            format!(
                "{sg_reduce}\
                 \x20   if (tid == 0u && col < params.n) {{\n\
                 {sg_store}\
                 \x20   }}\n"
            ),
        )
    } else if use_subgroups {
        (
            "var<workgroup> smem_g: array<array<f32, 32>, 4>;\nvar<workgroup> smem_u: array<array<f32, 32>, 4>;\n\n",
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u && col < params.n) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (
            "var<workgroup> smem_g: array<array<f32, 32>, 4>;\nvar<workgroup> smem_u: array<array<f32, 32>, 4>;\n\n",
            "",
            smem_reduce,
        )
    };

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

{smem_decl}@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wid.x * 4u + lane_col;
    let row_base = wid.y * {m_tile}u;
    let k_chunks = params.k >> 5u;
    let groups_per_row = params.k >> 6u;
    {k_a_stride_expr}

{acc_decls}    if (col < params.n && row_base < params.m) {{
        let q_row_base = col * k_chunks;
        let sb_row_base = col * groups_per_row;
        for (var chunk: u32 = tid; chunk < k_chunks; chunk = chunk + 32u) {{
            let gqw = gate_q[q_row_base + chunk];
            let gsb = unpack2x16float(gate_sb[sb_row_base + (chunk >> 1u)]);
            let uqw = up_q[q_row_base + chunk];
            let usb = unpack2x16float(up_sb[sb_row_base + (chunk >> 1u)]);
{chunk_body}        }}
    }}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

fn select_m_tile(m: usize) -> u32 {
    if m <= 1 {
        1
    } else if m <= 4 {
        4
    } else {
        8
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
    if a.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q4_matmul output buffer must not alias activation buffer".to_string(),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let m_tile = select_m_tile(m);
    let wg_x = to_u32(n.div_ceil(4), "q4_matmul workgroups_x")?;
    let wg_y = to_u32(m.div_ceil(m_tile as usize), "q4_matmul workgroups_y")?;
    if wg_x > MAX_WORKGROUPS_PER_DIM || wg_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "q4_matmul grid ({wg_x}, {wg_y}, 1) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Q4Matmul);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_mode = if fixed_32_sg { 2 } else { 1 };
        let sg_key = (
            TypeId::of::<Q4MatmulKernel>(),
            TypeId::of::<T>(),
            (m_tile << 2) | sg_mode,
        );
        if let Ok(p) =
            try_cached_pipeline_with_layout(device, sg_key, "hephaestus-q4-matmul-sg", bgl, || {
                q4_matmul_shader::<T>(is_f16, m_tile, true, fixed_32_sg)
            })
        {
            p
        } else {
            let fb_key = (
                TypeId::of::<Q4MatmulKernel>(),
                TypeId::of::<T>(),
                m_tile << 2,
            );
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-matmul", bgl, || {
                q4_matmul_shader::<T>(is_f16, m_tile, false, false)
            })
        }
    } else {
        let fb_key = (
            TypeId::of::<Q4MatmulKernel>(),
            TypeId::of::<T>(),
            m_tile << 2,
        );
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-matmul", bgl, || {
            q4_matmul_shader::<T>(is_f16, m_tile, false, false)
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
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::Q4Matmul,
        "hephaestus-q4-matmul-bg",
        &[
            (u_buf, u_size),
            (a.raw(), None),
            (q_weights.raw(), None),
            (scales_biases.raw(), None),
            (out.raw(), None),
        ],
        cacheable,
    );

    device.submit_pass_or_batch_retained(
        "hephaestus-q4-matmul",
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
    if a.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q4_gate_up_swiglu output buffer must not alias activation buffer".to_string(),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let m_tile = select_m_tile(m);
    let wg_x = to_u32(n.div_ceil(4), "q4_gate_up_swiglu workgroups_x")?;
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
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Q4GateUpSwiGlu);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_mode = if fixed_32_sg { 2 } else { 1 };
        let sg_key = (
            TypeId::of::<Q4GateUpSwiGluKernel>(),
            TypeId::of::<T>(),
            (m_tile << 2) | sg_mode,
        );
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            sg_key,
            "hephaestus-q4-gate-up-swiglu-sg",
            bgl,
            || q4_gate_up_swiglu_shader::<T>(is_f16, m_tile, true, fixed_32_sg),
        ) {
            p
        } else {
            let fb_key = (
                TypeId::of::<Q4GateUpSwiGluKernel>(),
                TypeId::of::<T>(),
                m_tile << 2,
            );
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-gate-up-swiglu", bgl, || {
                q4_gate_up_swiglu_shader::<T>(is_f16, m_tile, false, false)
            })
        }
    } else {
        let fb_key = (
            TypeId::of::<Q4GateUpSwiGluKernel>(),
            TypeId::of::<T>(),
            m_tile << 2,
        );
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q4-gate-up-swiglu", bgl, || {
            q4_gate_up_swiglu_shader::<T>(is_f16, m_tile, false, false)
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
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::Q4GateUpSwiGlu,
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
    );

    device.submit_pass_or_batch_retained(
        "hephaestus-q4-gate-up-swiglu",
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
            }
        )+
    };
}

impl_wgpu_q4_ops!(f32, F16);
