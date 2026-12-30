//! Matrix-multiplication dispatch, `M <= 4` GEMV fast paths, and 3D batched matmul.

use super::dispatch::{stage_binary_op_layouts, validate_binary_op_operands};
use super::layout::{
    BatchedMatmulKernel, GemvRowMajorKernel, GemvTransposedScalarKernel, GemvTransposedVec4Kernel,
    GemvTransposedVec8Kernel, GpuBatchedMatrixLayout, GpuBatchedMatrixLayouts, MatmulKernel,
    TiledBatchedMatmul32Kernel, TiledBatchedMatmul64Kernel, TiledMatmul32Kernel,
    TiledMatmul64Kernel,
};
use super::matmul_tiled::{
    TiledLoadMode, select_a_load_mode, select_b_load_mode, tiled_matmul_32x32_shader_source,
    tiled_matmul_64x64_shader_source,
};
use super::scalars::MatmulZero;
use crate::application::pipeline::{
    MAX_WORKGROUPS_PER_DIM, cached_pipeline_with_layout, try_cached_pipeline_with_layout,
};
use crate::application::strided::{StridedOperand, map_layout_err, to_i32, to_u32};
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use eunomia::{F16, Pod};
use hephaestus_core::{
    ComputeDevice, DeviceFeature, DialectScalar, HephaestusError, Result, Wgsl,
    ceiling_quotient_source,
};
use leto::Layout;
use std::any::TypeId;
use std::fmt::Write as _;

const GEMV_MAX_ROWS: usize = 4;
const GEMV_TRANSPOSED_MAX_ROWS: usize = 8;
const GEMV_MIN_K: usize = 64;

fn matmul_shader_source<T: MatmulZero>() -> String {
    format!(
        r#"{prelude}
struct MatrixLayout {{
    shape: vec2<u32>,
    strides: vec2<i32>,
    offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

struct MatrixLayouts {{
    a: MatrixLayout,
    b: MatrixLayout,
    c: MatrixLayout,
}}

@group(0) @binding(0) var<storage, read> a: array<{ty}>;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> c: array<{ty}>;
@group(0) @binding(3) var<uniform> layouts: MatrixLayouts;

var<workgroup> A_shared: array<array<{ty}, 16>, 16>;
var<workgroup> B_shared: array<array<{ty}, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let a_layout = layouts.a;
    let b_layout = layouts.b;
    let c_layout = layouts.c;
    let row = global_id.y;
    let col = global_id.x;
    let local_row = local_id.y;
    let local_col = local_id.x;

    let m = a_layout.shape.x;
    let k = a_layout.shape.y;
    let n = b_layout.shape.y;

    let stride_a_row = a_layout.strides.x;
    let stride_a_col = a_layout.strides.y;
    let stride_b_row = b_layout.strides.x;
    let stride_b_col = b_layout.strides.y;

    var sum: {acc_ty} = {acc_ty}({zero});
    let num_tiles = {tiles};

    for (var tile_idx: u32 = 0u; tile_idx < num_tiles; tile_idx = tile_idx + 1u) {{
        // 1. Load A element into shared memory
        let col_a = tile_idx * 16u + local_col;
        if (row < m && col_a < k) {{
            let offset_a = i32(a_layout.offset) + i32(row) * stride_a_row + i32(col_a) * stride_a_col;
            A_shared[local_row][local_col] = a[offset_a];
        }} else {{
            A_shared[local_row][local_col] = {ty}({zero});
        }}

        // 2. Load B element into shared memory
        let row_b = tile_idx * 16u + local_row;
        if (row_b < k && col < n) {{
            let offset_b = i32(b_layout.offset) + i32(row_b) * stride_b_row + i32(col) * stride_b_col;
            B_shared[local_row][local_col] = b[offset_b];
        }} else {{
            B_shared[local_row][local_col] = {ty}({zero});
        }}

        // Synchronize to ensure all threads have finished loading the current tile
        workgroupBarrier();

        // 3. Accumulate product of the current tile
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {{
            sum = sum + {acc_ty}(A_shared[local_row][i]) * {acc_ty}(B_shared[i][local_col]);
        }}

        // Synchronize before loading the next tile
        workgroupBarrier();
    }}

    if (row < m && col < n) {{
        let stride_c_row = c_layout.strides.x;
        let stride_c_col = c_layout.strides.y;
        let offset_c = i32(c_layout.offset) + i32(row) * stride_c_row + i32(col) * stride_c_col;
        c[offset_c] = {ty}(sum);
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        acc_ty = T::ACCUM_TOKEN,
        tiles = ceiling_quotient_source("k", "16u"),
        zero = T::WGSL_ZERO
    )
}

fn batched_matmul_shader_source<T: MatmulZero>() -> String {
    format!(
        r#"{prelude}
struct BatchedMatrixLayout {{
    shape: vec2<u32>,
    strides: vec2<i32>,
    offset: u32,
    batch_stride: i32,
    _pad0: u32,
    _pad1: u32,
}}

struct BatchedMatrixLayouts {{
    a: BatchedMatrixLayout,
    b: BatchedMatrixLayout,
    c: BatchedMatrixLayout,
}}

@group(0) @binding(0) var<storage, read> a: array<{ty}>;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> c: array<{ty}>;
@group(0) @binding(3) var<uniform> layouts: BatchedMatrixLayouts;

var<workgroup> A_shared: array<array<{ty}, 16>, 16>;
var<workgroup> B_shared: array<array<{ty}, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let a_layout = layouts.a;
    let b_layout = layouts.b;
    let c_layout = layouts.c;
    let row = global_id.y;
    let col = global_id.x;
    let batch_idx = i32(global_id.z);
    let local_row = local_id.y;
    let local_col = local_id.x;

    let m = a_layout.shape.x;
    let k = a_layout.shape.y;
    let n = b_layout.shape.y;

    let stride_a_row = a_layout.strides.x;
    let stride_a_col = a_layout.strides.y;
    let stride_b_row = b_layout.strides.x;
    let stride_b_col = b_layout.strides.y;

    let base_a = i32(a_layout.offset) + batch_idx * a_layout.batch_stride;
    let base_b = i32(b_layout.offset) + batch_idx * b_layout.batch_stride;
    let base_c = i32(c_layout.offset) + batch_idx * c_layout.batch_stride;

    var sum: {acc_ty} = {acc_ty}({zero});
    let num_tiles = {tiles};

    for (var tile_idx: u32 = 0u; tile_idx < num_tiles; tile_idx = tile_idx + 1u) {{
        let col_a = tile_idx * 16u + local_col;
        if (row < m && col_a < k) {{
            let offset_a = base_a + i32(row) * stride_a_row + i32(col_a) * stride_a_col;
            A_shared[local_row][local_col] = a[offset_a];
        }} else {{
            A_shared[local_row][local_col] = {ty}({zero});
        }}

        let row_b = tile_idx * 16u + local_row;
        if (row_b < k && col < n) {{
            let offset_b = base_b + i32(row_b) * stride_b_row + i32(col) * stride_b_col;
            B_shared[local_row][local_col] = b[offset_b];
        }} else {{
            B_shared[local_row][local_col] = {ty}({zero});
        }}

        workgroupBarrier();

        for (var i: u32 = 0u; i < 16u; i = i + 1u) {{
            sum = sum + {acc_ty}(A_shared[local_row][i]) * {acc_ty}(B_shared[i][local_col]);
        }}

        workgroupBarrier();
    }}

    if (row < m && col < n) {{
        let stride_c_row = c_layout.strides.x;
        let stride_c_col = c_layout.strides.y;
        let offset_c = base_c + i32(row) * stride_c_row + i32(col) * stride_c_col;
        c[offset_c] = {ty}(sum);
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        acc_ty = T::ACCUM_TOKEN,
        tiles = ceiling_quotient_source("k", "16u"),
        zero = T::WGSL_ZERO
    )
}

/// Transposed-`B` (`stride_b_row == 1, stride_a_col == 1`) multi-row GEMV shader.
///
/// Workgroup `(32, 4, 1)` maps 32 lanes along `K` (coalesced loads across
/// each column of `B` when `B` is stored row-major `[N, K]` transposed) and
/// 4 output columns per workgroup. `m_tile` (`1`, `4`, or `8`) loads each
/// weight vector of `B` **once** and accumulates up to `m_tile` input rows of
/// `A` in registers — eliminating the `M`× memory bandwidth amplification for
/// speculative verification and small-batch decode.
/// `vec_width` selects:
/// - `8` (`F16` only): 16B/thread/iter via `array<vec4<u32>>` + `unpack2x16float`,
/// - `4`: `array<vec4<T>>`,
/// - `1`: scalar fallback.
fn gemv_transposed_shader_source<T: MatmulZero>(
    vec_width: u32,
    m_tile: u32,
    use_subgroups: bool,
) -> String {
    // Note: naga 30.0 rejects the `enable subgroups;` directive (gfx-rs/wgpu#5555)
    // but lowers `subgroupAdd` and `@builtin(subgroup_size)` natively whenever
    // `wgpu::Features::SUBGROUP` is enabled on the device.
    let (a_decl, b_decl) = if vec_width == 8 {
        (
            "@group(0) @binding(0) var<storage, read> a: array<vec4<u32>>;".to_string(),
            "@group(0) @binding(1) var<storage, read> b: array<vec4<u32>>;".to_string(),
        )
    } else if vec_width == 4 {
        (
            format!(
                "@group(0) @binding(0) var<storage, read> a: array<vec4<{}>>;",
                T::TYPE_TOKEN
            ),
            format!(
                "@group(0) @binding(1) var<storage, read> b: array<vec4<{}>>;",
                T::TYPE_TOKEN
            ),
        )
    } else {
        (
            format!(
                "@group(0) @binding(0) var<storage, read> a: array<{}>;",
                T::TYPE_TOKEN
            ),
            format!(
                "@group(0) @binding(1) var<storage, read> b: array<{}>;",
                T::TYPE_TOKEN
            ),
        )
    };

    let mut acc_decls = String::new();
    for r in 0..m_tile {
        let _ = writeln!(acc_decls, "    var acc{r}: f32 = 0.0;");
    }

    let k_loop = if m_tile == 1 {
        if vec_width == 8 {
            r"    let k_vec = k >> 3u;
    if (col < n) {
        let a_base16 = u32(i32(a_layout.offset) >> 3);
        let b_base16 = u32((i32(b_layout.offset) + i32(col) * b_layout.strides.y) >> 3);
        for (var k8: u32 = tid; k8 < k_vec; k8 = k8 + 32u) {
            let a4 = a[a_base16 + k8];
            let b4 = b[b_base16 + k8];
            acc0 = acc0
                + dot(unpack2x16float(a4.x), unpack2x16float(b4.x))
                + dot(unpack2x16float(a4.y), unpack2x16float(b4.y))
                + dot(unpack2x16float(a4.z), unpack2x16float(b4.z))
                + dot(unpack2x16float(a4.w), unpack2x16float(b4.w));
        }
    }"
            .to_string()
        } else if vec_width == 4 {
            r"    let k_vec = k >> 2u;
    if (col < n) {
        let a_base4 = u32(i32(a_layout.offset) >> 2);
        let b_base4 = u32((i32(b_layout.offset) + i32(col) * b_layout.strides.y) >> 2);
        for (var k4: u32 = tid; k4 < k_vec; k4 = k4 + 32u) {
            let av = vec4<f32>(a[a_base4 + k4]);
            let bv = vec4<f32>(b[b_base4 + k4]);
            acc0 = acc0 + dot(av, bv);
        }
    }"
            .to_string()
        } else {
            r"    if (col < n) {
        let a_base = i32(a_layout.offset);
        let b_base = i32(b_layout.offset) + i32(col) * b_layout.strides.y;
        for (var kk: u32 = tid; kk < k; kk = kk + 32u) {
            acc0 = acc0 + f32(a[u32(a_base + i32(kk))]) * f32(b[u32(b_base + i32(kk))]);
        }
    }"
            .to_string()
        }
    } else if vec_width == 8 {
        let mut inner = String::new();
        for r in 0..m_tile {
            let _ = write!(
                inner,
                "            if ({r}u < m) {{\n\
                 \x20               let a4 = a[u32((i32(a_layout.offset) + {r} * a_layout.strides.x) >> 3) + k8];\n\
                 \x20               acc{r} = acc{r} + dot(unpack2x16float(a4.x), b0) + dot(unpack2x16float(a4.y), b1) + dot(unpack2x16float(a4.z), b2) + dot(unpack2x16float(a4.w), b3);\n\
                 \x20           }}\n"
            );
        }
        format!(
            "    let k_vec = k >> 3u;\n\
             \x20   if (col < n) {{\n\
             \x20       let b_base16 = u32((i32(b_layout.offset) + i32(col) * b_layout.strides.y) >> 3);\n\
             \x20       for (var k8: u32 = tid; k8 < k_vec; k8 = k8 + 32u) {{\n\
             \x20           let b4 = b[b_base16 + k8];\n\
             \x20           let b0 = unpack2x16float(b4.x);\n\
             \x20           let b1 = unpack2x16float(b4.y);\n\
             \x20           let b2 = unpack2x16float(b4.z);\n\
             \x20           let b3 = unpack2x16float(b4.w);\n\
             {inner}\
             \x20       }}\n\
             \x20   }}"
        )
    } else if vec_width == 4 {
        let mut inner = String::new();
        for r in 0..m_tile {
            let _ = write!(
                inner,
                "            if ({r}u < m) {{\n\
                 \x20               let av = vec4<f32>(a[u32((i32(a_layout.offset) + {r} * a_layout.strides.x) >> 2) + k4]);\n\
                 \x20               acc{r} = acc{r} + dot(av, bv);\n\
                 \x20           }}\n"
            );
        }
        format!(
            "    let k_vec = k >> 2u;\n\
             \x20   if (col < n) {{\n\
             \x20       let b_base4 = u32((i32(b_layout.offset) + i32(col) * b_layout.strides.y) >> 2);\n\
             \x20       for (var k4: u32 = tid; k4 < k_vec; k4 = k4 + 32u) {{\n\
             \x20           let bv = vec4<f32>(b[b_base4 + k4]);\n\
             {inner}\
             \x20       }}\n\
             \x20   }}"
        )
    } else {
        let mut inner = String::new();
        for r in 0..m_tile {
            let _ = write!(
                inner,
                "            if ({r}u < m) {{\n\
                 \x20               let av = f32(a[u32(i32(a_layout.offset) + {r} * a_layout.strides.x + i32(kk))]);\n\
                 \x20               acc{r} = acc{r} + av * bv;\n\
                 \x20           }}\n"
            );
        }
        format!(
            "    if (col < n) {{\n\
             \x20       let b_base = i32(b_layout.offset) + i32(col) * b_layout.strides.y;\n\
             \x20       for (var kk: u32 = tid; kk < k; kk = kk + 32u) {{\n\
             \x20           let bv = f32(b[u32(b_base + i32(kk))]);\n\
             {inner}\
             \x20       }}\n\
             \x20   }}"
        )
    };

    let ty = T::TYPE_TOKEN;
    let mut sg_reduce = String::new();
    for r in 0..m_tile {
        let _ = writeln!(sg_reduce, "    let sg_sum{r} = subgroupAdd(acc{r});");
    }
    let mut sg_store = String::new();
    for r in 0..m_tile {
        let _ = write!(
            sg_store,
            "            if ({r}u < m) {{\n\
             \x20               let offset_c = i32(c_layout.offset) + {r} * c_layout.strides.x + i32(col) * c_layout.strides.y;\n\
             \x20               c[u32(offset_c)] = {ty}(sg_sum{r});\n\
             \x20           }}\n"
        );
    }
    let mut smem_store = String::new();
    let mut smem_step16 = String::new();
    let mut smem_step8 = String::new();
    let mut smem_step4 = String::new();
    let mut smem_step2 = String::new();
    let mut smem_write = String::new();
    for r in 0..m_tile {
        let slot = format!("lane_col * {m_tile}u + {r}u");
        let _ = writeln!(smem_store, "    smem[{slot}][tid] = acc{r};");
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
            "        if ({r}u < m) {{\n\
             \x20           let offset_c = i32(c_layout.offset) + {r} * c_layout.strides.x + i32(col) * c_layout.strides.y;\n\
             \x20           c[u32(offset_c)] = {ty}(smem[{slot}][0] + smem[{slot}][1]);\n\
             \x20       }}\n"
        );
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
         \x20   if (tid == 0u && col < n) {{\n\
         {smem_write}\
         \x20   }}\n"
    );
    let smem_rows = 4 * m_tile;
    let smem_decl_str = format!("var<workgroup> smem: array<array<f32, 32>, {smem_rows}>;");

    let (smem_decl, sg_builtins, reduce_block) = if use_subgroups {
        (
            smem_decl_str,
            "\n    @builtin(subgroup_size) sg_size: u32,",
            format!(
                "{sg_reduce}\
                 \x20   if (sg_size == 32u) {{\n\
                 \x20       if (tid == 0u && col < n) {{\n\
                 {sg_store}\
                 \x20       }}\n\
                 \x20       return;\n\
                 \x20   }}\n\
                 {smem_reduce}"
            ),
        )
    } else {
        (smem_decl_str, "", smem_reduce)
    };
    format!(
        r#"{prelude}
struct MatrixLayout {{
    shape: vec2<u32>,
    strides: vec2<i32>,
    offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

struct MatrixLayouts {{
    a: MatrixLayout,
    b: MatrixLayout,
    c: MatrixLayout,
}}

{a_decl}
{b_decl}
@group(0) @binding(2) var<storage, read_write> c: array<{ty}>;
@group(0) @binding(3) var<uniform> layouts: MatrixLayouts;

{smem_decl}

@compute @workgroup_size(32, 4, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let a_layout = layouts.a;
    let b_layout = layouts.b;
    let c_layout = layouts.c;
    let tid = lid.x;
    let lane_col = lid.y;
    let col = wid.x * 4u + lane_col;
    let m = a_layout.shape.x;
    let k = a_layout.shape.y;
    let n = b_layout.shape.y;

{acc_decls}{k_loop}
{reduce_block}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

/// Row-major `B` (`stride_b_col == 1`) GEMV shader for `M <= 4`.
///
/// `@workgroup_size(256)` reads each row of `B` once across all `M <= 4`
/// rows of `A`, caching an `M x 256` tile of `A` in workgroup memory and
/// accumulating in `f32`.
fn gemv_row_major_shader_source<T: MatmulZero>() -> String {
    format!(
        r#"{prelude}
struct MatrixLayout {{
    shape: vec2<u32>,
    strides: vec2<i32>,
    offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

struct MatrixLayouts {{
    a: MatrixLayout,
    b: MatrixLayout,
    c: MatrixLayout,
}}

@group(0) @binding(0) var<storage, read> a: array<{ty}>;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> c: array<{ty}>;
@group(0) @binding(3) var<uniform> layouts: MatrixLayouts;

var<workgroup> a_tile: array<array<f32, 256>, 4>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let a_layout = layouts.a;
    let b_layout = layouts.b;
    let c_layout = layouts.c;
    let col = gid.x;
    let tid = lid.x;
    let m = a_layout.shape.x;
    let k = a_layout.shape.y;
    let n = b_layout.shape.y;

    let stride_a_row = a_layout.strides.x;
    let stride_a_col = a_layout.strides.y;
    let stride_b_row = b_layout.strides.x;
    let base_a = i32(a_layout.offset);
    let base_b = i32(b_layout.offset) + i32(col);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    let num_tiles = {tiles};
    for (var tile_idx: u32 = 0u; tile_idx < num_tiles; tile_idx = tile_idx + 1u) {{
        let k_base = tile_idx * 256u;
        let k_load = k_base + tid;
        if (k_load < k) {{
            for (var r: u32 = 0u; r < m; r = r + 1u) {{
                let off_a = base_a + i32(r) * stride_a_row + i32(k_load) * stride_a_col;
                a_tile[r][tid] = f32(a[u32(off_a)]);
            }}
        }} else {{
            for (var r: u32 = 0u; r < m; r = r + 1u) {{
                a_tile[r][tid] = 0.0;
            }}
        }}
        workgroupBarrier();

        if (col < n) {{
            let tile_len = min(256u, k - k_base);
            for (var i: u32 = 0u; i < tile_len; i = i + 1u) {{
                let bv = f32(b[u32(base_b + i32(k_base + i) * stride_b_row)]);
                acc0 = acc0 + a_tile[0][i] * bv;
                if (m > 1u) {{ acc1 = acc1 + a_tile[1][i] * bv; }}
                if (m > 2u) {{ acc2 = acc2 + a_tile[2][i] * bv; }}
                if (m > 3u) {{ acc3 = acc3 + a_tile[3][i] * bv; }}
            }}
        }}
        workgroupBarrier();
    }}

    if (col < n) {{
        let base_c = i32(c_layout.offset) + i32(col) * c_layout.strides.y;
        c[u32(base_c)] = {ty}(acc0);
        if (m > 1u) {{ c[u32(base_c + c_layout.strides.x)] = {ty}(acc1); }}
        if (m > 2u) {{ c[u32(base_c + 2 * c_layout.strides.x)] = {ty}(acc2); }}
        if (m > 3u) {{ c[u32(base_c + 3 * c_layout.strides.x)] = {ty}(acc3); }}
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        tiles = ceiling_quotient_source("k", "256u"),
    )
}

fn matmul_output_shape(lhs: &Layout<2>, rhs: &Layout<2>) -> Result<[usize; 2]> {
    let [rows, lhs_shared] = lhs.shape();
    let [rhs_shared, cols] = rhs.shape();
    if lhs_shared != rhs_shared {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "matmul dimension mismatch: lhs {:?}, rhs {:?}",
                lhs.shape(),
                rhs.shape()
            ),
        });
    }
    Ok([rows, cols])
}

fn can_use_transposed_f16_vec8<T: 'static>(
    lhs: &StridedOperand<'_, T, 2>,
    rhs: &StridedOperand<'_, T, 2>,
    rows: usize,
    lhs_shared: usize,
) -> bool {
    TypeId::of::<T>() == TypeId::of::<eunomia::F16>()
        && lhs_shared.is_multiple_of(8)
        && lhs.layout.offset().is_multiple_of(8)
        && rhs.layout.offset().is_multiple_of(8)
        && lhs.layout.strides()[0] >= 0
        && rhs.layout.strides()[1] >= 0
        && (rows == 1 || lhs.layout.strides()[0] % 8 == 0)
        && rhs.layout.strides()[1] % 8 == 0
        && lhs.buffer.raw().size().is_multiple_of(16)
        && rhs.buffer.raw().size().is_multiple_of(16)
}

fn can_use_transposed_vec4<T>(
    lhs: &StridedOperand<'_, T, 2>,
    rhs: &StridedOperand<'_, T, 2>,
    rows: usize,
    lhs_shared: usize,
) -> bool {
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    lhs_shared.is_multiple_of(4)
        && lhs.layout.offset().is_multiple_of(4)
        && rhs.layout.offset().is_multiple_of(4)
        && lhs.layout.strides()[0] >= 0
        && rhs.layout.strides()[1] >= 0
        && (rows == 1 || lhs.layout.strides()[0] % 4 == 0)
        && rhs.layout.strides()[1] % 4 == 0
        && lhs.buffer.raw().size().is_multiple_of(vec4_bytes)
        && rhs.buffer.raw().size().is_multiple_of(vec4_bytes)
}

fn gemv_transposed_pipeline<T: MatmulZero>(
    device: &WgpuDevice,
    vec_width: u32,
    m_tile: u32,
) -> wgpu::ComputePipeline {
    let type_marker = match vec_width {
        8 => TypeId::of::<GemvTransposedVec8Kernel<T>>(),
        4 => TypeId::of::<GemvTransposedVec4Kernel<T>>(),
        _ => TypeId::of::<GemvTransposedScalarKernel<T>>(),
    };
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Matmul);
    if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_key = (type_marker, TypeId::of::<T>(), (m_tile << 1) | 1);
        if let Ok(pipeline) =
            try_cached_pipeline_with_layout(device, sg_key, "hephaestus-gemv-t-sg", bgl, || {
                gemv_transposed_shader_source::<T>(vec_width, m_tile, true)
            })
        {
            return pipeline;
        }
    }
    let fallback_key = (type_marker, TypeId::of::<T>(), m_tile << 1);
    cached_pipeline_with_layout(device, fallback_key, "hephaestus-gemv-t", bgl, || {
        gemv_transposed_shader_source::<T>(vec_width, m_tile, false)
    })
}

/// Perform matrix multiplication `out = lhs * rhs` on the GPU.
///
/// Output shape must conform to `[lhs.rows, rhs.cols]`, and output buffer
/// must not alias either input buffer.
pub fn matmul_into<T>(
    device: &WgpuDevice,
    lhs: StridedOperand<'_, T, 2>,
    rhs: StridedOperand<'_, T, 2>,
    out: StridedOperand<'_, T, 2>,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod + MatmulZero,
{
    let [rows, cols] = matmul_output_shape(lhs.layout, rhs.layout)?;
    let lhs_shared = lhs.layout.shape()[1];
    let [out_rows, out_cols] = out.layout.shape();

    if rows != out_rows || cols != out_cols {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "matmul dimension mismatch: lhs {:?}, rhs {:?}, out {:?}",
                lhs.layout.shape(),
                rhs.layout.shape(),
                out.layout.shape()
            ),
        });
    }

    validate_binary_op_operands(&lhs, &rhs, &out, "matmul")?;

    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "F16 matmul requires DeviceFeature::ShaderF16".to_string(),
        });
    }

    if rows == 0 || cols == 0 {
        return Ok(());
    }

    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Matmul);
    let non_negative_strides = lhs.layout.strides().iter().all(|&s| s >= 0)
        && rhs.layout.strides().iter().all(|&s| s >= 0)
        && out.layout.strides().iter().all(|&s| s >= 0);

    let (pipeline, workgroups_x, workgroups_y, label) = if T::IS_F32_OR_F16
        && rows <= GEMV_TRANSPOSED_MAX_ROWS
        && lhs_shared >= GEMV_MIN_K
        && rhs.layout.strides()[0] == 1
        && lhs.layout.strides()[1] == 1
        && cols.div_ceil(4) <= MAX_WORKGROUPS_PER_DIM as usize
    {
        let vec_width = if can_use_transposed_f16_vec8(&lhs, &rhs, rows, lhs_shared) {
            8
        } else if can_use_transposed_vec4(&lhs, &rhs, rows, lhs_shared) {
            4
        } else {
            1
        };
        let m_tile = if rows == 1 {
            1
        } else if rows <= 4 {
            4
        } else {
            8
        };
        let pipeline = gemv_transposed_pipeline::<T>(device, vec_width, m_tile);
        (
            pipeline,
            to_u32(cols.div_ceil(4), "gemv workgroup_x")?,
            1,
            match vec_width {
                8 => "hephaestus-gemv-t-vec8",
                4 => "hephaestus-gemv-t-vec4",
                _ => "hephaestus-gemv-t-scalar",
            },
        )
    } else if T::IS_F32_OR_F16
        && rows <= GEMV_MAX_ROWS
        && lhs_shared >= GEMV_MIN_K
        && rhs.layout.strides()[1] == 1
        && cols.div_ceil(256) <= MAX_WORKGROUPS_PER_DIM as usize
    {
        let key = (
            TypeId::of::<GemvRowMajorKernel<T>>(),
            TypeId::of::<T>(),
            256,
        );
        let pipeline = cached_pipeline_with_layout(device, key, "hephaestus-gemv-rm", bgl, || {
            gemv_row_major_shader_source::<T>()
        });
        (
            pipeline,
            to_u32(cols.div_ceil(256), "gemv workgroup_x")?,
            1,
            "hephaestus-gemv-rm",
        )
    } else if T::IS_F32_OR_F16 && rows > GEMV_MAX_ROWS && lhs_shared > 0 && non_negative_strides {
        if rows <= 32 && cols <= 32 {
            let key = (
                TypeId::of::<TiledMatmul32Kernel<T>>(),
                TypeId::of::<T>(),
                32,
            );
            let pipeline =
                cached_pipeline_with_layout(device, key, "hephaestus-matmul-tiled32", bgl, || {
                    tiled_matmul_32x32_shader_source::<T>(false)
                });
            (
                pipeline,
                to_u32(cols.div_ceil(32), "matmul workgroup_x")?,
                to_u32(rows.div_ceil(32), "matmul workgroup_y")?,
                "hephaestus-matmul-tiled32",
            )
        } else {
            let a_mode = select_a_load_mode::<T>(
                rows,
                lhs_shared,
                [lhs.layout.strides()[0], lhs.layout.strides()[1]],
                lhs.layout.offset(),
                1,
                0,
                lhs.buffer.buffer.size(),
            );
            let b_mode = select_b_load_mode::<T>(
                lhs_shared,
                cols,
                [rhs.layout.strides()[0], rhs.layout.strides()[1]],
                rhs.layout.offset(),
                1,
                0,
                rhs.buffer.buffer.size(),
            );
            let mode_tag = TiledLoadMode::encode_pair(a_mode, b_mode);
            let key = (
                TypeId::of::<TiledMatmul64Kernel<T>>(),
                TypeId::of::<T>(),
                mode_tag,
            );
            let pipeline =
                cached_pipeline_with_layout(device, key, "hephaestus-matmul-tiled64", bgl, || {
                    tiled_matmul_64x64_shader_source::<T>(false, a_mode, b_mode)
                });
            (
                pipeline,
                to_u32(cols.div_ceil(64), "matmul workgroup_x")?,
                to_u32(rows.div_ceil(64), "matmul workgroup_y")?,
                "hephaestus-matmul-tiled64",
            )
        }
    } else {
        let key = (TypeId::of::<MatmulKernel<T>>(), TypeId::of::<T>(), 16);
        let pipeline = cached_pipeline_with_layout(device, key, "hephaestus-matmul", bgl, || {
            matmul_shader_source::<T>()
        });
        (
            pipeline,
            to_u32(cols.div_ceil(16), "matmul workgroup_x")?,
            to_u32(rows.div_ceil(16), "matmul workgroup_y")?,
            "hephaestus-matmul",
        )
    };

    if workgroups_x > MAX_WORKGROUPS_PER_DIM || workgroups_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "matmul grid ({workgroups_x}, {workgroups_y}, 1) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let layout_binding = stage_binary_op_layouts(device, lhs.layout, rhs.layout, out.layout)?;
    let (u_buf, u_size, u_off, cacheable) = layout_binding.dynamic_binding();
    // WebGPU forbids zero-size storage buffer bindings; substitute a tiny
    // unpooled dummy buffer when K == 0 so the generic kernel still runs 0
    // iterations and writes zero to every logical output cell.
    let dummy_in = (lhs.buffer.buffer.size() == 0 || rhs.buffer.buffer.size() == 0).then(|| {
        device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("hephaestus-empty-matmul-input"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    });
    let lhs_buf = if lhs.buffer.buffer.size() == 0 {
        dummy_in.as_ref().unwrap_or(&lhs.buffer.buffer)
    } else {
        &lhs.buffer.buffer
    };
    let rhs_buf = if rhs.buffer.buffer.size() == 0 {
        dummy_in.as_ref().unwrap_or(&rhs.buffer.buffer)
    } else {
        &rhs.buffer.buffer
    };
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::Matmul,
        label,
        &[
            (lhs_buf, None),
            (rhs_buf, None),
            (&out.buffer.buffer, None),
            (u_buf, u_size),
        ],
        cacheable && dummy_in.is_none(),
    );

    device.submit_pass_or_batch_retained(label, layout_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[u_off]);
        pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
    })
}

/// Allocate and compute matrix multiplication `lhs * rhs` on the GPU.
///
/// The returned buffer has C-contiguous shape `[lhs.rows, rhs.cols]`.
pub fn matmul<T>(
    device: &WgpuDevice,
    lhs: StridedOperand<'_, T, 2>,
    rhs: StridedOperand<'_, T, 2>,
) -> Result<WgpuBuffer<T>>
where
    T: DialectScalar<Wgsl> + Pod + MatmulZero,
{
    let shape = matmul_output_shape(lhs.layout, rhs.layout)?;
    let layout = Layout::c_contiguous(shape).map_err(map_layout_err)?;
    let out = device.alloc_uninitialized::<T>(layout.checked_size().map_err(map_layout_err)?)?;
    matmul_into(
        device,
        lhs,
        rhs,
        StridedOperand {
            buffer: &out,
            layout: &layout,
        },
    )?;
    Ok(out)
}

fn batched_matmul_output_shape(lhs: &Layout<3>, rhs: &Layout<3>) -> Result<[usize; 3]> {
    let [lhs_batch, m, lhs_k] = lhs.shape();
    let [rhs_batch, rhs_k, n] = rhs.shape();
    let batch = lhs_batch.max(rhs_batch);
    let lhs_batches_ok = lhs_batch == batch || lhs_batch == 1;
    let rhs_batches_ok = rhs_batch == batch || rhs_batch == 1;
    if !lhs_batches_ok || !rhs_batches_ok || lhs_k != rhs_k {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "batched matmul shape mismatch: lhs {:?}, rhs {:?}",
                lhs.shape(),
                rhs.shape()
            ),
        });
    }
    Ok([batch, m, n])
}

/// Perform batched matrix multiplication `out[i] = lhs[i] * rhs[i]` on the GPU.
pub fn batched_matmul_into<T>(
    device: &WgpuDevice,
    lhs: StridedOperand<'_, T, 3>,
    rhs: StridedOperand<'_, T, 3>,
    out: StridedOperand<'_, T, 3>,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod + MatmulZero,
{
    let expected_shape = batched_matmul_output_shape(lhs.layout, rhs.layout)?;
    let [lhs_batch, m, lhs_k] = lhs.layout.shape();
    let [rhs_batch, rhs_k, n] = rhs.layout.shape();
    let [out_batch, out_m, out_n] = out.layout.shape();

    let batch = out_batch;
    let lhs_batches_ok = lhs_batch == batch || lhs_batch == 1;
    let rhs_batches_ok = rhs_batch == batch || rhs_batch == 1;
    if !lhs_batches_ok
        || !rhs_batches_ok
        || lhs_k != rhs_k
        || [out_batch, out_m, out_n] != expected_shape
    {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "batched matmul shape mismatch: lhs {:?}, rhs {:?}, out {:?}",
                lhs.layout.shape(),
                rhs.layout.shape(),
                out.layout.shape()
            ),
        });
    }

    lhs.layout
        .validate_storage_len(lhs.buffer.len)
        .map_err(map_layout_err)?;
    rhs.layout
        .validate_storage_len(rhs.buffer.len)
        .map_err(map_layout_err)?;
    out.layout
        .validate_storage_len(out.buffer.len)
        .map_err(map_layout_err)?;

    if !lhs.buffer.belongs_to(&device.pipeline_cache)
        || !rhs.buffer.belongs_to(&device.pipeline_cache)
        || !out.buffer.belongs_to(&device.pipeline_cache)
    {
        return Err(HephaestusError::DispatchFailed {
            message: "batched matmul operand or output buffer belongs to a different WGPU device"
                .to_string(),
        });
    }
    if lhs.buffer.aliases(out.buffer) || rhs.buffer.aliases(out.buffer) {
        return Err(HephaestusError::DispatchFailed {
            message: "output buffer must not alias either input buffer".to_string(),
        });
    }

    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "F16 batched matmul requires DeviceFeature::ShaderF16".to_string(),
        });
    }

    if batch == 0 || m == 0 || n == 0 {
        return Ok(());
    }

    if batch > MAX_WORKGROUPS_PER_DIM as usize {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "batched matmul batch size {batch} exceeds 3D dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }
    let groups_z = to_u32(batch, "batched_matmul workgroup_z")?;

    let lhs_batch_stride = if lhs_batch == 1 {
        0
    } else {
        lhs.layout.strides()[0]
    };
    let rhs_batch_stride = if rhs_batch == 1 {
        0
    } else {
        rhs.layout.strides()[0]
    };
    let out_batch_stride = out.layout.strides()[0];

    let out_mat_layout = Layout::try_new(
        [out_m, out_n],
        [out.layout.strides()[1], out.layout.strides()[2]],
        out.layout.offset(),
    )
    .map_err(map_layout_err)?;
    if out_mat_layout.has_zero_stride_aliasing()
        || (batch > 1 && out_batch_stride == 0)
        || (batch > 1 && !out.layout.is_injective().map_err(map_layout_err)?)
    {
        return Err(HephaestusError::DispatchFailed {
            message: "matmul output layout must not contain zero-stride or overlapping aliasing"
                .to_string(),
        });
    }

    let lhs_meta = GpuBatchedMatrixLayout {
        shape: [
            to_u32(m, "batched matmul m")?,
            to_u32(lhs_k, "batched matmul k")?,
        ],
        strides: [
            to_i32(lhs.layout.strides()[1], "batched matmul lhs row stride")?,
            to_i32(lhs.layout.strides()[2], "batched matmul lhs col stride")?,
        ],
        offset: to_u32(lhs.layout.offset(), "batched matmul lhs offset")?,
        batch_stride: to_i32(lhs_batch_stride, "batched matmul lhs batch stride")?,
        _pad: [0; 2],
    };
    let rhs_meta = GpuBatchedMatrixLayout {
        shape: [
            to_u32(rhs_k, "batched matmul k")?,
            to_u32(n, "batched matmul n")?,
        ],
        strides: [
            to_i32(rhs.layout.strides()[1], "batched matmul rhs row stride")?,
            to_i32(rhs.layout.strides()[2], "batched matmul rhs col stride")?,
        ],
        offset: to_u32(rhs.layout.offset(), "batched matmul rhs offset")?,
        batch_stride: to_i32(rhs_batch_stride, "batched matmul rhs batch stride")?,
        _pad: [0; 2],
    };
    let out_meta = GpuBatchedMatrixLayout {
        shape: [
            to_u32(out_m, "batched matmul out m")?,
            to_u32(out_n, "batched matmul out n")?,
        ],
        strides: [
            to_i32(out.layout.strides()[1], "batched matmul out row stride")?,
            to_i32(out.layout.strides()[2], "batched matmul out col stride")?,
        ],
        offset: to_u32(out.layout.offset(), "batched matmul out offset")?,
        batch_stride: to_i32(out_batch_stride, "batched matmul out batch stride")?,
        _pad: [0; 2],
    };

    let packed_layouts = GpuBatchedMatrixLayouts {
        a: lhs_meta,
        b: rhs_meta,
        c: out_meta,
    };

    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Matmul);
    let non_negative_strides = lhs.layout.strides()[1] >= 0
        && lhs.layout.strides()[2] >= 0
        && rhs.layout.strides()[1] >= 0
        && rhs.layout.strides()[2] >= 0
        && out.layout.strides()[1] >= 0
        && out.layout.strides()[2] >= 0
        && (batch == 1
            || (lhs_batch_stride >= 0 && rhs_batch_stride >= 0 && out_batch_stride >= 0));

    let (pipeline, groups_x, groups_y, label) =
        if T::IS_F32_OR_F16 && m > GEMV_MAX_ROWS && lhs_k > 0 && non_negative_strides {
            if m <= 32 && n <= 32 {
                let key = (
                    TypeId::of::<TiledBatchedMatmul32Kernel<T>>(),
                    TypeId::of::<T>(),
                    32,
                );
                let pipeline = cached_pipeline_with_layout(
                    device,
                    key,
                    "hephaestus-batched-matmul-tiled32",
                    bgl,
                    || tiled_matmul_32x32_shader_source::<T>(true),
                );
                (
                    pipeline,
                    to_u32(n.div_ceil(32), "batched_matmul workgroup_x")?,
                    to_u32(m.div_ceil(32), "batched_matmul workgroup_y")?,
                    "hephaestus-batched-matmul-tiled32",
                )
            } else {
                let a_mode = select_a_load_mode::<T>(
                    m,
                    lhs_k,
                    [lhs.layout.strides()[1], lhs.layout.strides()[2]],
                    lhs.layout.offset(),
                    batch,
                    lhs_batch_stride,
                    lhs.buffer.buffer.size(),
                );
                let b_mode = select_b_load_mode::<T>(
                    rhs_k,
                    n,
                    [rhs.layout.strides()[1], rhs.layout.strides()[2]],
                    rhs.layout.offset(),
                    batch,
                    rhs_batch_stride,
                    rhs.buffer.buffer.size(),
                );
                let mode_tag = TiledLoadMode::encode_pair(a_mode, b_mode);
                let key = (
                    TypeId::of::<TiledBatchedMatmul64Kernel<T>>(),
                    TypeId::of::<T>(),
                    mode_tag,
                );
                let pipeline = cached_pipeline_with_layout(
                    device,
                    key,
                    "hephaestus-batched-matmul-tiled64",
                    bgl,
                    || tiled_matmul_64x64_shader_source::<T>(true, a_mode, b_mode),
                );
                (
                    pipeline,
                    to_u32(n.div_ceil(64), "batched_matmul workgroup_x")?,
                    to_u32(m.div_ceil(64), "batched_matmul workgroup_y")?,
                    "hephaestus-batched-matmul-tiled64",
                )
            }
        } else {
            let key = (
                TypeId::of::<BatchedMatmulKernel<T>>(),
                TypeId::of::<T>(),
                16,
            );
            let pipeline =
                cached_pipeline_with_layout(device, key, "hephaestus-batched-matmul", bgl, || {
                    batched_matmul_shader_source::<T>()
                });
            (
                pipeline,
                to_u32(n.div_ceil(16), "batched_matmul workgroup_x")?,
                to_u32(m.div_ceil(16), "batched_matmul workgroup_y")?,
                "hephaestus-batched-matmul",
            )
        };

    if groups_x > MAX_WORKGROUPS_PER_DIM || groups_y > MAX_WORKGROUPS_PER_DIM {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "batched matmul grid ({groups_x}, {groups_y}, {groups_z}) exceeds per-dimension dispatch limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let layout_binding = device.stage_uniform(eunomia::layout::bytes_of(&packed_layouts))?;
    let (u_buf, u_size, u_off, cacheable) = layout_binding.dynamic_binding();
    // WebGPU forbids zero-size storage buffer bindings; substitute a tiny
    // unpooled dummy buffer when K == 0 so the generic kernel still runs 0
    // iterations and writes zero to every logical output cell.
    let dummy_in = (lhs.buffer.buffer.size() == 0 || rhs.buffer.buffer.size() == 0).then(|| {
        device.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("hephaestus-empty-matmul-input"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    });
    let lhs_buf = if lhs.buffer.buffer.size() == 0 {
        dummy_in.as_ref().unwrap_or(&lhs.buffer.buffer)
    } else {
        &lhs.buffer.buffer
    };
    let rhs_buf = if rhs.buffer.buffer.size() == 0 {
        dummy_in.as_ref().unwrap_or(&rhs.buffer.buffer)
    } else {
        &rhs.buffer.buffer
    };
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::Matmul,
        label,
        &[
            (lhs_buf, None),
            (rhs_buf, None),
            (&out.buffer.buffer, None),
            (u_buf, u_size),
        ],
        cacheable && dummy_in.is_none(),
    );

    device.submit_pass_or_batch_retained(label, layout_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[u_off]);
        pass.dispatch_workgroups(groups_x, groups_y, groups_z);
    })
}

/// Allocate and compute batched matrix multiplication on the GPU.
///
/// Singleton batches broadcast to the other operand's batch count. The returned
/// buffer has C-contiguous shape `[batch, lhs.rows, rhs.cols]`.
pub fn batched_matmul<T>(
    device: &WgpuDevice,
    lhs: StridedOperand<'_, T, 3>,
    rhs: StridedOperand<'_, T, 3>,
) -> Result<WgpuBuffer<T>>
where
    T: DialectScalar<Wgsl> + Pod + MatmulZero,
{
    let shape = batched_matmul_output_shape(lhs.layout, rhs.layout)?;
    let layout = Layout::c_contiguous(shape).map_err(map_layout_err)?;
    let out = device.alloc_uninitialized::<T>(layout.checked_size().map_err(map_layout_err)?)?;
    batched_matmul_into(
        device,
        lhs,
        rhs,
        StridedOperand {
            buffer: &out,
            layout: &layout,
        },
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_count_is_exact_at_u32_boundaries() {
        let source = matmul_shader_source::<f32>();
        crate::application::index_arithmetic::assert_tile_count_is_exact(
            &source,
            "let num_tiles",
            "k",
        );
    }

    #[test]
    fn f16_matmul_shader_emits_enable_f16_prelude() {
        let source = matmul_shader_source::<eunomia::F16>();
        assert!(
            source.starts_with("enable f16;"),
            "f16 matmul shader missing enable f16 prelude: {source}"
        );
        assert!(
            source.contains("var sum: f32 = f32(0.0);"),
            "f16 matmul shader must accumulate in f32: {source}"
        );
        let batched = batched_matmul_shader_source::<eunomia::F16>();
        assert!(batched.starts_with("enable f16;"), "{batched}");
        assert!(batched.contains("global_id.z"), "{batched}");
        assert!(batched.contains("var sum: f32 = f32(0.0);"), "{batched}");

        let gemv_t_vec8 = gemv_transposed_shader_source::<eunomia::F16>(8, 1, true);
        assert!(gemv_t_vec8.starts_with("enable f16;"), "{gemv_t_vec8}");
        assert!(!gemv_t_vec8.contains("enable subgroups;"), "{gemv_t_vec8}");
        assert!(gemv_t_vec8.contains("unpack2x16float"), "{gemv_t_vec8}");
        assert!(gemv_t_vec8.contains("array<vec4<u32>>"), "{gemv_t_vec8}");

        let gemv_t_vec8_m4 = gemv_transposed_shader_source::<eunomia::F16>(8, 4, true);
        assert!(
            gemv_t_vec8_m4.contains("var acc3: f32 = 0.0;"),
            "{gemv_t_vec8_m4}"
        );

        let gemv_t_vec4 = gemv_transposed_shader_source::<eunomia::F16>(4, 1, true);
        assert!(gemv_t_vec4.starts_with("enable f16;"), "{gemv_t_vec4}");
        assert!(!gemv_t_vec4.contains("enable subgroups;"), "{gemv_t_vec4}");
        assert!(gemv_t_vec4.contains("subgroupAdd"), "{gemv_t_vec4}");
        assert!(gemv_t_vec4.contains("vec4<f16>"), "{gemv_t_vec4}");

        let gemv_t_fb = gemv_transposed_shader_source::<f32>(1, 1, false);
        assert!(!gemv_t_fb.contains("enable subgroups;"), "{gemv_t_fb}");
        assert!(gemv_t_fb.contains("workgroupBarrier()"), "{gemv_t_fb}");

        let gemv_rm = gemv_row_major_shader_source::<eunomia::F16>();
        assert!(gemv_rm.starts_with("enable f16;"), "{gemv_rm}");
        assert!(gemv_rm.contains("@workgroup_size(256)"), "{gemv_rm}");
    }

    #[test]
    fn subgroup_gemv_shader_compiles_when_supported() {
        let Ok(device) =
            WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
                "hephaestus-subgroup-probe",
                hephaestus_core::DevicePreference::HighPerformance,
                &[DeviceFeature::Subgroups, DeviceFeature::ShaderF16],
                WgpuDevice::default_device_limits(),
            )
        else {
            return;
        };
        let has_sg = device.supports_device_feature(DeviceFeature::Subgroups);
        let has_f16 = device.supports_device_feature(DeviceFeature::ShaderF16);
        if !has_sg {
            return;
        }
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Matmul);
        let sg_f32 = try_cached_pipeline_with_layout(
            &device,
            (
                TypeId::of::<GemvTransposedVec4Kernel<f32>>(),
                TypeId::of::<f32>(),
                1,
            ),
            "hephaestus-gemv-t-sg-f32",
            bgl,
            || gemv_transposed_shader_source::<f32>(4, 1, true),
        );
        sg_f32.expect("enable subgroups f32 gemv shader compiles");
        if has_f16 {
            let sg_f16 = try_cached_pipeline_with_layout(
                &device,
                (
                    TypeId::of::<GemvTransposedVec4Kernel<eunomia::F16>>(),
                    TypeId::of::<eunomia::F16>(),
                    1,
                ),
                "hephaestus-gemv-t-sg-f16",
                bgl,
                || gemv_transposed_shader_source::<eunomia::F16>(4, 1, true),
            );
            sg_f16.expect("enable subgroups f16 gemv shader compiles");
            let sg_f16_v8 = try_cached_pipeline_with_layout(
                &device,
                (
                    TypeId::of::<GemvTransposedVec8Kernel<eunomia::F16>>(),
                    TypeId::of::<eunomia::F16>(),
                    1,
                ),
                "hephaestus-gemv-t-sg-f16-v8",
                bgl,
                || gemv_transposed_shader_source::<eunomia::F16>(8, 1, true),
            );
            sg_f16_v8.expect("enable subgroups f16 vec8 gemv shader compiles");
            let sg_f16_v8_m4 = try_cached_pipeline_with_layout(
                &device,
                (
                    TypeId::of::<GemvTransposedVec8Kernel<eunomia::F16>>(),
                    TypeId::of::<eunomia::F16>(),
                    4 * 2 + 1,
                ),
                "hephaestus-gemv-t-sg-f16-v8-m4",
                bgl,
                || gemv_transposed_shader_source::<eunomia::F16>(8, 4, true),
            );
            sg_f16_v8_m4.expect("enable subgroups f16 vec8 m4 gemv shader compiles");
        }
    }

    #[test]
    fn k_zero_matmul_and_batched_matmul_zero_output() {
        let Ok(device) = crate::WgpuDevice::try_default("k-zero-test") else {
            return;
        };
        let lhs = device.alloc_zeroed::<f32>(0).expect("lhs");
        let rhs = device.alloc_zeroed::<f32>(0).expect("rhs");
        let out = device.upload(&[7.0f32, 8.0, 9.0, 10.0]).expect("out");
        let l_layout = Layout::c_contiguous([2, 0]).expect("lhs layout");
        let r_layout = Layout::c_contiguous([0, 2]).expect("rhs layout");
        let o_layout = Layout::c_contiguous([2, 2]).expect("out layout");
        matmul_into(
            &device,
            StridedOperand {
                buffer: &lhs,
                layout: &l_layout,
            },
            StridedOperand {
                buffer: &rhs,
                layout: &r_layout,
            },
            StridedOperand {
                buffer: &out,
                layout: &o_layout,
            },
        )
        .expect("k==0 matmul_into");
        assert_eq!(device.download_owned(&out).expect("download"), vec![0.0; 4]);

        let out_b = device.upload(&[5.0f32; 8]).expect("out_b");
        let bl_layout = Layout::c_contiguous([2, 2, 0]).expect("bl layout");
        let br_layout = Layout::c_contiguous([2, 0, 2]).expect("br layout");
        let bo_layout = Layout::c_contiguous([2, 2, 2]).expect("bo layout");
        batched_matmul_into(
            &device,
            StridedOperand {
                buffer: &lhs,
                layout: &bl_layout,
            },
            StridedOperand {
                buffer: &rhs,
                layout: &br_layout,
            },
            StridedOperand {
                buffer: &out_b,
                layout: &bo_layout,
            },
        )
        .expect("k==0 batched_matmul_into");
        assert_eq!(
            device.download_owned(&out_b).expect("download"),
            vec![0.0; 8]
        );
    }
}
