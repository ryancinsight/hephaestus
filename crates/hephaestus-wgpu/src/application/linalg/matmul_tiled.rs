//! Register-blocked 2D-tiled `f32`/`F16` matrix multiplication kernels.
//!
//! Uses a `64x64` output tile (`BK = 16`, workgroup `(16, 16, 1)`, `4x4` `f32`
//! register accumulators per thread) with `8,512 B` of bank-conflict-padded
//! shared memory (`<= 16,352 B` Metal threadgroup memory limit), plus a `32x32`
//! variant (`2x2` per thread, `4,288 B` smem) for small matrices (`M <= 32 &&
//! N <= 32`). Vectorized global loads (`vec4<f32>` or `vec2<u32>` +
//! `unpack2x16float` for `F16`) are enabled independently per operand only when
//! non-negative strides, divisibility, offset alignment, and physical buffer
//! byte-size alignment guards hold.

use std::any::TypeId;

use hephaestus_core::ceiling_quotient_source;

use super::scalars::MatmulZero;

/// Shared-memory padding constants:
/// `(64 * 17 + 16 * 65) * 4 = 8,512 B <= 16,352 B`.
const SMEM_A64_STRIDE: usize = 17;
const SMEM_B64_STRIDE: usize = 65;
const SMEM_A32_STRIDE: usize = 17;
const SMEM_B32_STRIDE: usize = 33;

const _: () = assert!((64 * SMEM_A64_STRIDE + 16 * SMEM_B64_STRIDE) * 4 == 8_512);
const _: () = assert!((64 * SMEM_A64_STRIDE + 16 * SMEM_B64_STRIDE) * 4 <= 16_352);
const _: () = assert!((32 * SMEM_A32_STRIDE + 16 * SMEM_B32_STRIDE) * 4 <= 16_352);

/// Per-operand global-memory load specialization for the `64x64` tiled kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TiledLoadMode {
    Scalar = 0,
    Vec4RowMajor = 1,
    Vec4Transposed = 2,
}

impl TiledLoadMode {
    #[inline]
    pub(crate) const fn encode_pair(a: Self, b: Self) -> u32 {
        ((a as u32) << 8) | (b as u32)
    }
}

#[inline]
pub(crate) fn select_a_load_mode<T: 'static>(
    m: usize,
    k: usize,
    strides: [isize; 2],
    offset: usize,
    batch: usize,
    batch_stride: isize,
    buf_bytes: u64,
) -> TiledLoadMode {
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    if strides[1] == 1
        && strides[0] >= 0
        && k.is_multiple_of(4)
        && offset.is_multiple_of(4)
        && (m == 1 || strides[0] % 4 == 0)
        && (batch == 1 || (batch_stride >= 0 && batch_stride % 4 == 0))
        && buf_bytes.is_multiple_of(vec4_bytes)
    {
        TiledLoadMode::Vec4RowMajor
    } else {
        TiledLoadMode::Scalar
    }
}

#[inline]
pub(crate) fn select_b_load_mode<T: 'static>(
    k: usize,
    n: usize,
    strides: [isize; 2],
    offset: usize,
    batch: usize,
    batch_stride: isize,
    buf_bytes: u64,
) -> TiledLoadMode {
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let batch_ok = batch == 1 || (batch_stride >= 0 && batch_stride % 4 == 0);
    if !offset.is_multiple_of(4) || !batch_ok || !buf_bytes.is_multiple_of(vec4_bytes) {
        return TiledLoadMode::Scalar;
    }
    if strides[0] == 1 && strides[1] >= 0 && k.is_multiple_of(4) && (n == 1 || strides[1] % 4 == 0)
    {
        TiledLoadMode::Vec4Transposed
    } else if strides[1] == 1
        && strides[0] >= 0
        && n.is_multiple_of(4)
        && (k == 1 || strides[0] % 4 == 0)
    {
        TiledLoadMode::Vec4RowMajor
    } else {
        TiledLoadMode::Scalar
    }
}

fn layout_structs_wgsl(batched: bool) -> &'static str {
    if batched {
        r"struct BatchedMatrixLayout {
    shape: vec2<u32>,
    strides: vec2<i32>,
    offset: u32,
    batch_stride: i32,
    _pad0: u32,
    _pad1: u32,
}

struct MatrixLayouts {
    a: BatchedMatrixLayout,
    b: BatchedMatrixLayout,
    c: BatchedMatrixLayout,
}"
    } else {
        r"struct MatrixLayout {
    shape: vec2<u32>,
    strides: vec2<i32>,
    offset: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct MatrixLayouts {
    a: MatrixLayout,
    b: MatrixLayout,
    c: MatrixLayout,
}"
    }
}

fn storage_decl<T: MatmulZero>(binding: u32, name: &str, mode: TiledLoadMode) -> String {
    match mode {
        TiledLoadMode::Scalar => format!(
            "@group(0) @binding({binding}) var<storage, read> {name}: array<{}>;",
            T::TYPE_TOKEN
        ),
        TiledLoadMode::Vec4RowMajor | TiledLoadMode::Vec4Transposed => {
            if TypeId::of::<T>() == TypeId::of::<eunomia::F16>() {
                format!(
                    "@group(0) @binding({binding}) var<storage, read> {name}: array<vec2<u32>>;"
                )
            } else {
                format!(
                    "@group(0) @binding({binding}) var<storage, read> {name}: array<vec4<f32>>;"
                )
            }
        }
    }
}

fn unpack_vec4_wgsl<T: 'static>(buf: &str, elem_off_expr: &str) -> String {
    if TypeId::of::<T>() == TypeId::of::<eunomia::F16>() {
        format!(
            "let _raw = {buf}[u32({elem_off_expr}) >> 2u];\n            let _lo = unpack2x16float(_raw.x);\n            let _hi = unpack2x16float(_raw.y);\n            let _v0 = _lo.x; let _v1 = _lo.y; let _v2 = _hi.x; let _v3 = _hi.y;"
        )
    } else {
        format!(
            "let _v = {buf}[u32({elem_off_expr}) >> 2u];\n            let _v0 = _v.x; let _v1 = _v.y; let _v2 = _v.z; let _v3 = _v.w;"
        )
    }
}

fn load_a64_wgsl<T: 'static>(mode: TiledLoadMode) -> String {
    match mode {
        TiledLoadMode::Vec4RowMajor => {
            let unpack = unpack_vec4_wgsl::<T>("a", "base_a + i32(ga_r) * stride_a_row + i32(ga_k)");
            format!(
                r#"        let ar = tid >> 2u;
        let ak = (tid & 3u) << 2u;
        let ga_r = tile_row + ar;
        let ga_k = k_base + ak;
        let a_sbase = ar * 17u + ak;
        if (ga_r < m && ga_k < k) {{
            {unpack}
            A_shared[a_sbase] = _v0;
            A_shared[a_sbase + 1u] = _v1;
            A_shared[a_sbase + 2u] = _v2;
            A_shared[a_sbase + 3u] = _v3;
        }} else {{
            A_shared[a_sbase] = 0.0;
            A_shared[a_sbase + 1u] = 0.0;
            A_shared[a_sbase + 2u] = 0.0;
            A_shared[a_sbase + 3u] = 0.0;
        }}"#
            )
        }
        TiledLoadMode::Scalar | TiledLoadMode::Vec4Transposed => {
            r#"        let ar = tid >> 4u;
        let ak = tid & 15u;
        let ga_k = k_base + ak;
        for (var u: u32 = 0u; u < 4u; u = u + 1u) {
            let lr = ar + u * 16u;
            let ga_r = tile_row + lr;
            let a_sidx = lr * 17u + ak;
            if (ga_r < m && ga_k < k) {
                A_shared[a_sidx] = f32(a[u32(base_a + i32(ga_r) * stride_a_row + i32(ga_k) * stride_a_col)]);
            } else {
                A_shared[a_sidx] = 0.0;
            }
        }"#
            .to_string()
        }
    }
}

fn load_b64_wgsl<T: 'static>(mode: TiledLoadMode) -> String {
    match mode {
        TiledLoadMode::Vec4RowMajor => {
            let unpack = unpack_vec4_wgsl::<T>("b", "base_b + i32(gb_k) * stride_b_row + i32(gb_c)");
            format!(
                r#"        let bk = tid >> 4u;
        let bc = (tid & 15u) << 2u;
        let gb_k = k_base + bk;
        let gb_c = tile_col + bc;
        let b_sbase = bk * 65u + bc;
        if (gb_k < k && gb_c < n) {{
            {unpack}
            B_shared[b_sbase] = _v0;
            B_shared[b_sbase + 1u] = _v1;
            B_shared[b_sbase + 2u] = _v2;
            B_shared[b_sbase + 3u] = _v3;
        }} else {{
            B_shared[b_sbase] = 0.0;
            B_shared[b_sbase + 1u] = 0.0;
            B_shared[b_sbase + 2u] = 0.0;
            B_shared[b_sbase + 3u] = 0.0;
        }}"#
            )
        }
        TiledLoadMode::Vec4Transposed => {
            let unpack = unpack_vec4_wgsl::<T>("b", "base_b + i32(gb_k) + i32(gb_c) * stride_b_col");
            format!(
                r#"        let bc = tid >> 2u;
        let bk = (tid & 3u) << 2u;
        let gb_k = k_base + bk;
        let gb_c = tile_col + bc;
        if (gb_k < k && gb_c < n) {{
            {unpack}
            B_shared[bk * 65u + bc] = _v0;
            B_shared[(bk + 1u) * 65u + bc] = _v1;
            B_shared[(bk + 2u) * 65u + bc] = _v2;
            B_shared[(bk + 3u) * 65u + bc] = _v3;
        }} else {{
            B_shared[bk * 65u + bc] = 0.0;
            B_shared[(bk + 1u) * 65u + bc] = 0.0;
            B_shared[(bk + 2u) * 65u + bc] = 0.0;
            B_shared[(bk + 3u) * 65u + bc] = 0.0;
        }}"#
            )
        }
        TiledLoadMode::Scalar => {
            r#"        let bk = tid >> 6u;
        let bc = tid & 63u;
        let gb_c = tile_col + bc;
        for (var u: u32 = 0u; u < 4u; u = u + 1u) {
            let lk = bk + u * 4u;
            let gb_k = k_base + lk;
            let b_sidx = lk * 65u + bc;
            if (gb_k < k && gb_c < n) {
                B_shared[b_sidx] = f32(b[u32(base_b + i32(gb_k) * stride_b_row + i32(gb_c) * stride_b_col)]);
            } else {
                B_shared[b_sidx] = 0.0;
            }
        }"#
            .to_string()
        }
    }
}

pub(crate) fn tiled_matmul_64x64_shader_source<T: MatmulZero>(
    batched: bool,
    a_mode: TiledLoadMode,
    b_mode: TiledLoadMode,
) -> String {
    let structs = layout_structs_wgsl(batched);
    let a_decl = storage_decl::<T>(0, "a", a_mode);
    let b_decl = storage_decl::<T>(1, "b", b_mode);
    let bases = if batched {
        r"    let batch_idx = i32(wid.z);
    let base_a = i32(a_layout.offset) + batch_idx * a_layout.batch_stride;
    let base_b = i32(b_layout.offset) + batch_idx * b_layout.batch_stride;
    let base_c = i32(c_layout.offset) + batch_idx * c_layout.batch_stride;"
    } else {
        r"    let base_a = i32(a_layout.offset);
    let base_b = i32(b_layout.offset);
    let base_c = i32(c_layout.offset);"
    };
    let load_a = load_a64_wgsl::<T>(a_mode);
    let load_b = load_b64_wgsl::<T>(b_mode);

    format!(
        r#"{prelude}
{structs}

{a_decl}
{b_decl}
@group(0) @binding(2) var<storage, read_write> c: array<{ty}>;
@group(0) @binding(3) var<uniform> layouts: MatrixLayouts;

var<workgroup> A_shared: array<f32, 1088>;
var<workgroup> B_shared: array<f32, 1040>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let a_layout = layouts.a;
    let b_layout = layouts.b;
    let c_layout = layouts.c;

    let m = a_layout.shape.x;
    let k = a_layout.shape.y;
    let n = b_layout.shape.y;

    let stride_a_row = a_layout.strides.x;
    let stride_a_col = a_layout.strides.y;
    let stride_b_row = b_layout.strides.x;
    let stride_b_col = b_layout.strides.y;
    let stride_c_row = c_layout.strides.x;
    let stride_c_col = c_layout.strides.y;

{bases}

    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let tile_row = wid.y * 64u;
    let tile_col = wid.x * 64u;

    let r0 = ty;
    let r1 = ty + 16u;
    let r2 = ty + 32u;
    let r3 = ty + 48u;
    let c0 = tx;
    let c1 = tx + 16u;
    let c2 = tx + 32u;
    let c3 = tx + 48u;

    var acc00: f32 = 0.0; var acc01: f32 = 0.0; var acc02: f32 = 0.0; var acc03: f32 = 0.0;
    var acc10: f32 = 0.0; var acc11: f32 = 0.0; var acc12: f32 = 0.0; var acc13: f32 = 0.0;
    var acc20: f32 = 0.0; var acc21: f32 = 0.0; var acc22: f32 = 0.0; var acc23: f32 = 0.0;
    var acc30: f32 = 0.0; var acc31: f32 = 0.0; var acc32: f32 = 0.0; var acc33: f32 = 0.0;

    let num_tiles = {tiles};
    for (var tile_idx: u32 = 0u; tile_idx < num_tiles; tile_idx = tile_idx + 1u) {{
        let k_base = tile_idx * 16u;
{load_a}
{load_b}
        workgroupBarrier();

        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {{
            let a0 = A_shared[r0 * 17u + kk];
            let a1 = A_shared[r1 * 17u + kk];
            let a2 = A_shared[r2 * 17u + kk];
            let a3 = A_shared[r3 * 17u + kk];
            let b_off = kk * 65u;
            let b0 = B_shared[b_off + c0];
            let b1 = B_shared[b_off + c1];
            let b2 = B_shared[b_off + c2];
            let b3 = B_shared[b_off + c3];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01); acc02 = fma(a0, b2, acc02); acc03 = fma(a0, b3, acc03);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11); acc12 = fma(a1, b2, acc12); acc13 = fma(a1, b3, acc13);
            acc20 = fma(a2, b0, acc20); acc21 = fma(a2, b1, acc21); acc22 = fma(a2, b2, acc22); acc23 = fma(a2, b3, acc23);
            acc30 = fma(a3, b0, acc30); acc31 = fma(a3, b1, acc31); acc32 = fma(a3, b2, acc32); acc33 = fma(a3, b3, acc33);
        }}

        workgroupBarrier();
    }}

    let gc0 = tile_col + c0;
    let gc1 = tile_col + c1;
    let gc2 = tile_col + c2;
    let gc3 = tile_col + c3;

    let gr0 = tile_row + r0;
    if (gr0 < m) {{
        let row_c = base_c + i32(gr0) * stride_c_row;
        if (gc0 < n) {{ c[u32(row_c + i32(gc0) * stride_c_col)] = {ty}(acc00); }}
        if (gc1 < n) {{ c[u32(row_c + i32(gc1) * stride_c_col)] = {ty}(acc01); }}
        if (gc2 < n) {{ c[u32(row_c + i32(gc2) * stride_c_col)] = {ty}(acc02); }}
        if (gc3 < n) {{ c[u32(row_c + i32(gc3) * stride_c_col)] = {ty}(acc03); }}
    }}
    let gr1 = tile_row + r1;
    if (gr1 < m) {{
        let row_c = base_c + i32(gr1) * stride_c_row;
        if (gc0 < n) {{ c[u32(row_c + i32(gc0) * stride_c_col)] = {ty}(acc10); }}
        if (gc1 < n) {{ c[u32(row_c + i32(gc1) * stride_c_col)] = {ty}(acc11); }}
        if (gc2 < n) {{ c[u32(row_c + i32(gc2) * stride_c_col)] = {ty}(acc12); }}
        if (gc3 < n) {{ c[u32(row_c + i32(gc3) * stride_c_col)] = {ty}(acc13); }}
    }}
    let gr2 = tile_row + r2;
    if (gr2 < m) {{
        let row_c = base_c + i32(gr2) * stride_c_row;
        if (gc0 < n) {{ c[u32(row_c + i32(gc0) * stride_c_col)] = {ty}(acc20); }}
        if (gc1 < n) {{ c[u32(row_c + i32(gc1) * stride_c_col)] = {ty}(acc21); }}
        if (gc2 < n) {{ c[u32(row_c + i32(gc2) * stride_c_col)] = {ty}(acc22); }}
        if (gc3 < n) {{ c[u32(row_c + i32(gc3) * stride_c_col)] = {ty}(acc23); }}
    }}
    let gr3 = tile_row + r3;
    if (gr3 < m) {{
        let row_c = base_c + i32(gr3) * stride_c_row;
        if (gc0 < n) {{ c[u32(row_c + i32(gc0) * stride_c_col)] = {ty}(acc30); }}
        if (gc1 < n) {{ c[u32(row_c + i32(gc1) * stride_c_col)] = {ty}(acc31); }}
        if (gc2 < n) {{ c[u32(row_c + i32(gc2) * stride_c_col)] = {ty}(acc32); }}
        if (gc3 < n) {{ c[u32(row_c + i32(gc3) * stride_c_col)] = {ty}(acc33); }}
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        tiles = ceiling_quotient_source("k", "16u"),
    )
}

pub(crate) fn tiled_matmul_32x32_shader_source<T: MatmulZero>(batched: bool) -> String {
    let structs = layout_structs_wgsl(batched);
    let bases = if batched {
        r"    let batch_idx = i32(wid.z);
    let base_a = i32(a_layout.offset) + batch_idx * a_layout.batch_stride;
    let base_b = i32(b_layout.offset) + batch_idx * b_layout.batch_stride;
    let base_c = i32(c_layout.offset) + batch_idx * c_layout.batch_stride;"
    } else {
        r"    let base_a = i32(a_layout.offset);
    let base_b = i32(b_layout.offset);
    let base_c = i32(c_layout.offset);"
    };

    format!(
        r#"{prelude}
{structs}

@group(0) @binding(0) var<storage, read> a: array<{ty}>;
@group(0) @binding(1) var<storage, read> b: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> c: array<{ty}>;
@group(0) @binding(3) var<uniform> layouts: MatrixLayouts;

var<workgroup> A_shared: array<f32, 544>;
var<workgroup> B_shared: array<f32, 528>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let a_layout = layouts.a;
    let b_layout = layouts.b;
    let c_layout = layouts.c;

    let m = a_layout.shape.x;
    let k = a_layout.shape.y;
    let n = b_layout.shape.y;

    let stride_a_row = a_layout.strides.x;
    let stride_a_col = a_layout.strides.y;
    let stride_b_row = b_layout.strides.x;
    let stride_b_col = b_layout.strides.y;
    let stride_c_row = c_layout.strides.x;
    let stride_c_col = c_layout.strides.y;

{bases}

    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let tile_row = wid.y * 32u;
    let tile_col = wid.x * 32u;

    let r0 = ty;
    let r1 = ty + 16u;
    let c0 = tx;
    let c1 = tx + 16u;

    var acc00: f32 = 0.0; var acc01: f32 = 0.0;
    var acc10: f32 = 0.0; var acc11: f32 = 0.0;

    let num_tiles = {tiles};
    for (var tile_idx: u32 = 0u; tile_idx < num_tiles; tile_idx = tile_idx + 1u) {{
        let k_base = tile_idx * 16u;

        let ar = tid >> 4u;
        let ak = tid & 15u;
        let ga_k = k_base + ak;
        for (var u: u32 = 0u; u < 2u; u = u + 1u) {{
            let lr = ar + u * 16u;
            let ga_r = tile_row + lr;
            let a_sidx = lr * 17u + ak;
            if (ga_r < m && ga_k < k) {{
                A_shared[a_sidx] = f32(a[u32(base_a + i32(ga_r) * stride_a_row + i32(ga_k) * stride_a_col)]);
            }} else {{
                A_shared[a_sidx] = 0.0;
            }}
        }}

        let bk = tid >> 5u;
        let bc = tid & 31u;
        let gb_c = tile_col + bc;
        for (var u: u32 = 0u; u < 2u; u = u + 1u) {{
            let lk = bk + u * 8u;
            let gb_k = k_base + lk;
            let b_sidx = lk * 33u + bc;
            if (gb_k < k && gb_c < n) {{
                B_shared[b_sidx] = f32(b[u32(base_b + i32(gb_k) * stride_b_row + i32(gb_c) * stride_b_col)]);
            }} else {{
                B_shared[b_sidx] = 0.0;
            }}
        }}

        workgroupBarrier();

        for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {{
            let a0 = A_shared[r0 * 17u + kk];
            let a1 = A_shared[r1 * 17u + kk];
            let b_off = kk * 33u;
            let b0 = B_shared[b_off + c0];
            let b1 = B_shared[b_off + c1];
            acc00 = fma(a0, b0, acc00); acc01 = fma(a0, b1, acc01);
            acc10 = fma(a1, b0, acc10); acc11 = fma(a1, b1, acc11);
        }}

        workgroupBarrier();
    }}

    let gc0 = tile_col + c0;
    let gc1 = tile_col + c1;
    let gr0 = tile_row + r0;
    if (gr0 < m) {{
        let row_c = base_c + i32(gr0) * stride_c_row;
        if (gc0 < n) {{ c[u32(row_c + i32(gc0) * stride_c_col)] = {ty}(acc00); }}
        if (gc1 < n) {{ c[u32(row_c + i32(gc1) * stride_c_col)] = {ty}(acc01); }}
    }}
    let gr1 = tile_row + r1;
    if (gr1 < m) {{
        let row_c = base_c + i32(gr1) * stride_c_row;
        if (gc0 < n) {{ c[u32(row_c + i32(gc0) * stride_c_col)] = {ty}(acc10); }}
        if (gc1 < n) {{ c[u32(row_c + i32(gc1) * stride_c_col)] = {ty}(acc11); }}
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        tiles = ceiling_quotient_source("k", "16u"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::application::pipeline::try_cached_pipeline_with_layout;
    use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
    use crate::infrastructure::device::WgpuDevice;
    use eunomia::F16;
    use hephaestus_core::DeviceFeature;

    #[test]
    fn select_load_modes_guard_alignment_negative_and_buffer_size() {
        // f32: vec4 = 16 bytes.
        assert_eq!(
            select_a_load_mode::<f32>(64, 64, [64, 1], 0, 1, 0, 64 * 64 * 4),
            TiledLoadMode::Vec4RowMajor
        );
        // Unaligned buffer byte size -> fallback Scalar.
        assert_eq!(
            select_a_load_mode::<f32>(64, 64, [64, 1], 0, 1, 0, 64 * 64 * 4 + 4),
            TiledLoadMode::Scalar
        );
        // Negative row stride -> Scalar.
        assert_eq!(
            select_a_load_mode::<f32>(64, 64, [-64, 1], 4096, 1, 0, 8192 * 4),
            TiledLoadMode::Scalar
        );
        // Negative batch stride when batch > 1 -> Scalar.
        assert_eq!(
            select_a_load_mode::<f32>(64, 64, [64, 1], 0, 2, -4096, 8192 * 4),
            TiledLoadMode::Scalar
        );
        // Transposed F16 B matrix: [K, N] with strides [1, 64].
        assert_eq!(
            select_b_load_mode::<F16>(64, 64, [1, 64], 0, 1, 0, 64 * 64 * 2),
            TiledLoadMode::Vec4Transposed
        );
        // Unaligned offset -> Scalar.
        assert_eq!(
            select_b_load_mode::<F16>(64, 64, [1, 64], 2, 1, 0, 64 * 64 * 2 + 4),
            TiledLoadMode::Scalar
        );
    }

    #[test]
    fn tiled_shaders_compile_and_contain_expected_tokens() {
        let src_f32 = tiled_matmul_64x64_shader_source::<f32>(
            false,
            TiledLoadMode::Vec4RowMajor,
            TiledLoadMode::Vec4Transposed,
        );
        assert!(src_f32.contains("vec4<f32>"));
        assert!(src_f32.contains("fma("));
        assert!(src_f32.contains("var<workgroup> A_shared: array<f32, 1088>"));
        assert!(src_f32.contains("var<workgroup> B_shared: array<f32, 1040>"));

        let src_f16 = tiled_matmul_64x64_shader_source::<F16>(
            true,
            TiledLoadMode::Vec4RowMajor,
            TiledLoadMode::Vec4Transposed,
        );
        assert!(src_f16.contains("enable f16;"));
        assert!(src_f16.contains("vec2<u32>"));
        assert!(src_f16.contains("unpack2x16float("));

        let Ok(device) = WgpuDevice::try_default("hephaestus-tiled-compile-test") else {
            return;
        };
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Matmul);
        for batched in [false, true] {
            let batch_bit = u32::from(batched) << 16;
            for a_mode in [TiledLoadMode::Scalar, TiledLoadMode::Vec4RowMajor] {
                for b_mode in [
                    TiledLoadMode::Scalar,
                    TiledLoadMode::Vec4RowMajor,
                    TiledLoadMode::Vec4Transposed,
                ] {
                    let tag = batch_bit | TiledLoadMode::encode_pair(a_mode, b_mode);
                    let src = tiled_matmul_64x64_shader_source::<f32>(batched, a_mode, b_mode);
                    try_cached_pipeline_with_layout(
                        &device,
                        (TypeId::of::<TiledLoadMode>(), TypeId::of::<f32>(), tag),
                        "test-tiled64-f32",
                        bgl,
                        || src,
                    )
                    .expect("f32 64x64 tiled WGSL must compile");
                }
            }
            let src32 = tiled_matmul_32x32_shader_source::<f32>(batched);
            try_cached_pipeline_with_layout(
                &device,
                (
                    TypeId::of::<TiledLoadMode>(),
                    TypeId::of::<f32>(),
                    batch_bit | 32u32,
                ),
                "test-tiled32-f32",
                bgl,
                || src32,
            )
            .expect("f32 32x32 tiled WGSL must compile");
        }

        if let Ok(f16_dev) = WgpuDevice::try_default_with_features_and_limits(
            "hephaestus-tiled-f16-compile",
            wgpu::Features::SHADER_F16,
            wgpu::Limits::default(),
        ) && f16_dev.supports_device_feature(DeviceFeature::ShaderF16)
        {
            let bgl16 = f16_dev.dynamic_bind_group_layout(DynamicLayoutKind::Matmul);
            for batched in [false, true] {
                let batch_bit = u32::from(batched) << 16;
                for a_mode in [TiledLoadMode::Scalar, TiledLoadMode::Vec4RowMajor] {
                    for b_mode in [
                        TiledLoadMode::Scalar,
                        TiledLoadMode::Vec4RowMajor,
                        TiledLoadMode::Vec4Transposed,
                    ] {
                        let tag = batch_bit | TiledLoadMode::encode_pair(a_mode, b_mode);
                        let src = tiled_matmul_64x64_shader_source::<F16>(batched, a_mode, b_mode);
                        try_cached_pipeline_with_layout(
                            &f16_dev,
                            (TypeId::of::<TiledLoadMode>(), TypeId::of::<F16>(), tag),
                            "test-tiled64-f16",
                            bgl16,
                            || src,
                        )
                        .expect("F16 64x64 tiled WGSL must compile");
                    }
                }
                let src32 = tiled_matmul_32x32_shader_source::<F16>(batched);
                try_cached_pipeline_with_layout(
                    &f16_dev,
                    (
                        TypeId::of::<TiledLoadMode>(),
                        TypeId::of::<F16>(),
                        batch_bit | 32u32,
                    ),
                    "test-tiled32-f16",
                    bgl16,
                    || src32,
                )
                .expect("F16 32x32 tiled WGSL must compile");
            }
        }
    }
}
