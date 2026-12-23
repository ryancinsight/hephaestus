//! WGSL shader sources for axis reduction.
//!
//! Kernel-marker ZSTs give each monomorphized pipeline a unique cache key;
//! the `*_shader_source` builders emit the corresponding WGSL.

use std::marker::PhantomData;

use hephaestus_core::{BlockWidth, CombineExpr, IdentityToken, SumOp, Wgsl};

/// ZST wrapper to generate a unique TypeId in the pipeline cache for reduction operations.
pub(crate) struct ReductionOpWrapper<Op>(PhantomData<Op>);
pub(crate) struct ReductionFinalOpWrapper<Op>(PhantomData<Op>);
pub(crate) struct AxisReductionParallelKernel<Op>(PhantomData<Op>);
pub(crate) struct AxisReductionAxis0TiledKernel<Op>(PhantomData<Op>);
pub(crate) struct AxisReduction3ParallelKernel<Op>(PhantomData<Op>);
pub(crate) struct AxisReduction3TiledKernel<Op>(PhantomData<Op>);
pub(crate) struct MeanAxisParallelKernel<T>(PhantomData<T>);
pub(crate) struct MeanAxis0TiledKernel<T>(PhantomData<T>);
pub(crate) struct MeanAxis3ParallelKernel<T>(PhantomData<T>);
pub(crate) struct MeanAxis3TiledKernel<T>(PhantomData<T>);

const AXIS0_TILE_COLUMNS: u32 = 64;

fn lane_init_decl(preserve_extremes: bool) -> &'static str {
    if preserve_extremes {
        "var has_val: u32 = 0u;"
    } else {
        ""
    }
}

fn valid_workgroup_decl(preserve_extremes: bool, wg: u32) -> String {
    if preserve_extremes {
        format!("var<workgroup> valid: array<u32, {wg}>;\n")
    } else {
        String::new()
    }
}

fn accumulate_snippet(preserve_extremes: bool, acc: &str, expr: &str) -> String {
    if preserve_extremes {
        format!(
            "if (has_val == 0u) {{ {acc} = rhs; has_val = 1u; }} else {{ let lhs = {acc}; {acc} = {expr}; }}"
        )
    } else {
        format!("let lhs = {acc}; {acc} = {expr};")
    }
}

fn valid_store_snippet(preserve_extremes: bool, idx_expr: &str) -> String {
    if preserve_extremes {
        format!("valid[{idx_expr}] = has_val;\n")
    } else {
        String::new()
    }
}

fn tree_combine_snippet(
    preserve_extremes: bool,
    lhs_idx: &str,
    rhs_idx: &str,
    expr: &str,
) -> String {
    if preserve_extremes {
        format!(
            "let r_valid = valid[{rhs_idx}];
            if (r_valid != 0u) {{
                if (valid[{lhs_idx}] == 0u) {{
                    partials[{lhs_idx}] = partials[{rhs_idx}];
                    valid[{lhs_idx}] = 1u;
                }} else {{
                    let lhs = partials[{lhs_idx}];
                    let rhs = partials[{rhs_idx}];
                    partials[{lhs_idx}] = {expr};
                }}
            }}"
        )
    } else {
        format!(
            "let lhs = partials[{lhs_idx}];
            let rhs = partials[{rhs_idx}];
            partials[{lhs_idx}] = {expr};"
        )
    }
}

pub(crate) fn shader_source<Op: CombineExpr<Wgsl>, T: IdentityToken<Op, Wgsl>>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}struct ReductionMeta {{
    num_elements: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

@group(0) @binding(0) var<storage, read> input: array<{ty}>;
@group(0) @binding(1) var<storage, read_write> output: array<{ty}>;
@group(0) @binding(2) var<uniform> rmeta: ReductionMeta;

var<workgroup> shared_data: array<{ty}, {wg}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {{
    let i = global_id.x;
    let num_elements = rmeta.num_elements;
    
    if (i < num_elements) {{
        shared_data[local_id.x] = input[i];
    }} else {{
        shared_data[local_id.x] = {identity};
    }}
    
    workgroupBarrier();
    
    for (var stride = {wg}u / 2u; stride > 0u; stride = stride / 2u) {{
        if (local_id.x < stride) {{
            let lhs = shared_data[local_id.x];
            let rhs = shared_data[local_id.x + stride];
            shared_data[local_id.x] = {expr};
        }}
        workgroupBarrier();
    }}
    
    if (local_id.x == 0u) {{
        output[workgroup_id.x] = shared_data[0];
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        expr = <Op as CombineExpr<Wgsl>>::EXPR,
    )
}

pub(crate) fn final_reduction_shader_source<Op: CombineExpr<Wgsl>, T: IdentityToken<Op, Wgsl>>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}struct ReductionMeta {{
    num_elements: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

@group(0) @binding(0) var<storage, read> input: array<{ty}>;
@group(0) @binding(1) var<storage, read_write> output: array<{ty}>;
@group(0) @binding(2) var<uniform> rmeta: ReductionMeta;

var<workgroup> shared_data: array<{ty}, {wg}>;

@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_id) local_id: vec3<u32>) {{
    let lane = local_id.x;
    let num_elements = rmeta.num_elements;
    var acc: {ty} = {identity};
    var i = lane;
    loop {{
        if (i >= num_elements) {{
            break;
        }}
        let lhs = acc;
        let rhs = input[i];
        acc = {expr};
        i = i + {wg}u;
    }}
    shared_data[lane] = acc;
    workgroupBarrier();

    for (var stride = {wg}u / 2u; stride > 0u; stride = stride / 2u) {{
        if (lane < stride) {{
            let lhs = shared_data[lane];
            let rhs = shared_data[lane + stride];
            shared_data[lane] = {expr};
        }}
        workgroupBarrier();
    }}

    if (lane == 0u) {{
        output[0u] = shared_data[0];
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        expr = <Op as CombineExpr<Wgsl>>::EXPR,
    )
}

/// Grid-strided workgroup-parallel axis reduction (WG-P5): each of the `wg`
/// lanes accumulates every `axis_len`-th element starting at its lane index
/// (a per-lane sequential fold, not a single load), then the lanes'
/// `wg` partials tree-reduce as before. Correct and fully lane-parallel for
/// any `axis_len` — including `axis_len > wg`, where the previous "parallel"
/// kernel could only read the first `wg` elements (each lane loaded at most
/// one) and dispatch fell back to a genuinely serial one-thread-per-row
/// kernel that did zero cross-lane work. This one kernel now covers both
/// regimes; the serial kernel is dead and removed.
///
/// The per-lane stride-accumulation reassociates the combine relative to a
/// purely sequential fold (elements interleave across lanes before the tree
/// reduction), so exact bitwise equality with a sequential CPU reference is
/// no longer guaranteed for inputs where the combine is not exact under
/// reassociation (e.g. float sums with real rounding). Differential tests
/// against a derived epsilon bound this (`axis_reduction_grid_stride_...`
/// contract tests); small-integer-valued fixtures remain exact because
/// integer-valued f32 sums have no rounding error under any grouping.
pub(crate) fn axis_reduction_parallel_shader_source<Op, T>(
    width: BlockWidth,
    preserve_extremes: bool,
) -> String
where
    Op: CombineExpr<Wgsl>,
    T: IdentityToken<Op, Wgsl>,
{
    let wg = width.get();
    let expr = <Op as CombineExpr<Wgsl>>::EXPR;
    format!(
        r#"{prelude}
struct AxisReductionMeta {{
    input_shape: vec2<u32>,
    input_strides: vec2<i32>,
    output_strides: vec2<i32>,
    offsets: vec4<u32>,
}}

@group(0) @binding(0) var<uniform> axis_meta: AxisReductionMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;
{valid_decl}
@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let i = workgroup_id.x;
    let lane = local_id.x;
    if (i >= axis_meta.offsets.w) {{
        return;
    }}

    let axis = axis_meta.offsets.z;
    let axis_len = select(axis_meta.input_shape.y, axis_meta.input_shape.x, axis == 0u);
    let out_row = select(i, 0u, axis == 0u);
    let out_col = select(0u, i, axis == 0u);

    var acc: {ty} = {identity};
    {has_val_decl}
    var idx = lane;
    loop {{
        if (idx >= axis_len) {{
            break;
        }}
        let in_row = select(out_row, idx, axis == 0u);
        let in_col = select(idx, out_col, axis == 0u);
        let in_off = i32(axis_meta.offsets.x)
            + i32(in_row) * axis_meta.input_strides.x
            + i32(in_col) * axis_meta.input_strides.y;
        let rhs = input[u32(in_off)];
        {accum}
        idx = idx + {wg}u;
    }}
    partials[lane] = acc;
    {valid_store}    workgroupBarrier();

    var stride = {wg}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (lane < stride) {{
            {tree_combine}
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (lane == 0u) {{
        let out_off = i32(axis_meta.offsets.y)
            + i32(out_row) * axis_meta.output_strides.x
            + i32(out_col) * axis_meta.output_strides.y;
        output[u32(out_off)] = partials[0u];
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = wg,
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        valid_decl = valid_workgroup_decl(preserve_extremes, wg),
        has_val_decl = lane_init_decl(preserve_extremes),
        accum = accumulate_snippet(preserve_extremes, "acc", expr),
        valid_store = valid_store_snippet(preserve_extremes, "lane"),
        tree_combine = tree_combine_snippet(preserve_extremes, "lane", "lane + stride", expr),
    )
}

/// Grid-strided workgroup-parallel mean-axis reduction (WG-P5); see
/// [`axis_reduction_parallel_shader_source`] for the rationale (same fix,
/// applied to the sum-then-divide mean kernel).
pub(crate) fn mean_axis_parallel_shader_source<T>(width: BlockWidth) -> String
where
    T: IdentityToken<SumOp, Wgsl>,
{
    format!(
        r#"{prelude}
struct AxisReductionMeta {{
    input_shape: vec2<u32>,
    input_strides: vec2<i32>,
    output_strides: vec2<i32>,
    offsets: vec4<u32>,
}}

@group(0) @binding(0) var<uniform> axis_meta: AxisReductionMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let i = workgroup_id.x;
    let lane = local_id.x;
    if (i >= axis_meta.offsets.w) {{
        return;
    }}

    let axis = axis_meta.offsets.z;
    let axis_len = select(axis_meta.input_shape.y, axis_meta.input_shape.x, axis == 0u);
    let out_row = select(i, 0u, axis == 0u);
    let out_col = select(0u, i, axis == 0u);

    var acc: {ty} = {identity};
    var idx = lane;
    loop {{
        if (idx >= axis_len) {{
            break;
        }}
        let in_row = select(out_row, idx, axis == 0u);
        let in_col = select(idx, out_col, axis == 0u);
        let in_off = i32(axis_meta.offsets.x)
            + i32(in_row) * axis_meta.input_strides.x
            + i32(in_col) * axis_meta.input_strides.y;
        acc = acc + input[u32(in_off)];
        idx = idx + {wg}u;
    }}
    partials[lane] = acc;
    workgroupBarrier();

    var stride = {wg}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (lane < stride) {{
            partials[lane] = partials[lane] + partials[lane + stride];
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (lane == 0u) {{
        let out_off = i32(axis_meta.offsets.y)
            + i32(out_row) * axis_meta.output_strides.x
            + i32(out_col) * axis_meta.output_strides.y;
        output[u32(out_off)] = partials[0u] / {ty}(axis_len);
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        identity = <T as IdentityToken<SumOp, Wgsl>>::TOKEN,
    )
}

pub(crate) fn axis0_tile_shape(width: BlockWidth) -> (u32, u32) {
    let tile_cols = AXIS0_TILE_COLUMNS.min(width.get());
    (tile_cols, width.get() / tile_cols)
}

pub(crate) fn axis_reduction_axis0_tiled_shader_source<Op, T>(
    width: BlockWidth,
    preserve_extremes: bool,
) -> String
where
    Op: CombineExpr<Wgsl>,
    T: IdentityToken<Op, Wgsl>,
{
    let (tile_cols, tile_rows) = axis0_tile_shape(width);
    let wg = width.get();
    let expr = <Op as CombineExpr<Wgsl>>::EXPR;
    format!(
        r#"{prelude}
struct AxisReductionMeta {{
    input_shape: vec2<u32>,
    input_strides: vec2<i32>,
    output_strides: vec2<i32>,
    offsets: vec4<u32>,
}}

@group(0) @binding(0) var<uniform> axis_meta: AxisReductionMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;
{valid_decl}
@compute @workgroup_size({tile_cols}, {tile_rows})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let out_col = workgroup_id.x * {tile_cols}u + local_id.x;
    let row_lane = local_id.y;
    let partial_idx = row_lane * {tile_cols}u + local_id.x;
    let axis_len = axis_meta.input_shape.x;

    var value: {ty} = {identity};
    {has_val_decl}
    if (out_col < axis_meta.offsets.w) {{
        var row = row_lane;
        loop {{
            if (row >= axis_len) {{
                break;
            }}
            let in_off = i32(axis_meta.offsets.x)
                + i32(row) * axis_meta.input_strides.x
                + i32(out_col) * axis_meta.input_strides.y;
            let rhs = input[u32(in_off)];
            {accum}
            row = row + {tile_rows}u;
        }}
    }}
    partials[partial_idx] = value;
    {valid_store}    workgroupBarrier();

    var stride = {tile_rows}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (row_lane < stride) {{
            {tree_combine}
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (row_lane == 0u && out_col < axis_meta.offsets.w) {{
        let out_off = i32(axis_meta.offsets.y) + i32(out_col) * axis_meta.output_strides.y;
        output[u32(out_off)] = partials[local_id.x];
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = wg,
        tile_cols = tile_cols,
        tile_rows = tile_rows,
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        valid_decl = valid_workgroup_decl(preserve_extremes, wg),
        has_val_decl = lane_init_decl(preserve_extremes),
        accum = accumulate_snippet(preserve_extremes, "value", expr),
        valid_store = valid_store_snippet(preserve_extremes, "partial_idx"),
        tree_combine = tree_combine_snippet(
            preserve_extremes,
            "partial_idx",
            &format!("(row_lane + stride) * {tile_cols}u + local_id.x"),
            expr,
        ),
    )
}

pub(crate) fn mean_axis0_tiled_shader_source<T>(width: BlockWidth) -> String
where
    T: IdentityToken<SumOp, Wgsl>,
{
    let (tile_cols, tile_rows) = axis0_tile_shape(width);
    format!(
        r#"{prelude}
struct AxisReductionMeta {{
    input_shape: vec2<u32>,
    input_strides: vec2<i32>,
    output_strides: vec2<i32>,
    offsets: vec4<u32>,
}}

@group(0) @binding(0) var<uniform> axis_meta: AxisReductionMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;

@compute @workgroup_size({tile_cols}, {tile_rows})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let out_col = workgroup_id.x * {tile_cols}u + local_id.x;
    let row_lane = local_id.y;
    let partial_idx = row_lane * {tile_cols}u + local_id.x;
    let axis_len = axis_meta.input_shape.x;

    var value: {ty} = {identity};
    if (out_col < axis_meta.offsets.w) {{
        var row = row_lane;
        loop {{
            if (row >= axis_len) {{
                break;
            }}
            let in_off = i32(axis_meta.offsets.x)
                + i32(row) * axis_meta.input_strides.x
                + i32(out_col) * axis_meta.input_strides.y;
            value = value + input[u32(in_off)];
            row = row + {tile_rows}u;
        }}
    }}
    partials[partial_idx] = value;
    workgroupBarrier();

    var stride = {tile_rows}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (row_lane < stride) {{
            partials[partial_idx] = partials[partial_idx]
                + partials[(row_lane + stride) * {tile_cols}u + local_id.x];
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (row_lane == 0u && out_col < axis_meta.offsets.w) {{
        let out_off = i32(axis_meta.offsets.y) + i32(out_col) * axis_meta.output_strides.y;
        output[u32(out_off)] = partials[local_id.x] / {ty}(axis_len);
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        tile_cols = tile_cols,
        tile_rows = tile_rows,
        identity = <T as IdentityToken<SumOp, Wgsl>>::TOKEN,
    )
}

const WGSL_AXIS_REDUCTION3_META: &str = r"struct AxisReduction3Meta {
    input_shape: vec4<u32>,
    input_strides: vec4<i32>,
    output_strides: vec4<i32>,
    offsets: vec4<u32>,
}
";

pub(crate) fn axis_reduction3_parallel_shader_source<Op, T>(
    width: BlockWidth,
    preserve_extremes: bool,
) -> String
where
    Op: CombineExpr<Wgsl>,
    T: IdentityToken<Op, Wgsl>,
{
    let wg = width.get();
    let expr = <Op as CombineExpr<Wgsl>>::EXPR;
    format!(
        r#"{prelude}
{meta}
@group(0) @binding(0) var<uniform> axis_meta: AxisReduction3Meta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;
{valid_decl}
@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let i = workgroup_id.y * num_workgroups.x + workgroup_id.x;
    let lane = local_id.x;
    if (i >= axis_meta.offsets.w) {{
        return;
    }}

    let axis = axis_meta.offsets.z;
    let d0 = axis_meta.input_shape.x;
    let d1 = axis_meta.input_shape.y;
    let d2 = axis_meta.input_shape.z;
    var out_d0: u32 = 0u;
    var out_d1: u32 = 0u;
    var out_d2: u32 = 0u;
    var axis_len: u32 = d0;
    if (axis == 0u) {{
        out_d1 = i / d2;
        out_d2 = i % d2;
        axis_len = d0;
    }} else if (axis == 1u) {{
        out_d0 = i / d2;
        out_d2 = i % d2;
        axis_len = d1;
    }} else {{
        out_d0 = i / d1;
        out_d1 = i % d1;
        axis_len = d2;
    }}

    var acc: {ty} = {identity};
    {has_val_decl}
    var idx = lane;
    loop {{
        if (idx >= axis_len) {{
            break;
        }}
        let in_d0 = select(out_d0, idx, axis == 0u);
        let in_d1 = select(out_d1, idx, axis == 1u);
        let in_d2 = select(out_d2, idx, axis == 2u);
        let in_off = i32(axis_meta.offsets.x)
            + i32(in_d0) * axis_meta.input_strides.x
            + i32(in_d1) * axis_meta.input_strides.y
            + i32(in_d2) * axis_meta.input_strides.z;
        let rhs = input[u32(in_off)];
        {accum}
        idx = idx + {wg}u;
    }}
    partials[lane] = acc;
    {valid_store}    workgroupBarrier();

    var stride = {wg}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (lane < stride) {{
            {tree_combine}
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (lane == 0u) {{
        let out_off = i32(axis_meta.offsets.y)
            + i32(out_d0) * axis_meta.output_strides.x
            + i32(out_d1) * axis_meta.output_strides.y
            + i32(out_d2) * axis_meta.output_strides.z;
        output[u32(out_off)] = partials[0u];
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_AXIS_REDUCTION3_META,
        ty = T::TYPE_TOKEN,
        wg = wg,
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        valid_decl = valid_workgroup_decl(preserve_extremes, wg),
        has_val_decl = lane_init_decl(preserve_extremes),
        accum = accumulate_snippet(preserve_extremes, "acc", expr),
        valid_store = valid_store_snippet(preserve_extremes, "lane"),
        tree_combine = tree_combine_snippet(preserve_extremes, "lane", "lane + stride", expr),
    )
}

pub(crate) fn axis_reduction3_tiled_shader_source<Op, T>(
    width: BlockWidth,
    preserve_extremes: bool,
) -> String
where
    Op: CombineExpr<Wgsl>,
    T: IdentityToken<Op, Wgsl>,
{
    let (tile_cols, tile_rows) = axis0_tile_shape(width);
    let wg = width.get();
    let expr = <Op as CombineExpr<Wgsl>>::EXPR;
    format!(
        r#"{prelude}
{meta}
@group(0) @binding(0) var<uniform> axis_meta: AxisReduction3Meta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;
{valid_decl}
@compute @workgroup_size({tile_cols}, {tile_rows})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let axis = axis_meta.offsets.z;
    let d0 = axis_meta.input_shape.x;
    let d1 = axis_meta.input_shape.y;
    let d2 = axis_meta.input_shape.z;
    let row_lane = local_id.y;
    let partial_idx = row_lane * {tile_cols}u + local_id.x;

    var out_d0: u32 = 0u;
    var out_d1: u32 = 0u;
    var out_d2: u32 = 0u;
    var axis_len: u32 = d0;
    var in_bounds = false;
    if (axis == 0u) {{
        let tile_idx = workgroup_id.y * num_workgroups.x + workgroup_id.x;
        let max_tiles = axis_meta.offsets.w / {tile_cols}u
            + select(0u, 1u, (axis_meta.offsets.w % {tile_cols}u) != 0u);
        if (tile_idx >= max_tiles) {{
            return;
        }}
        let inner_idx = tile_idx * {tile_cols}u + local_id.x;
        in_bounds = inner_idx < axis_meta.offsets.w;
        out_d1 = inner_idx / d2;
        out_d2 = inner_idx % d2;
        axis_len = d0;
    }} else {{
        out_d0 = workgroup_id.y;
        out_d2 = workgroup_id.x * {tile_cols}u + local_id.x;
        in_bounds = out_d0 < d0 && out_d2 < d2;
        axis_len = d1;
    }}

    var value: {ty} = {identity};
    {has_val_decl}
    if (in_bounds) {{
        var idx = row_lane;
        loop {{
            if (idx >= axis_len) {{
                break;
            }}
            let in_d0 = select(out_d0, idx, axis == 0u);
            let in_d1 = select(out_d1, idx, axis == 1u);
            let in_off = i32(axis_meta.offsets.x)
                + i32(in_d0) * axis_meta.input_strides.x
                + i32(in_d1) * axis_meta.input_strides.y
                + i32(out_d2) * axis_meta.input_strides.z;
            let rhs = input[u32(in_off)];
            {accum}
            idx = idx + {tile_rows}u;
        }}
    }}
    partials[partial_idx] = value;
    {valid_store}    workgroupBarrier();

    var stride = {tile_rows}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (row_lane < stride) {{
            {tree_combine}
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (row_lane == 0u && in_bounds) {{
        let out_off = i32(axis_meta.offsets.y)
            + i32(out_d0) * axis_meta.output_strides.x
            + i32(out_d1) * axis_meta.output_strides.y
            + i32(out_d2) * axis_meta.output_strides.z;
        output[u32(out_off)] = partials[local_id.x];
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_AXIS_REDUCTION3_META,
        ty = T::TYPE_TOKEN,
        wg = wg,
        tile_cols = tile_cols,
        tile_rows = tile_rows,
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        valid_decl = valid_workgroup_decl(preserve_extremes, wg),
        has_val_decl = lane_init_decl(preserve_extremes),
        accum = accumulate_snippet(preserve_extremes, "value", expr),
        valid_store = valid_store_snippet(preserve_extremes, "partial_idx"),
        tree_combine = tree_combine_snippet(
            preserve_extremes,
            "partial_idx",
            &format!("(row_lane + stride) * {tile_cols}u + local_id.x"),
            expr,
        ),
    )
}

pub(crate) fn mean_axis3_parallel_shader_source<T>(width: BlockWidth) -> String
where
    T: IdentityToken<SumOp, Wgsl>,
{
    let wg = width.get();
    format!(
        r#"{prelude}
{meta}
@group(0) @binding(0) var<uniform> axis_meta: AxisReduction3Meta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let i = workgroup_id.y * num_workgroups.x + workgroup_id.x;
    let lane = local_id.x;
    if (i >= axis_meta.offsets.w) {{
        return;
    }}

    let axis = axis_meta.offsets.z;
    let d0 = axis_meta.input_shape.x;
    let d1 = axis_meta.input_shape.y;
    let d2 = axis_meta.input_shape.z;
    var out_d0: u32 = 0u;
    var out_d1: u32 = 0u;
    var out_d2: u32 = 0u;
    var axis_len: u32 = d0;
    if (axis == 0u) {{
        out_d1 = i / d2;
        out_d2 = i % d2;
        axis_len = d0;
    }} else if (axis == 1u) {{
        out_d0 = i / d2;
        out_d2 = i % d2;
        axis_len = d1;
    }} else {{
        out_d0 = i / d1;
        out_d1 = i % d1;
        axis_len = d2;
    }}

    var acc: {ty} = {identity};
    var idx = lane;
    loop {{
        if (idx >= axis_len) {{
            break;
        }}
        let in_d0 = select(out_d0, idx, axis == 0u);
        let in_d1 = select(out_d1, idx, axis == 1u);
        let in_d2 = select(out_d2, idx, axis == 2u);
        let in_off = i32(axis_meta.offsets.x)
            + i32(in_d0) * axis_meta.input_strides.x
            + i32(in_d1) * axis_meta.input_strides.y
            + i32(in_d2) * axis_meta.input_strides.z;
        acc = acc + input[u32(in_off)];
        idx = idx + {wg}u;
    }}
    partials[lane] = acc;
    workgroupBarrier();

    var stride = {wg}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (lane < stride) {{
            partials[lane] = partials[lane] + partials[lane + stride];
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (lane == 0u) {{
        let out_off = i32(axis_meta.offsets.y)
            + i32(out_d0) * axis_meta.output_strides.x
            + i32(out_d1) * axis_meta.output_strides.y
            + i32(out_d2) * axis_meta.output_strides.z;
        output[u32(out_off)] = partials[0u] / {ty}(axis_len);
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_AXIS_REDUCTION3_META,
        ty = T::TYPE_TOKEN,
        wg = wg,
        identity = <T as IdentityToken<SumOp, Wgsl>>::TOKEN,
    )
}

pub(crate) fn mean_axis3_tiled_shader_source<T>(width: BlockWidth) -> String
where
    T: IdentityToken<SumOp, Wgsl>,
{
    let (tile_cols, tile_rows) = axis0_tile_shape(width);
    let wg = width.get();
    format!(
        r#"{prelude}
{meta}
@group(0) @binding(0) var<uniform> axis_meta: AxisReduction3Meta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

var<workgroup> partials: array<{ty}, {wg}>;

@compute @workgroup_size({tile_cols}, {tile_rows})
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {{
    let axis = axis_meta.offsets.z;
    let d0 = axis_meta.input_shape.x;
    let d1 = axis_meta.input_shape.y;
    let d2 = axis_meta.input_shape.z;
    let row_lane = local_id.y;
    let partial_idx = row_lane * {tile_cols}u + local_id.x;

    var out_d0: u32 = 0u;
    var out_d1: u32 = 0u;
    var out_d2: u32 = 0u;
    var axis_len: u32 = d0;
    var in_bounds = false;
    if (axis == 0u) {{
        let tile_idx = workgroup_id.y * num_workgroups.x + workgroup_id.x;
        let max_tiles = axis_meta.offsets.w / {tile_cols}u
            + select(0u, 1u, (axis_meta.offsets.w % {tile_cols}u) != 0u);
        if (tile_idx >= max_tiles) {{
            return;
        }}
        let inner_idx = tile_idx * {tile_cols}u + local_id.x;
        in_bounds = inner_idx < axis_meta.offsets.w;
        out_d1 = inner_idx / d2;
        out_d2 = inner_idx % d2;
        axis_len = d0;
    }} else {{
        out_d0 = workgroup_id.y;
        out_d2 = workgroup_id.x * {tile_cols}u + local_id.x;
        in_bounds = out_d0 < d0 && out_d2 < d2;
        axis_len = d1;
    }}

    var value: {ty} = {identity};
    if (in_bounds) {{
        var idx = row_lane;
        loop {{
            if (idx >= axis_len) {{
                break;
            }}
            let in_d0 = select(out_d0, idx, axis == 0u);
            let in_d1 = select(out_d1, idx, axis == 1u);
            let in_off = i32(axis_meta.offsets.x)
                + i32(in_d0) * axis_meta.input_strides.x
                + i32(in_d1) * axis_meta.input_strides.y
                + i32(out_d2) * axis_meta.input_strides.z;
            value = value + input[u32(in_off)];
            idx = idx + {tile_rows}u;
        }}
    }}
    partials[partial_idx] = value;
    workgroupBarrier();

    var stride = {tile_rows}u / 2u;
    loop {{
        if (stride == 0u) {{
            break;
        }}
        if (row_lane < stride) {{
            partials[partial_idx] = partials[partial_idx]
                + partials[(row_lane + stride) * {tile_cols}u + local_id.x];
        }}
        workgroupBarrier();
        stride = stride / 2u;
    }}

    if (row_lane == 0u && in_bounds) {{
        let out_off = i32(axis_meta.offsets.y)
            + i32(out_d0) * axis_meta.output_strides.x
            + i32(out_d1) * axis_meta.output_strides.y
            + i32(out_d2) * axis_meta.output_strides.z;
        output[u32(out_off)] = partials[local_id.x] / {ty}(axis_len);
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_AXIS_REDUCTION3_META,
        ty = T::TYPE_TOKEN,
        wg = wg,
        tile_cols = tile_cols,
        tile_rows = tile_rows,
        identity = <T as IdentityToken<SumOp, Wgsl>>::TOKEN,
    )
}
