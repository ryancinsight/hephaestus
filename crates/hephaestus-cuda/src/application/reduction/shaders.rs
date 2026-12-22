use hephaestus_core::{BlockWidth, CombineExpr, CudaC, IdentityToken, SumOp};

pub(crate) fn shader_source<Op: CombineExpr<CudaC>, T: IdentityToken<Op, CudaC>>(
    width: BlockWidth,
) -> String {
    format!(
        r#"{prelude}
extern "C" __global__ void reduction_kernel(
    const {ty}* input,
    {ty}* output,
    unsigned int n
) {{
    __shared__ {ty} shared_data[{wg}];
    
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {{
        shared_data[tid] = input[i];
    }} else {{
        shared_data[tid] = {identity};
    }}
    
    __syncthreads();
    
    for (unsigned int stride = {wg}u / 2u; stride > 0u; stride /= 2u) {{
        if (tid < stride) {{
            {ty} lhs = shared_data[tid];
            {ty} rhs = shared_data[tid + stride];
            shared_data[tid] = {expr};
        }}
        __syncthreads();
    }}
    
    if (tid == 0) {{
        output[blockIdx.x] = shared_data[0];
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        identity = T::TOKEN,
        expr = Op::EXPR,
    )
}

fn extremum_init_accum<Op: CombineExpr<CudaC>, T: IdentityToken<Op, CudaC>>(
    preserve_extremes: bool,
) -> (&'static str, String) {
    if preserve_extremes {
        (
            "int has_val = 0;",
            format!(
                "if (has_val == 0) {{ acc = rhs; has_val = 1; }} else {{ {ty} lhs = acc; acc = {expr}; }}",
                ty = T::TYPE_TOKEN,
                expr = Op::EXPR,
            ),
        )
    } else {
        (
            "",
            format!(
                "{ty} lhs = acc; acc = {expr};",
                ty = T::TYPE_TOKEN,
                expr = Op::EXPR,
            ),
        )
    }
}

pub(crate) fn axis_reduction_shader_source<Op: CombineExpr<CudaC>, T: IdentityToken<Op, CudaC>>(
    preserve_extremes: bool,
) -> String {
    let (init, accum) = extremum_init_accum::<Op, T>(preserve_extremes);
    format!(
        r#"{prelude}
struct AxisReductionMeta {{
    unsigned int input_shape[2];
    int input_strides[2];
    int output_strides[2];
    unsigned int _pre_offsets_pad[2];
    unsigned int offsets[4];
}};

extern "C" __global__ void axis_reduction_kernel(
    AxisReductionMeta meta,
    const {ty}* input,
    {ty}* output
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.offsets[3]) {{
        return;
    }}

    unsigned int axis = meta.offsets[2];
    unsigned int axis_len = (axis == 0u) ? meta.input_shape[0] : meta.input_shape[1];
    unsigned int out_row = (axis == 0u) ? 0u : i;
    unsigned int out_col = (axis == 0u) ? i : 0u;
    {ty} acc = {identity};
    {init}

    for (unsigned int r = 0u; r < axis_len; r++) {{
        unsigned int in_row = (axis == 0u) ? r : out_row;
        unsigned int in_col = (axis == 0u) ? out_col : r;
        int in_off = (int)meta.offsets[0]
            + (int)in_row * meta.input_strides[0]
            + (int)in_col * meta.input_strides[1];
        {ty} rhs = input[in_off];
        {accum}
    }}

    int out_off = (int)meta.offsets[1]
        + (int)out_row * meta.output_strides[0]
        + (int)out_col * meta.output_strides[1];
    output[out_off] = acc;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        identity = T::TOKEN,
        init = init,
        accum = accum,
    )
}

pub(crate) fn mean_axis_shader_source<T: IdentityToken<SumOp, CudaC>>() -> String {
    format!(
        r#"{prelude}
struct AxisReductionMeta {{
    unsigned int input_shape[2];
    int input_strides[2];
    int output_strides[2];
    unsigned int _pre_offsets_pad[2];
    unsigned int offsets[4];
}};

extern "C" __global__ void mean_axis_kernel(
    AxisReductionMeta meta,
    const {ty}* input,
    {ty}* output
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.offsets[3]) {{
        return;
    }}

    unsigned int axis = meta.offsets[2];
    unsigned int axis_len = (axis == 0u) ? meta.input_shape[0] : meta.input_shape[1];
    unsigned int out_row = (axis == 0u) ? 0u : i;
    unsigned int out_col = (axis == 0u) ? i : 0u;
    {ty} acc = {identity};

    for (unsigned int r = 0u; r < axis_len; r++) {{
        unsigned int in_row = (axis == 0u) ? r : out_row;
        unsigned int in_col = (axis == 0u) ? out_col : r;
        int in_off = (int)meta.offsets[0]
            + (int)in_row * meta.input_strides[0]
            + (int)in_col * meta.input_strides[1];
        acc = acc + input[in_off];
    }}

    int out_off = (int)meta.offsets[1]
        + (int)out_row * meta.output_strides[0]
        + (int)out_col * meta.output_strides[1];
    output[out_off] = acc / ({ty})axis_len;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        identity = T::TOKEN,
    )
}

pub(crate) fn axis_reduction3_shader_source<Op: CombineExpr<CudaC>, T: IdentityToken<Op, CudaC>>(
    preserve_extremes: bool,
) -> String {
    let (init, accum) = extremum_init_accum::<Op, T>(preserve_extremes);
    format!(
        r#"{prelude}
struct AxisReduction3Meta {{
    unsigned int input_shape[4];
    int input_strides[4];
    int output_strides[4];
    unsigned int offsets[4];
}};

extern "C" __global__ void axis_reduction3_kernel(
    AxisReduction3Meta meta,
    const {ty}* input,
    {ty}* output
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.offsets[3]) {{
        return;
    }}

    unsigned int axis = meta.offsets[2];
    unsigned int d0 = meta.input_shape[0];
    unsigned int d1 = meta.input_shape[1];
    unsigned int d2 = meta.input_shape[2];
    unsigned int out_d0 = 0u;
    unsigned int out_d1 = 0u;
    unsigned int out_d2 = 0u;
    unsigned int axis_len = d0;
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

    {ty} acc = {identity};
    {init}

    for (unsigned int r = 0u; r < axis_len; r++) {{
        unsigned int in_d0 = (axis == 0u) ? r : out_d0;
        unsigned int in_d1 = (axis == 1u) ? r : out_d1;
        unsigned int in_d2 = (axis == 2u) ? r : out_d2;
        int in_off = (int)meta.offsets[0]
            + (int)in_d0 * meta.input_strides[0]
            + (int)in_d1 * meta.input_strides[1]
            + (int)in_d2 * meta.input_strides[2];
        {ty} rhs = input[in_off];
        {accum}
    }}

    int out_off = (int)meta.offsets[1]
        + (int)out_d0 * meta.output_strides[0]
        + (int)out_d1 * meta.output_strides[1]
        + (int)out_d2 * meta.output_strides[2];
    output[out_off] = acc;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        identity = T::TOKEN,
        init = init,
        accum = accum,
    )
}

pub(crate) fn mean_axis3_shader_source<T: IdentityToken<SumOp, CudaC>>() -> String {
    format!(
        r#"{prelude}
struct AxisReduction3Meta {{
    unsigned int input_shape[4];
    int input_strides[4];
    int output_strides[4];
    unsigned int offsets[4];
}};

extern "C" __global__ void mean_axis3_kernel(
    AxisReduction3Meta meta,
    const {ty}* input,
    {ty}* output
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.offsets[3]) {{
        return;
    }}

    unsigned int axis = meta.offsets[2];
    unsigned int d0 = meta.input_shape[0];
    unsigned int d1 = meta.input_shape[1];
    unsigned int d2 = meta.input_shape[2];
    unsigned int out_d0 = 0u;
    unsigned int out_d1 = 0u;
    unsigned int out_d2 = 0u;
    unsigned int axis_len = d0;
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

    {ty} acc = {identity};
    for (unsigned int r = 0u; r < axis_len; r++) {{
        unsigned int in_d0 = (axis == 0u) ? r : out_d0;
        unsigned int in_d1 = (axis == 1u) ? r : out_d1;
        unsigned int in_d2 = (axis == 2u) ? r : out_d2;
        int in_off = (int)meta.offsets[0]
            + (int)in_d0 * meta.input_strides[0]
            + (int)in_d1 * meta.input_strides[1]
            + (int)in_d2 * meta.input_strides[2];
        acc = acc + input[in_off];
    }}

    int out_off = (int)meta.offsets[1]
        + (int)out_d0 * meta.output_strides[0]
        + (int)out_d1 * meta.output_strides[1]
        + (int)out_d2 * meta.output_strides[2];
    output[out_off] = acc / ({ty})axis_len;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        identity = T::TOKEN,
    )
}
