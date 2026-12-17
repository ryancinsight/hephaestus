use hephaestus_core::{BlockWidth, CombineExpr, CudaC, IdentityToken};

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
