use hephaestus_core::{CombineExpr, CudaC, IdentityToken};

const SERIAL: &str = r"
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.outputs) return;
    const unsigned int tile = 0u;
    const long long input_base = meta.input_offset + (long long)i * meta.input_stride;
    Scalar acc = identity();
    for (unsigned int r = 0u; r < meta.lanes; ++r) {
        acc = combine(acc, input[input_base + (long long)r * meta.axis_stride]);
    }
";

const BLOCK: &str = r"
    const unsigned int i = blockIdx.x / meta.tiles;
    const unsigned int tile = blockIdx.x % meta.tiles;
    const unsigned long long begin = (unsigned long long)tile * meta.tile_len;
    const unsigned long long limit = begin + meta.tile_len;
    const unsigned long long end = limit < meta.lanes ? limit : meta.lanes;
    const long long input_base = meta.input_offset + (long long)i * meta.input_stride;
    const unsigned int lane = threadIdx.x;
    Scalar acc = identity();
    for (unsigned long long r = begin + lane; r < end; r += blockDim.x) {
        acc = combine(acc, input[input_base + (long long)r * meta.axis_stride]);
    }
    partials[lane] = acc;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2u; stride > 0u; stride /= 2u) {
        if (lane < stride) partials[lane] = combine(partials[lane], partials[lane + stride]);
        __syncthreads();
    }
    if (lane != 0u) return;
    acc = partials[0];
";

pub(super) fn source<Op: CombineExpr<CudaC>, T: IdentityToken<Op, CudaC>>(
    block_width: Option<u32>,
    mean: bool,
) -> String {
    let (storage, body) = block_width.map_or_else(
        || (String::new(), SERIAL),
        |width| (format!("__shared__ Scalar partials[{width}];"), BLOCK),
    );
    let value = if mean {
        "acc / (Scalar)meta.divisor"
    } else {
        "acc"
    };
    format!(
        r#"{prelude}
using Scalar = {ty};

struct AxisMeta {{
    unsigned int lanes, outputs, input_offset, output_offset;
    int axis_stride, input_stride, output_stride;
    unsigned int tiles, tile_len, divisor;
}};

__device__ __forceinline__ Scalar identity() {{ return {identity}; }}
__device__ __forceinline__ Scalar combine(Scalar lhs, Scalar rhs) {{ return {expr}; }}

extern "C" __global__ void axis_reduction_kernel(
    AxisMeta meta, const Scalar* input, Scalar* output
) {{
    {storage}
    {body}
    const long long out = meta.output_offset + (long long)i * meta.output_stride + tile;
    output[out] = {value};
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        identity = T::TOKEN,
        expr = Op::EXPR,
    )
}
