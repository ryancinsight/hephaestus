use super::ENTRY;
use crate::{AdaptivePoolingMode, DialectScalar, KernelDialect};

pub(super) fn adaptive_pooling_source<L, T>(mode: AdaptivePoolingMode, wide_windows: bool) -> String
where
    L: KernelDialect,
    T: DialectScalar<L>,
{
    let ty = T::TYPE_TOKEN;
    let reduce = match mode {
        AdaptivePoolingMode::Average => format!(
            r"    {ty} acc = ({ty})0.0;
    for (unsigned int i = start; i < end; ++i) {{
        acc = acc + input[in_base + (int)i * plan.input_strides[0]];
    }}
    {ty} value = acc / ({ty})(end - start);"
        ),
        AdaptivePoolingMode::Maximum => format!(
            r"    {ty} value = input[in_base + (int)start * plan.input_strides[0]];
    for (unsigned int i = start + 1u; i < end; ++i) {{
        {ty} candidate = input[in_base + (int)i * plan.input_strides[0]];
        if (candidate > value) {{
            value = candidate;
        }}
    }}"
        ),
    };

    // With nonempty extents, ceil(upper / out_len) is
    // (upper - 1) / out_len + 1. The subtraction avoids a ceiling-add carry
    // even on the narrow path when the last numerator is UINT_MAX.
    let (word, index) = if wide_windows {
        ("unsigned long long", "(unsigned long long)(out_idx + 1u)")
    } else {
        ("unsigned int", "(out_idx + 1u)")
    };
    format!(
        r#"{prelude}
struct AdaptivePoolingDispatch {{
    int input_strides[2];
    int output_strides[2];
    unsigned int offsets[2];
    unsigned int in_len;
    unsigned int out_len;
    unsigned int work_items;
}};

extern "C" __global__ void {ENTRY}(AdaptivePoolingDispatch plan,
    const {ty}* input, {ty}* out) {{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= plan.work_items) {{
        return;
    }}
    unsigned int lane = gid / plan.out_len;
    unsigned int out_idx = gid % plan.out_len;
    {word} upper = {index} * plan.in_len;
    unsigned int start = (unsigned int)((upper - plan.in_len) / plan.out_len);
    unsigned int end = (unsigned int)((upper - 1u) / plan.out_len + 1u);
    int in_base = (int)plan.offsets[0] + (int)lane * plan.input_strides[1];

{reduce}

    int out_off = (int)plan.offsets[1] + (int)lane * plan.output_strides[1]
        + (int)out_idx * plan.output_strides[0];
    out[out_off] = value;
}}
"#,
        prelude = T::PRELUDE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaC, HipC};

    #[test]
    fn adaptive_pooling_specializes_width_but_shares_native_source() {
        for mode in [AdaptivePoolingMode::Average, AdaptivePoolingMode::Maximum] {
            for (wide, word) in [(false, "unsigned int"), (true, "unsigned long long")] {
                let source = adaptive_pooling_source::<CudaC, f32>(mode, wide);
                assert_eq!(source, adaptive_pooling_source::<HipC, f32>(mode, wide));
                assert!(source.contains(&format!("{word} upper = ")));
                assert_eq!(source.contains("unsigned long long"), wide);
                assert!(source.contains("(upper - 1u) / plan.out_len + 1u"));
            }
        }
    }
}
