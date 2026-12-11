// Divide the scaled output index a bit at a time. The invariant is
// prefix * fractional == quotient * out_len + remainder, with
// remainder < out_len. Compare against the gap before adding so the
// intermediate remainder never overflows a 32-bit word.
fn adaptive_pool_window(out_idx: u32, in_len: u32, out_len: u32) -> vec2<u32> {
    let whole = in_len / out_len;
    let fractional = in_len % out_len;
    if (fractional == 0u) {
        return vec2<u32>(out_idx * whole, (out_idx + 1u) * whole);
    }

    let gap = out_len - fractional;
    var quotient = 0u;
    var remainder = 0u;
    var bit = 1u << firstLeadingBit(out_idx | 1u);
    while (bit != 0u) {
        quotient = quotient + quotient;
        let double_gap = out_len - remainder;
        if (remainder >= double_gap) {
            remainder = remainder - double_gap;
            quotient = quotient + 1u;
        } else {
            remainder = remainder + remainder;
        }
        if ((out_idx & bit) != 0u) {
            if (remainder >= gap) {
                remainder = remainder - gap;
                quotient = quotient + 1u;
            } else {
                remainder = remainder + fractional;
            }
        }
        bit = bit >> 1u;
    }

    let start = out_idx * whole + quotient;
    // ceil((remainder + fractional) / out_len) is 1 or 2.
    let end = start + whole + select(1u, 2u, remainder > gap);
    return vec2<u32>(start, end);
}
