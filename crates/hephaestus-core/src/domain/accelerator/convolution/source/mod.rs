//! C-family convolution kernel source.
//!
//! One generator serves CUDA C through NVRTC and HIP C through hipRTC. Every
//! entry takes the [`ConvolutionMeta`](super::metadata::ConvolutionMeta)
//! block first and its operand addresses after it, the argument order the
//! [`DeviceApi`](crate::DeviceApi) launch seam packs.

mod backward;
mod forward;
mod prelude;

pub(super) use backward::backward_source;
pub(super) use forward::forward_source;

#[cfg(test)]
mod tests {
    use super::super::routing::{BiasMode, ConvolutionDirection, GradientTarget};
    use super::{backward_source, forward_source};

    const DIRECTIONS: [ConvolutionDirection; 2] = [
        ConvolutionDirection::Regular,
        ConvolutionDirection::Transposed,
    ];

    /// The launch seam packs the metadata block ahead of the operand
    /// addresses, so every entry must declare it as its first parameter.
    fn assert_metadata_first(source: &str, entry: &str, operands: &[&str]) {
        let signature = format!("void {entry}(\n    const ConvolutionMeta parameters,\n");
        let start = source
            .find(&signature)
            .unwrap_or_else(|| panic!("{entry} must take ConvolutionMeta first:\n{source}"));
        let close = source[start..].find(')').expect("signature closes") + start;
        let parameters = &source[start + signature.len()..close];
        let declared: Vec<_> = parameters
            .split(',')
            .map(|parameter| {
                parameter
                    .trim()
                    .rsplit(['*', ' '])
                    .next()
                    .unwrap_or_default()
            })
            .filter(|name| !name.is_empty())
            .collect();
        assert_eq!(declared, operands, "{entry} operand order");
    }

    #[test]
    fn forward_entries_take_metadata_then_operands() {
        for direction in DIRECTIONS {
            for (bias, operands) in [
                (BiasMode::Absent, &["input", "weight", "output"][..]),
                (
                    BiasMode::Present,
                    &["input", "weight", "bias", "output"][..],
                ),
            ] {
                for rank in 1..=3 {
                    let source = forward_source("double", "entry", direction, bias, rank);
                    assert_metadata_first(&source, "entry", operands);
                    assert!(source.contains("double value = (double)0;"));
                }
            }
        }
    }

    #[test]
    fn gradient_entries_take_metadata_then_operands() {
        for direction in DIRECTIONS {
            for (target, operands) in [
                (
                    GradientTarget::Input,
                    &["grad_output", "weight", "grad_input"][..],
                ),
                (
                    GradientTarget::Weight,
                    &["grad_output", "input", "grad_weight"][..],
                ),
                (GradientTarget::Bias, &["grad_output", "grad_bias"][..]),
            ] {
                let source = backward_source("float", "entry", direction, target, 2);
                assert_metadata_first(&source, "entry", operands);
            }
        }
    }
}
