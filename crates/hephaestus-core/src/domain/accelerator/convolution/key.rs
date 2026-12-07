//! Pipeline-cache identity for generated convolution kernels.

use core::any::TypeId;

/// Pipeline-cache identity for one generated convolution kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvolutionKey {
    /// Kernel entry point, which names the direction and gradient target.
    pub entry: &'static str,
    /// Host scalar represented by the source.
    pub scalar: TypeId,
    /// Number of spatial axes represented by the source.
    pub spatial_rank: usize,
    /// Whether the forward entry reads a bias operand.
    pub bias: bool,
}
