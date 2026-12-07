//! ROCm provider for generic regular and transposed convolution.

use hephaestus_core::CFamilyConvolutionOps;

use crate::RocmDevice;

/// ROCm's generic convolution provider.
pub type RocmConvolutionOps = CFamilyConvolutionOps<RocmDevice>;
