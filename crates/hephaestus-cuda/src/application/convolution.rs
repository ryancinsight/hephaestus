//! CUDA provider for generic regular and transposed convolution.

use hephaestus_core::CFamilyConvolutionOps;

use crate::CudaDevice;

/// CUDA's generic convolution provider.
pub type CudaConvolutionOps = CFamilyConvolutionOps<CudaDevice>;
