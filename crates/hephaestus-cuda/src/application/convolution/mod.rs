//! Native CUDA implementation of the provider-owned convolution seam.

mod prepared;
mod seam;

pub use seam::CudaConvolutionOps;
