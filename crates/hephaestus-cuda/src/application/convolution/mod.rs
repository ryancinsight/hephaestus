//! Native CUDA implementation of the provider-owned convolution seam.

mod metadata;
mod prepared;
mod resources;
mod seam;

pub use seam::CudaConvolutionOps;
