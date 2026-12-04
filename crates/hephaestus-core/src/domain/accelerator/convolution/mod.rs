//! Generic regular and transposed convolution over runtime-compiled C-family devices.
//!
//! CUDA and HIP share one source generator, one metadata block and one
//! host-side implementation. The vendor crates provide only their
//! [`DeviceApi`](crate::DeviceApi) mechanics and convert [`ConvolutionKey`](crate::ConvolutionKey)
//! into their local pipeline key.

mod key;
mod metadata;
mod ops;
mod prepared;
mod resources;
mod routing;
mod source;

pub use key::ConvolutionKey;
pub use ops::{CFamilyConvolutionOps, ConvolutionDialect};
pub use prepared::{PreparedConvolutionBackward, PreparedConvolutionForward};
