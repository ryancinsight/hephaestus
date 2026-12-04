//! Generic regular and transposed convolution over runtime-compiled C-family devices.
//!
//! CUDA and HIP share one source generator, one metadata block and one
//! host-side implementation. The vendor crates provide only their
//! [`DeviceApi`](crate::DeviceApi) mechanics and convert [`ConvolutionKey`](crate::ConvolutionKey)
//! into their local pipeline key.

/// Pipeline-cache identity for generated convolution kernels.
#[doc(hidden)]
pub mod key;
/// Device-ABI convolution metadata.
#[doc(hidden)]
pub mod metadata;
/// Prepared convolution launches with borrowed device operands.
#[doc(hidden)]
pub mod prepared;
/// Operand device membership and aliasing checks.
#[doc(hidden)]
pub mod resources;
/// Kernel selection: direction, bias presence, gradient target and entry names.
#[doc(hidden)]
pub mod routing;
/// C-family convolution kernel source.
#[doc(hidden)]
pub mod source;

mod ops;

pub use key::ConvolutionKey;
pub use ops::{CFamilyConvolutionOps, ConvolutionDialect};
