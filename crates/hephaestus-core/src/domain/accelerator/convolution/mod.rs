//! Shared C-family convolution building blocks.
//!
//! CUDA C and HIP C compile the same convolution source. The generator and
//! kernel selection live here once; the vendor crates call them while the
//! rest of the provider moves into this module.

/// Pipeline-cache identity for generated convolution kernels.
pub mod key;
/// Device-ABI convolution metadata.
pub mod metadata;
/// Prepared convolution launches with borrowed device operands.
pub mod prepared;
/// Operand device membership and aliasing checks.
pub mod resources;
/// Kernel selection: direction, bias presence, gradient target and entry names.
pub mod routing;
/// C-family convolution kernel source.
pub mod source;
