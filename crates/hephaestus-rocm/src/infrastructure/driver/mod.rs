//! Provider-owned dynamic HIP runtime and hipRTC loader.
//!
//! Building `hephaestus-rocm --features rocm` requires neither a build-time
//! ROCm SDK nor an import library. The runtime libraries are loaded on demand
//! and retained for the lifetime of the process so resolved function pointers
//! cannot outlive their owning library.

mod attributes;
mod library;
mod loader;
mod rtc;

#[cfg(test)]
mod tests;

pub(crate) use attributes::{
    HIP_ERROR_INVALID_DEVICE, HIP_ERROR_NO_DEVICE, HIP_SUCCESS, HIPRTC_SUCCESS, HipAttribute,
    HipError, HipMemcpyKind, HipRtcResult,
};
pub(crate) use loader::HipDriver;
pub(crate) use rtc::HipRtcDriver;

#[cfg(not(target_pointer_width = "64"))]
compile_error!("hephaestus-rocm requires the 64-bit HIP ABI");
