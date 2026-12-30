#[cfg(feature = "rocm")]
mod acquisition;
#[cfg(feature = "rocm")]
mod buffer;
#[cfg(not(feature = "rocm"))]
mod buffer_stub;
#[cfg(feature = "rocm")]
mod capabilities;
#[cfg(feature = "rocm")]
pub(crate) mod device;
#[cfg(not(feature = "rocm"))]
mod device_stub;
#[cfg(feature = "rocm")]
pub(crate) mod driver;
#[cfg(feature = "rocm")]
mod memory;
#[cfg(feature = "rocm")]
mod query;

#[cfg(feature = "rocm")]
pub use buffer::RocmBuffer;
#[cfg(not(feature = "rocm"))]
pub use buffer_stub::RocmBuffer;
use core::ffi::c_void;
#[cfg(feature = "rocm")]
pub use device::RocmDevice;
#[cfg(not(feature = "rocm"))]
pub use device_stub::RocmDevice;

/// Opaque HIP device address used by ROCm kernel-launch code.
pub(crate) type DevicePtr = *mut c_void;
