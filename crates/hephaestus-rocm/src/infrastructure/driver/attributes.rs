//! Stable HIP runtime and hipRTC ABI constants verified across ROCm 4.x–7.x.

pub(crate) type HipError = i32;
pub(crate) type HipRtcResult = i32;

pub(crate) const HIP_SUCCESS: HipError = 0;
pub(crate) const HIP_ERROR_NO_DEVICE: HipError = 100;
pub(crate) const HIP_ERROR_INVALID_DEVICE: HipError = 101;
pub(crate) const HIPRTC_SUCCESS: HipRtcResult = 0;

/// Memory copy direction matching `hipMemcpyKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum HipMemcpyKind {
    HostToDevice = 1,
    DeviceToHost = 2,
    #[allow(dead_code)]
    DeviceToDevice = 3,
}

/// Device attribute discriminants matching `hipDeviceAttribute_t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum HipAttribute {
    Integrated = 16,
    L2CacheSize = 19,
    MaxBlockDimX = 26,
    MaxBlockDimY = 27,
    MaxBlockDimZ = 28,
    MaxThreadsPerBlock = 56,
    MaxThreadsPerMultiProcessor = 57,
    MultiprocessorCount = 63,
    PciBusId = 67,
    PciDeviceId = 68,
    PciDomainId = 69,
    MaxRegistersPerMultiprocessor = 72,
    MaxSharedMemoryPerBlock = 74,
    SharedMemPerMultiprocessor = 76,
    WarpSize = 87,
}
