use eunomia::Pod;
use hephaestus_core::{
    ComputeDevice, ComputeDeviceAcquisition, ComputeDeviceCapabilities, DeviceFeature, DeviceInfo,
    DeviceLimits, DevicePreference, HephaestusError, Result,
};

use super::buffer_stub::RocmBuffer;

fn unavailable() -> HephaestusError {
    HephaestusError::AdapterUnavailable {
        message: "ROCm backend unavailable: enable the `rocm` feature with ROCm installed"
            .to_string(),
    }
}

/// Stub ROCm device used when the optional HIP feature is disabled.
#[derive(Clone, Debug)]
pub struct RocmDevice {
    _unavailable: (),
}

impl RocmDevice {
    pub(crate) fn same_context(&self, other: &Self) -> bool {
        core::ptr::eq(self, other)
    }

    pub(crate) fn bind(&self) -> Result<()> {
        Err(unavailable())
    }

    /// Report that the optional ROCm backend is unavailable.
    pub fn device_count() -> Result<usize> {
        Err(unavailable())
    }

    /// Report that the optional ROCm backend is unavailable.
    pub fn try_default() -> Result<Self> {
        Err(unavailable())
    }

    /// Report that the optional ROCm backend is unavailable.
    pub fn try_with_ordinal(_device_ordinal: usize) -> Result<Self> {
        Err(unavailable())
    }

    /// No topology exists without an acquired HIP device.
    #[must_use]
    pub fn topology(&self) -> Option<&themis::GpuTopology> {
        None
    }

    /// Return minimal identity metadata for the stub device.
    #[must_use]
    pub fn device_info(&self) -> &DeviceInfo {
        static INFO: std::sync::LazyLock<DeviceInfo> =
            std::sync::LazyLock::new(|| DeviceInfo::minimal("rocm"));
        &INFO
    }

    /// Report that the optional ROCm backend is unavailable.
    pub fn free_memory_bytes(&self) -> Result<u64> {
        Err(unavailable())
    }
}

impl ComputeDeviceCapabilities for RocmDevice {
    fn device_limits(&self) -> DeviceLimits {
        DeviceLimits {
            max_buffer_size: 0,
            max_compute_workgroup_size_x: 0,
            max_compute_workgroup_size_y: 0,
            max_compute_workgroup_size_z: 0,
            max_compute_invocations_per_workgroup: 0,
            max_compute_workgroup_storage_size: 0,
            max_storage_buffers_per_shader_stage: None,
            max_buffers_and_acceleration_structures_per_shader_stage: None,
            max_storage_buffer_binding_size: None,
            max_uniform_buffer_binding_size: None,
            max_immediate_size: 0,
        }
    }

    fn supports_device_feature(&self, _feature: DeviceFeature) -> bool {
        false
    }
}

impl ComputeDeviceAcquisition for RocmDevice {
    fn try_acquire_device(
        _label: &str,
        _device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        _required_limits: DeviceLimits,
    ) -> Result<Self> {
        Err(unavailable())
    }

    fn try_acquire_devices(
        _label_prefix: &str,
        _max_devices: usize,
        _device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        _required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        Err(unavailable())
    }
}

impl ComputeDevice for RocmDevice {
    type Buffer<T: Pod> = RocmBuffer<T>;

    fn backend_name(&self) -> &'static str {
        "rocm"
    }

    fn device_info(&self) -> DeviceInfo {
        RocmDevice::device_info(self).clone()
    }

    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        _len: usize,
        _hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        Err(unavailable())
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        _len: usize,
        _hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        Err(unavailable())
    }

    fn upload_with_hint<T: Pod>(
        &self,
        _host: &[T],
        _hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        Err(unavailable())
    }

    fn download<T: Pod>(&self, _buffer: &Self::Buffer<T>, _out: &mut [T]) -> Result<()> {
        Err(unavailable())
    }

    fn download_owned<T: Pod>(&self, _buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        Err(unavailable())
    }

    fn write_buffer<T: Pod>(&self, _buffer: &Self::Buffer<T>, _host: &[T]) -> Result<()> {
        Err(unavailable())
    }

    fn write_sub_buffer<T: Pod>(
        &self,
        _buffer: &Self::Buffer<T>,
        _offset: usize,
        _host: &[T],
    ) -> Result<()> {
        Err(unavailable())
    }

    fn copy_buffer<T: Pod>(&self, _src: &Self::Buffer<T>, _dst: &Self::Buffer<T>) -> Result<()> {
        Err(unavailable())
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        RocmDevice::topology(self)
    }

    fn synchronize(&self) -> Result<()> {
        Err(unavailable())
    }
}
