use eunomia::Pod;
use hephaestus_core::{
    ComputeDevice, ComputeDeviceAcquisition, ComputeDeviceCapabilities, DeviceFeature,
    DeviceLimits, DevicePreference, HephaestusError, Result,
};

use crate::application::pipeline::PipelineKey;
use crate::infrastructure::buffer::CudaBuffer;
use hephaestus_core::FusionPipelineKey;

/// Stub CUDA device for builds without the `cuda` feature.
///
/// Acquisition always reports [`HephaestusError::AdapterUnavailable`], so a
/// consumer that binds generically (`<D: ComputeDevice>`) still compiles
/// against the CUDA backend but observes an honest "unavailable" failure
/// instead of a fabricated device. Rebuild with `--features cuda` to enable
/// the real backend. The transfer methods are unreachable (no instance is ever
/// constructed) but defined so the [`ComputeDevice`] contract is satisfied.
#[derive(Clone, Debug)]
pub struct CudaDevice {
    _private: core::convert::Infallible,
    #[expect(
        dead_code,
        reason = "stub never constructed; fields keep the contract shape"
    )]
    pub(crate) pipeline_cache:
        std::sync::Arc<moirai_sync::sync::ConcurrentHashMap<PipelineKey, ()>>,
    #[expect(
        dead_code,
        reason = "stub never constructed; fields keep the contract shape"
    )]
    pub(crate) fusion_pipeline_cache:
        std::sync::Arc<moirai_sync::sync::ConcurrentHashMap<FusionPipelineKey, ()>>,
    #[expect(
        dead_code,
        reason = "stub never constructed; fields keep the contract shape"
    )]
    topology: Option<std::sync::Arc<themis::GpuTopology>>,
}

impl CudaDevice {
    pub(crate) fn same_context(&self, other: &Self) -> bool {
        core::ptr::eq(self, other)
    }

    /// Report the CUDA backend unavailable in a `cuda`-feature-less build.
    pub fn device_count() -> Result<usize> {
        Self::unavailable()
    }

    /// Report the CUDA backend unavailable in a `cuda`-feature-less build.
    pub fn try_default() -> Result<Self> {
        Err(HephaestusError::AdapterUnavailable {
            message: "hephaestus-cuda built without the `cuda` feature; \
                      rebuild with --features cuda"
                .to_string(),
        })
    }

    /// Report the CUDA backend unavailable in a `cuda`-feature-less build.
    pub fn try_with_ordinal(_device_ordinal: usize) -> Result<Self> {
        Self::try_default()
    }

    /// The device topology snapshot captured at acquisition, when available.
    #[must_use]
    #[inline]
    pub fn topology(&self) -> Option<&themis::GpuTopology> {
        None
    }

    /// Return minimal identity metadata for the stub device.
    #[must_use]
    pub fn device_info(&self) -> &hephaestus_core::DeviceInfo {
        static INFO: std::sync::LazyLock<hephaestus_core::DeviceInfo> =
            std::sync::LazyLock::new(|| hephaestus_core::DeviceInfo::minimal("cuda"));
        &INFO
    }

    /// Stub implementation of bind.
    pub fn bind(&self) -> Result<()> {
        Self::unavailable()
    }
    /// Stub implementation of the free-memory query: no device, no memory.
    pub fn free_memory_bytes(&self) -> Result<u64> {
        Self::unavailable()
    }

    fn unavailable<R>() -> Result<R> {
        Err(HephaestusError::AdapterUnavailable {
            message: "hephaestus-cuda built without the `cuda` feature".to_string(),
        })
    }

    /// Copy a subset of a device buffer's contents into a host slice (device→host).
    pub fn download_sub_buffer<T: Pod>(
        &self,
        _buffer: &CudaBuffer<T>,
        _offset: usize,
        _out: &mut [T],
    ) -> Result<()> {
        Self::unavailable()
    }

    /// Overwrite a subset of a device buffer with host data (host→device).
    pub fn write_sub_buffer<T: Pod>(
        &self,
        _buffer: &CudaBuffer<T>,
        _offset: usize,
        _host: &[T],
    ) -> Result<()> {
        Self::unavailable()
    }
}

impl ComputeDeviceCapabilities for CudaDevice {
    fn device_limits(&self) -> DeviceLimits {
        match self._private {}
    }

    fn supports_device_feature(&self, _feature: DeviceFeature) -> bool {
        match self._private {}
    }
}

impl ComputeDeviceAcquisition for CudaDevice {
    fn try_acquire_device(
        _label: &str,
        _device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        _required_limits: DeviceLimits,
    ) -> Result<Self> {
        Self::try_default()
    }

    fn try_acquire_devices(
        _label_prefix: &str,
        _max_devices: usize,
        _device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        _required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        Self::try_default().map(|device| vec![device])
    }
}

impl ComputeDevice for CudaDevice {
    type Buffer<T: Pod> = CudaBuffer<T>;

    #[inline]
    fn backend_name(&self) -> &'static str {
        "cuda"
    }

    #[inline]
    fn device_info(&self) -> hephaestus_core::DeviceInfo {
        CudaDevice::device_info(self).clone()
    }

    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        _len: usize,
        _hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        Self::unavailable()
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        _len: usize,
        _hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        Self::unavailable()
    }

    fn upload_with_hint<T: Pod>(
        &self,
        _host: &[T],
        _hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        Self::unavailable()
    }

    fn download<T: Pod>(&self, _buffer: &Self::Buffer<T>, _out: &mut [T]) -> Result<()> {
        Self::unavailable()
    }

    fn download_owned<T: Pod>(&self, _buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        Self::unavailable()
    }

    fn write_buffer<T: Pod>(&self, _buffer: &Self::Buffer<T>, _host: &[T]) -> Result<()> {
        Self::unavailable()
    }

    fn write_sub_buffer<T: Pod>(
        &self,
        _buffer: &Self::Buffer<T>,
        _offset: usize,
        _host: &[T],
    ) -> Result<()> {
        Self::unavailable()
    }

    fn copy_buffer<T: Pod>(&self, _src: &Self::Buffer<T>, _dst: &Self::Buffer<T>) -> Result<()> {
        Self::unavailable()
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        CudaDevice::topology(self)
    }

    fn synchronize(&self) -> Result<()> {
        Self::unavailable()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquisition_reports_cuda_feature_requirement() {
        let error = CudaDevice::try_default().expect_err("CUDA is unavailable without the feature");
        match error {
            HephaestusError::AdapterUnavailable { message } => assert_eq!(
                message,
                "hephaestus-cuda built without the `cuda` feature; rebuild with --features cuda"
            ),
            other => panic!("expected adapter-unavailable error, got {other}"),
        }
    }
}
