//! hephaestus-core provider trait implementations.

use super::{WgpuDevice, device_wait_deadline};
use crate::infrastructure::buffer::WgpuBuffer;
use core::marker::PhantomData;
use eunomia::Pod;
use hephaestus_core::{
    CommandStream, ComputeDevice, ComputeDeviceAcquisition, ComputeDeviceCapabilities,
    DeviceFeature, DeviceLimits, DevicePreference, HephaestusError, KernelDevice, Result,
    validate_buffer_size, validate_slice_alignment,
};

impl ComputeDevice for WgpuDevice {
    type Buffer<T: Pod> = WgpuBuffer<T>;

    #[inline]
    fn backend_name(&self) -> &'static str {
        "wgpu"
    }

    #[inline]
    fn device_info(&self) -> hephaestus_core::DeviceInfo {
        WgpuDevice::device_info(self)
    }

    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<WgpuBuffer<T>> {
        // WebGPU guarantees newly created buffers are zero-initialized. Keep
        // the ordinary zeroed contract explicit while sharing the allocation
        // path with callers that overwrite every element before reading.
        self.alloc_uninitialized_with_hint(len, hint)
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<WgpuBuffer<T>> {
        validate_buffer_size::<T>(len)?;
        let tier = Self::device_tier(hint)?;
        let size = self.storage_size::<T>(len)?;
        let buffer = self.allocate_storage("hephaestus-storage", size, None)?;
        Ok(WgpuBuffer {
            buffer,
            len,
            tier,
            owner: self.pipeline_cache.clone(),
            marker: PhantomData,
        })
    }

    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<WgpuBuffer<T>> {
        validate_slice_alignment(host)?;
        let padded_len = self.storage_size::<T>(host.len())?;
        let tier = Self::device_tier(hint)?;
        let buffer = Self::with_padded_host_bytes(host, |payload| {
            self.allocate_storage("hephaestus-upload", padded_len, Some(payload))
        })?;
        Ok(WgpuBuffer {
            buffer,
            len: host.len(),
            tier,
            owner: self.pipeline_cache.clone(),
            marker: PhantomData,
        })
    }

    fn download<T: Pod>(&self, buffer: &WgpuBuffer<T>, out: &mut [T]) -> Result<()> {
        self.download_into(buffer, out, device_wait_deadline())
    }

    fn download_owned<T: Pod>(&self, buffer: &WgpuBuffer<T>) -> Result<Vec<T>> {
        hephaestus_core::download_owned_into_vec!(T, buffer.len, "WGPU host download", |out| {
            self.download_into_uninit(buffer, out, device_wait_deadline())
        })
    }

    fn write_buffer<T: Pod>(&self, buffer: &WgpuBuffer<T>, host: &[T]) -> Result<()> {
        validate_slice_alignment(host)?;
        if host.len() != buffer.len {
            return Err(HephaestusError::LengthMismatch {
                host_len: host.len(),
                device_len: buffer.len,
            });
        }
        Self::with_padded_host_bytes(host, |payload| self.write_bytes(buffer, 0, payload))
    }

    #[inline]
    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        WgpuDevice::write_sub_buffer(self, buffer, offset, host)
    }

    fn copy_buffer<T: Pod>(&self, src: &WgpuBuffer<T>, dst: &WgpuBuffer<T>) -> Result<()> {
        let mut stream = self.stream()?;
        stream.copy(src, dst)?;
        // Wait on this copy's own submission index; a whole-queue
        // `synchronize` would also drain every unrelated prior submission.
        let submission_index = stream.submit_indexed()?;
        self.wait_for_queue(
            Some(submission_index),
            device_wait_deadline(),
            "copy_buffer submission wait",
        )
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        WgpuDevice::topology(self)
    }

    fn synchronize(&self) -> Result<()> {
        self.wait_for_queue(None, device_wait_deadline(), "device synchronize")
    }

    fn dispatch_profile(&self) -> hephaestus_core::DispatchProfile {
        use hephaestus_core::PrecisionSet;
        let info = ComputeDevice::device_info(self);
        let topo = self.accelerator_topology();
        let mut profile = hephaestus_core::DispatchProfile::from_device_info(&info, topo.as_ref());
        let mut supported = PrecisionSet::F32
            .union(PrecisionSet::I32)
            .union(PrecisionSet::U32);
        let mut preferred = PrecisionSet::F32;
        if ComputeDeviceCapabilities::supports_device_feature(self, DeviceFeature::ShaderF16) {
            supported = supported.union(PrecisionSet::F16);
            preferred = preferred.union(PrecisionSet::F16);
        }
        if ComputeDeviceCapabilities::supports_device_feature(self, DeviceFeature::ShaderF64) {
            supported = supported.union(PrecisionSet::F64);
        }
        profile.supported_precisions = supported;
        profile.preferred_precisions = preferred;
        profile
    }
}

impl ComputeDeviceCapabilities for WgpuDevice {
    #[inline]
    fn device_limits(&self) -> DeviceLimits {
        WgpuDevice::device_limits(self)
    }

    #[inline]
    fn supports_device_feature(&self, feature: DeviceFeature) -> bool {
        WgpuDevice::supports_device_feature(self, feature)
    }
}

impl ComputeDeviceAcquisition for WgpuDevice {
    fn try_acquire_device(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        Self::try_with_device_preference_and_optional_device_features_and_limits(
            label,
            device_preference,
            optional_features,
            required_limits,
        )
    }

    fn try_acquire_devices(
        label_prefix: &str,
        max_devices: usize,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        let mut config = hephaestus_core::SystemDiscoveryConfig::gpus_only()
            .with_label_prefix(label_prefix)
            .with_preference(device_preference)
            .with_optional_features(optional_features.to_vec())
            .with_required_limits(required_limits)
            .with_max_devices_per_backend(max_devices);
        let (hw_devices, _, _) = Self::try_enumerate_system_devices(&config, None);
        if !hw_devices.is_empty() || max_devices == 0 {
            return Ok(hw_devices);
        }
        config.include_software_gpus = true;
        let (all_devices, _, _) = Self::try_enumerate_system_devices(&config, None);
        Ok(all_devices)
    }
}
