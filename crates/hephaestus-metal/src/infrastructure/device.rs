use eunomia::Pod;
use hephaestus_core::{
    ComputeDevice, ComputeDeviceAcquisition, ComputeDeviceCapabilities, DeviceFeature,
    DeviceLimits, DevicePreference, Result,
};
use hephaestus_wgpu::{BatchGuard, StoragePoolStats, WgpuDevice};

use crate::infrastructure::buffer::MetalBuffer;

/// An acquired Metal compute device.
///
/// Implemented by wrapping a WGPU device configured to run only on the Metal backend.
#[derive(Clone, Debug)]
pub struct MetalDevice {
    pub(crate) inner: WgpuDevice,
}

impl MetalDevice {
    /// Acquire the default Metal compute device.
    ///
    /// # Errors
    ///
    /// [`hephaestus_core::HephaestusError::AdapterUnavailable`] if no Metal adapter can be acquired.
    pub fn try_default() -> Result<Self> {
        let inner = WgpuDevice::try_metal("hephaestus-metal-device")?;
        Ok(Self { inner })
    }

    /// Access the underlying `WgpuDevice` context.
    #[must_use]
    #[inline]
    pub fn wgpu_device(&self) -> &WgpuDevice {
        &self.inner
    }

    /// Access the underlying `themis::GpuTopology` snapshot.
    #[must_use]
    #[inline]
    pub fn topology(&self) -> Option<&themis::GpuTopology> {
        self.inner.topology()
    }

    /// Open a deferred command-encoder batching scope on this device.
    #[inline]
    pub fn begin_batch(&self) -> BatchGuard<'_> {
        self.inner.begin_batch()
    }

    /// Flush any pending deferred command-encoder batch without closing active
    /// batch guards.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by the flush.
    #[inline]
    pub fn flush_batch(&self) -> Result<()> {
        self.inner.flush_batch()
    }

    /// Execute `f` inside a deferred command-encoder batching scope and flush
    /// when `f` completes (if this is the outermost batch scope).
    ///
    /// # Errors
    ///
    /// Returns the error produced by `f`, or the flush error if `f` succeeded
    /// and flushing the outermost batch failed.
    #[inline]
    pub fn with_batch<R>(&self, f: impl FnOnce(&Self) -> Result<R>) -> Result<R> {
        let guard = self.begin_batch();
        let result = f(self);
        let end_result = guard.finish();
        let value = result?;
        end_result?;
        Ok(value)
    }

    /// Zero the logical copy-aligned range of `dst`, recording onto the active
    /// deferred batch encoder when a batch scope is open.
    ///
    /// # Errors
    ///
    /// Returns any ownership, alignment, or submission error reported by the backend.
    #[inline]
    pub fn clear_buffer_zero<T: Pod>(&self, dst: &MetalBuffer<T>) -> Result<()> {
        self.inner.clear_buffer_zero(&dst.inner)
    }

    /// Allocate an uninitialized storage buffer backed by the size-class slab pool.
    ///
    /// The returned [`MetalBuffer<T>`] reports exact `len()` matching the request
    /// while its underlying GPU allocation may be rounded up to a size-class slab.
    ///
    /// # Errors
    ///
    /// Returns [`hephaestus_core::HephaestusError::AllocationFailed`] if allocation fails.
    #[inline]
    pub fn allocate_uninitialized_slab<T: Pod>(&self, len: usize) -> Result<MetalBuffer<T>> {
        let inner = self.inner.allocate_uninitialized_slab(len)?;
        Ok(MetalBuffer { inner })
    }

    /// Return a uniquely owned storage buffer to the size-class slab pool for reuse.
    ///
    /// Callers must ensure no other clone of `buffer` is still referenced or
    /// queued for future mutations. Duplicate recycles of a handle already
    /// sitting in the pool are ignored.
    #[inline]
    pub fn recycle_storage_buffer<T: Pod>(&self, buffer: MetalBuffer<T>) {
        self.inner.recycle_storage_buffer(buffer.inner);
    }

    /// Snapshot current telemetry counters for the size-class storage slab pool.
    #[must_use]
    #[inline]
    pub fn storage_pool_stats(&self) -> StoragePoolStats {
        self.inner.storage_pool_stats()
    }

    /// Drop every idle buffer currently retained in the size-class storage slab pool.
    #[inline]
    pub fn drain_storage_pool(&self) {
        self.inner.drain_storage_pool();
    }

    /// Selectively evict cached dynamic-offset bind groups referencing any
    /// buffer in `buffers`, releasing their retained GPU handles without
    /// clearing unrelated hot entries.
    #[inline]
    pub fn evict_bind_group_cache_buffers(&self, buffers: &[&hephaestus_wgpu::wgpu::Buffer]) {
        self.inner.evict_bind_group_cache_buffers(buffers);
    }
}

impl ComputeDevice for MetalDevice {
    type Buffer<T: Pod> = MetalBuffer<T>;

    #[inline]
    fn backend_name(&self) -> &'static str {
        "metal"
    }

    #[inline]
    fn device_info(&self) -> hephaestus_core::DeviceInfo {
        let mut info = self.inner.device_info();
        info.backend = "metal";
        info
    }

    #[inline]
    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let inner = self.inner.alloc_zeroed_with_hint(len, hint)?;
        Ok(MetalBuffer { inner })
    }

    #[inline]
    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let inner = self.inner.alloc_uninitialized_with_hint(len, hint)?;
        Ok(MetalBuffer { inner })
    }

    #[inline]
    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let inner = self.inner.upload_with_hint(host, hint)?;
        Ok(MetalBuffer { inner })
    }

    #[inline]
    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<()> {
        self.inner.download(&buffer.inner, out)
    }

    #[inline]
    fn download_owned<T: Pod>(&self, buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        self.inner.download_owned(&buffer.inner)
    }

    #[inline]
    fn write_buffer<T: Pod>(&self, buffer: &Self::Buffer<T>, host: &[T]) -> Result<()> {
        self.inner.write_buffer(&buffer.inner, host)
    }

    #[inline]
    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &Self::Buffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        self.inner.write_sub_buffer(&buffer.inner, offset, host)
    }

    #[inline]
    fn copy_buffer<T: Pod>(&self, src: &Self::Buffer<T>, dst: &Self::Buffer<T>) -> Result<()> {
        self.inner.copy_buffer(&src.inner, &dst.inner)
    }

    #[inline]
    fn topology(&self) -> Option<&themis::GpuTopology> {
        MetalDevice::topology(self)
    }

    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }

    #[inline]
    fn accelerator_topology(&self) -> Option<hephaestus_core::AcceleratorTopology> {
        ComputeDevice::accelerator_topology(&self.inner)
    }

    #[inline]
    fn memory_profile(&self) -> hephaestus_core::MemoryProfile {
        ComputeDevice::memory_profile(&self.inner)
    }

    #[inline]
    fn dispatch_profile(&self) -> hephaestus_core::DispatchProfile {
        ComputeDevice::dispatch_profile(&self.inner)
    }

    #[inline]
    fn device_profile(&self) -> hephaestus_core::DeviceProfile {
        let mut profile = ComputeDevice::device_profile(&self.inner);
        profile.info.backend = "metal";
        profile
    }
}

impl ComputeDeviceCapabilities for MetalDevice {
    #[inline]
    fn device_limits(&self) -> DeviceLimits {
        ComputeDeviceCapabilities::device_limits(&self.inner)
    }

    #[inline]
    fn supports_device_feature(&self, feature: DeviceFeature) -> bool {
        ComputeDeviceCapabilities::supports_device_feature(&self.inner, feature)
    }
}

impl ComputeDeviceAcquisition for MetalDevice {
    fn try_acquire_device(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        WgpuDevice::try_metal_with_device_preference_and_optional_device_features_and_limits(
            label,
            device_preference,
            optional_features,
            required_limits,
        )
        .map(|inner| Self { inner })
    }

    fn try_acquire_devices(
        label_prefix: &str,
        max_devices: usize,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        WgpuDevice::try_enumerate_metal_with_optional_device_features_and_limits(
            label_prefix,
            max_devices,
            device_preference,
            optional_features,
            required_limits,
        )
        .map(|devices| devices.into_iter().map(|inner| Self { inner }).collect())
    }
}
