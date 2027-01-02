//! Heterogeneous multi-vendor device discovery and complete-system utilization.
//!
//! [`SystemDevices::discover`](crate::system::SystemDevices::discover) probes every enabled backend — native NVIDIA
//! CUDA, native AMD ROCm/HIP, portable WGPU (Vulkan/Metal covering Intel Arc,
//! Intel integrated GPUs, AMD Radeon, NVIDIA, and Apple Silicon), and the host
//! CPU (`hephaestus-host`) — deduplicates physical GPUs exposed through both a
//! native vendor runtime and WGPU, and exposes one uniform pool for concurrent
//! proportional execution across the whole machine.

use core::ops::Range;

use eunomia::Pod;
use hephaestus_core::{
    AcceleratorTopology, BackendDiagnostic, BackendProbeStatus, ComputeDevice,
    ComputeDeviceCapabilities, DeviceBuffer, DeviceFeature, DeviceInfo, DeviceKind, DeviceLimits,
    DevicePreference, DeviceProfile, DeviceVendor, DeviceWorkSlice, DispatchExecutor,
    DispatchProfile, DispatchRegulator, DispatchTelemetry, HephaestusError, MemoryDomainId,
    MemoryProfile, MemoryRegulator, MemoryReservation, Result, SystemDiscoveryConfig,
    SystemDiscoveryReport, SystemMemoryRegulator, TransferPlan, WorkloadSpec, partition_work,
    transfer_buffer, transfer_buffer_into,
};

#[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
use hephaestus_core::NativeDeviceClaims;

/// Type-erased typed buffer owned by one [`SystemDevice`].
#[non_exhaustive]
pub enum SystemBuffer<T: Pod> {
    /// Buffer residing on a native CUDA device.
    #[cfg(feature = "cuda")]
    Cuda(hephaestus_cuda::CudaBuffer<T>),
    /// Buffer residing on a native ROCm/HIP device.
    #[cfg(feature = "rocm")]
    Rocm(hephaestus_rocm::RocmBuffer<T>),
    /// Buffer residing on a WGPU device (Vulkan/Metal).
    #[cfg(feature = "wgpu")]
    Wgpu(hephaestus_wgpu::WgpuBuffer<T>),
    /// Buffer residing on a dedicated Apple Metal device.
    #[cfg(feature = "metal")]
    Metal(hephaestus_metal::MetalBuffer<T>),
    /// Buffer residing in host CPU memory.
    #[cfg(feature = "host")]
    Host(hephaestus_host::HostBuffer<T>),
}

impl<T: Pod> DeviceBuffer<T> for SystemBuffer<T> {
    fn len(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => buf.len(),
            #[cfg(feature = "rocm")]
            Self::Rocm(buf) => buf.len(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(buf) => buf.len(),
            #[cfg(feature = "metal")]
            Self::Metal(buf) => buf.len(),
            #[cfg(feature = "host")]
            Self::Host(buf) => buf.len(),
        }
    }

    fn tier(&self) -> themis::MemoryTier {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(buf) => buf.tier(),
            #[cfg(feature = "rocm")]
            Self::Rocm(buf) => buf.tier(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(buf) => buf.tier(),
            #[cfg(feature = "metal")]
            Self::Metal(buf) => buf.tier(),
            #[cfg(feature = "host")]
            Self::Host(buf) => buf.tier(),
        }
    }
}

/// One device-resident shard returned by [`SystemDevices::scatter`] and
/// consumed by [`SystemDevices::gather`]: `(device_index, range, buffer)`.
pub type SystemShard<T> = (usize, Range<usize>, SystemBuffer<T>);

/// Handle to any discovered compute device across enabled backends.
#[non_exhaustive]
#[expect(
    clippy::large_enum_variant,
    reason = "one SystemDevice per discovered hardware device; avoids Box indirection on every dispatch"
)]
#[derive(Clone, Debug)]
pub enum SystemDevice {
    /// Native NVIDIA CUDA device.
    #[cfg(feature = "cuda")]
    Cuda(hephaestus_cuda::CudaDevice),
    /// Native AMD ROCm/HIP device.
    #[cfg(feature = "rocm")]
    Rocm(hephaestus_rocm::RocmDevice),
    /// Portable WGPU device (Vulkan/Metal: Intel Arc, Intel iGPU, AMD, NVIDIA, Apple).
    #[cfg(feature = "wgpu")]
    Wgpu(hephaestus_wgpu::WgpuDevice),
    /// Dedicated Apple Metal device.
    #[cfg(feature = "metal")]
    Metal(hephaestus_metal::MetalDevice),
    /// Host CPU execution device.
    #[cfg(feature = "host")]
    Host(hephaestus_host::HostDevice),
}

impl SystemDevice {
    /// Borrow the underlying CUDA device when this variant is [`Self::Cuda`].
    #[cfg(feature = "cuda")]
    #[must_use]
    pub const fn as_cuda(&self) -> Option<&hephaestus_cuda::CudaDevice> {
        match self {
            Self::Cuda(device) => Some(device),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Borrow the underlying ROCm device when this variant is [`Self::Rocm`].
    #[cfg(feature = "rocm")]
    #[must_use]
    pub const fn as_rocm(&self) -> Option<&hephaestus_rocm::RocmDevice> {
        match self {
            Self::Rocm(device) => Some(device),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Borrow the underlying WGPU device when this variant is [`Self::Wgpu`].
    #[cfg(feature = "wgpu")]
    #[must_use]
    pub const fn as_wgpu(&self) -> Option<&hephaestus_wgpu::WgpuDevice> {
        match self {
            Self::Wgpu(device) => Some(device),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Borrow the underlying Metal device when this variant is [`Self::Metal`].
    #[cfg(feature = "metal")]
    #[must_use]
    pub const fn as_metal(&self) -> Option<&hephaestus_metal::MetalDevice> {
        match self {
            Self::Metal(device) => Some(device),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Borrow the underlying host CPU device when this variant is [`Self::Host`].
    #[cfg(feature = "host")]
    #[must_use]
    pub const fn as_host(&self) -> Option<&hephaestus_host::HostDevice> {
        match self {
            Self::Host(device) => Some(device),
            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Return backend-neutral hardware identity metadata for this device.
    #[must_use]
    pub fn info(&self) -> DeviceInfo {
        ComputeDevice::device_info(self)
    }

    /// Return the classified hardware vendor for this device.
    #[must_use]
    pub fn vendor(&self) -> DeviceVendor {
        self.info().vendor
    }

    /// Return the physical execution class for this device.
    #[must_use]
    pub fn kind(&self) -> DeviceKind {
        self.info().kind
    }

    /// Return `true` when this device is a GPU (including software adapters).
    #[must_use]
    pub fn is_gpu(&self) -> bool {
        self.kind().is_gpu()
    }

    /// Return `true` when this device is the host CPU.
    #[must_use]
    pub fn is_cpu(&self) -> bool {
        self.kind().is_cpu()
    }

    /// Compute a deterministic non-zero relative weight for heterogeneous work
    /// partitioning.
    #[must_use]
    pub fn relative_weight(&self) -> u64 {
        let limits = self.device_limits();
        self.info()
            .relative_compute_weight(self.topology(), Some(&limits))
    }

    /// Copy `src` from `self` into a newly allocated buffer on `dst_device`.
    ///
    /// Uses a device-local copy when both handles reference the same backend
    /// device variant; otherwise stages through host memory via
    /// [`transfer_buffer`].
    pub fn transfer_to<T: Pod>(
        &self,
        src: &SystemBuffer<T>,
        dst_device: &Self,
    ) -> Result<SystemBuffer<T>> {
        if self.same_device(dst_device) {
            let dst = dst_device.alloc_uninitialized::<T>(src.len())?;
            self.copy_buffer(src, &dst)?;
            return Ok(dst);
        }
        transfer_buffer(self, src, dst_device)
    }

    /// Copy `src` from `self` into an existing equal-length buffer on
    /// `dst_device`.
    pub fn transfer_into<T: Pod>(
        &self,
        src: &SystemBuffer<T>,
        dst_device: &Self,
        dst: &SystemBuffer<T>,
    ) -> Result<()> {
        if self.same_device(dst_device) {
            return self.copy_buffer(src, dst);
        }
        transfer_buffer_into(self, src, dst_device, dst)
    }

    fn same_device(&self, other: &Self) -> bool {
        #[allow(unreachable_patterns)]
        match (self, other) {
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(a), Self::Wgpu(b)) => std::sync::Arc::ptr_eq(a.device(), b.device()),
            #[cfg(feature = "metal")]
            (Self::Metal(a), Self::Metal(b)) => {
                std::sync::Arc::ptr_eq(a.wgpu_device().device(), b.wgpu_device().device())
            }
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => hephaestus_core::DeviceApi::same_device(a, b),
            #[cfg(feature = "rocm")]
            (Self::Rocm(a), Self::Rocm(b)) => hephaestus_core::DeviceApi::same_device(a, b),
            #[cfg(feature = "host")]
            (Self::Host(_), Self::Host(_)) => true,
            _ => false,
        }
    }
}

fn buffer_mismatch() -> HephaestusError {
    HephaestusError::DispatchFailed {
        message: "SystemBuffer belongs to a different backend than SystemDevice".to_owned(),
    }
}

impl ComputeDevice for SystemDevice {
    type Buffer<T: Pod> = SystemBuffer<T>;

    fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.backend_name(),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.backend_name(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => d.backend_name(),
            #[cfg(feature = "metal")]
            Self::Metal(d) => d.backend_name(),
            #[cfg(feature = "host")]
            Self::Host(d) => d.backend_name(),
        }
    }

    fn device_info(&self) -> DeviceInfo {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => ComputeDevice::device_info(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => ComputeDevice::device_info(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDevice::device_info(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDevice::device_info(d),
            #[cfg(feature = "host")]
            Self::Host(d) => ComputeDevice::device_info(d),
        }
    }

    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.alloc_zeroed_with_hint(len, hint).map(SystemBuffer::Cuda),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.alloc_zeroed_with_hint(len, hint).map(SystemBuffer::Rocm),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => d.alloc_zeroed_with_hint(len, hint).map(SystemBuffer::Wgpu),
            #[cfg(feature = "metal")]
            Self::Metal(d) => d.alloc_zeroed_with_hint(len, hint).map(SystemBuffer::Metal),
            #[cfg(feature = "host")]
            Self::Host(d) => d.alloc_zeroed_with_hint(len, hint).map(SystemBuffer::Host),
        }
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d
                .alloc_uninitialized_with_hint(len, hint)
                .map(SystemBuffer::Cuda),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d
                .alloc_uninitialized_with_hint(len, hint)
                .map(SystemBuffer::Rocm),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => d
                .alloc_uninitialized_with_hint(len, hint)
                .map(SystemBuffer::Wgpu),
            #[cfg(feature = "metal")]
            Self::Metal(d) => d
                .alloc_uninitialized_with_hint(len, hint)
                .map(SystemBuffer::Metal),
            #[cfg(feature = "host")]
            Self::Host(d) => d
                .alloc_uninitialized_with_hint(len, hint)
                .map(SystemBuffer::Host),
        }
    }

    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.upload_with_hint(host, hint).map(SystemBuffer::Cuda),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.upload_with_hint(host, hint).map(SystemBuffer::Rocm),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => d.upload_with_hint(host, hint).map(SystemBuffer::Wgpu),
            #[cfg(feature = "metal")]
            Self::Metal(d) => d.upload_with_hint(host, hint).map(SystemBuffer::Metal),
            #[cfg(feature = "host")]
            Self::Host(d) => d.upload_with_hint(host, hint).map(SystemBuffer::Host),
        }
    }

    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<()> {
        match (self, buffer) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(d), SystemBuffer::Cuda(b)) => d.download(b, out),
            #[cfg(feature = "rocm")]
            (Self::Rocm(d), SystemBuffer::Rocm(b)) => d.download(b, out),
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(d), SystemBuffer::Wgpu(b)) => d.download(b, out),
            #[cfg(feature = "metal")]
            (Self::Metal(d), SystemBuffer::Metal(b)) => d.download(b, out),
            #[cfg(feature = "host")]
            (Self::Host(d), SystemBuffer::Host(b)) => d.download(b, out),
            #[allow(unreachable_patterns)]
            _ => Err(buffer_mismatch()),
        }
    }

    fn download_owned<T: Pod>(&self, buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        match (self, buffer) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(d), SystemBuffer::Cuda(b)) => d.download_owned(b),
            #[cfg(feature = "rocm")]
            (Self::Rocm(d), SystemBuffer::Rocm(b)) => d.download_owned(b),
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(d), SystemBuffer::Wgpu(b)) => d.download_owned(b),
            #[cfg(feature = "metal")]
            (Self::Metal(d), SystemBuffer::Metal(b)) => d.download_owned(b),
            #[cfg(feature = "host")]
            (Self::Host(d), SystemBuffer::Host(b)) => d.download_owned(b),
            #[allow(unreachable_patterns)]
            _ => Err(buffer_mismatch()),
        }
    }

    fn write_buffer<T: Pod>(&self, buffer: &Self::Buffer<T>, host: &[T]) -> Result<()> {
        match (self, buffer) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(d), SystemBuffer::Cuda(b)) => d.write_buffer(b, host),
            #[cfg(feature = "rocm")]
            (Self::Rocm(d), SystemBuffer::Rocm(b)) => d.write_buffer(b, host),
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(d), SystemBuffer::Wgpu(b)) => d.write_buffer(b, host),
            #[cfg(feature = "metal")]
            (Self::Metal(d), SystemBuffer::Metal(b)) => d.write_buffer(b, host),
            #[cfg(feature = "host")]
            (Self::Host(d), SystemBuffer::Host(b)) => d.write_buffer(b, host),
            #[allow(unreachable_patterns)]
            _ => Err(buffer_mismatch()),
        }
    }

    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &Self::Buffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        match (self, buffer) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(d), SystemBuffer::Cuda(b)) => d.write_sub_buffer(b, offset, host),
            #[cfg(feature = "rocm")]
            (Self::Rocm(d), SystemBuffer::Rocm(b)) => d.write_sub_buffer(b, offset, host),
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(d), SystemBuffer::Wgpu(b)) => d.write_sub_buffer(b, offset, host),
            #[cfg(feature = "metal")]
            (Self::Metal(d), SystemBuffer::Metal(b)) => d.write_sub_buffer(b, offset, host),
            #[cfg(feature = "host")]
            (Self::Host(d), SystemBuffer::Host(b)) => d.write_sub_buffer(b, offset, host),
            #[allow(unreachable_patterns)]
            _ => Err(buffer_mismatch()),
        }
    }

    fn copy_buffer<T: Pod>(&self, src: &Self::Buffer<T>, dst: &Self::Buffer<T>) -> Result<()> {
        match (self, src, dst) {
            #[cfg(feature = "cuda")]
            (Self::Cuda(d), SystemBuffer::Cuda(s), SystemBuffer::Cuda(t)) => d.copy_buffer(s, t),
            #[cfg(feature = "rocm")]
            (Self::Rocm(d), SystemBuffer::Rocm(s), SystemBuffer::Rocm(t)) => d.copy_buffer(s, t),
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(d), SystemBuffer::Wgpu(s), SystemBuffer::Wgpu(t)) => d.copy_buffer(s, t),
            #[cfg(feature = "metal")]
            (Self::Metal(d), SystemBuffer::Metal(s), SystemBuffer::Metal(t)) => d.copy_buffer(s, t),
            #[cfg(feature = "host")]
            (Self::Host(d), SystemBuffer::Host(s), SystemBuffer::Host(t)) => d.copy_buffer(s, t),
            #[allow(unreachable_patterns)]
            _ => Err(buffer_mismatch()),
        }
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => ComputeDevice::topology(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => ComputeDevice::topology(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDevice::topology(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDevice::topology(d),
            #[cfg(feature = "host")]
            Self::Host(d) => ComputeDevice::topology(d),
        }
    }

    fn synchronize(&self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.synchronize(),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.synchronize(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => d.synchronize(),
            #[cfg(feature = "metal")]
            Self::Metal(d) => d.synchronize(),
            #[cfg(feature = "host")]
            Self::Host(d) => d.synchronize(),
        }
    }

    fn accelerator_topology(&self) -> Option<AcceleratorTopology> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => ComputeDevice::accelerator_topology(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => ComputeDevice::accelerator_topology(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDevice::accelerator_topology(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDevice::accelerator_topology(d),
            #[cfg(feature = "host")]
            Self::Host(d) => ComputeDevice::accelerator_topology(d),
        }
    }

    fn memory_profile(&self) -> MemoryProfile {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => ComputeDevice::memory_profile(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => ComputeDevice::memory_profile(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDevice::memory_profile(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDevice::memory_profile(d),
            #[cfg(feature = "host")]
            Self::Host(d) => ComputeDevice::memory_profile(d),
        }
    }

    fn dispatch_profile(&self) -> DispatchProfile {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => ComputeDevice::dispatch_profile(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => ComputeDevice::dispatch_profile(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDevice::dispatch_profile(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDevice::dispatch_profile(d),
            #[cfg(feature = "host")]
            Self::Host(d) => ComputeDevice::dispatch_profile(d),
        }
    }

    fn device_profile(&self) -> DeviceProfile {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => ComputeDevice::device_profile(d),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => ComputeDevice::device_profile(d),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDevice::device_profile(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDevice::device_profile(d),
            #[cfg(feature = "host")]
            Self::Host(d) => ComputeDevice::device_profile(d),
        }
    }
}

impl ComputeDeviceCapabilities for SystemDevice {
    fn device_limits(&self) -> DeviceLimits {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.device_limits(),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.device_limits(),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDeviceCapabilities::device_limits(d),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDeviceCapabilities::device_limits(d),
            #[cfg(feature = "host")]
            Self::Host(d) => d.device_limits(),
        }
    }

    fn supports_device_feature(&self, feature: DeviceFeature) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => d.supports_device_feature(feature),
            #[cfg(feature = "rocm")]
            Self::Rocm(d) => d.supports_device_feature(feature),
            #[cfg(feature = "wgpu")]
            Self::Wgpu(d) => ComputeDeviceCapabilities::supports_device_feature(d, feature),
            #[cfg(feature = "metal")]
            Self::Metal(d) => ComputeDeviceCapabilities::supports_device_feature(d, feature),
            #[cfg(feature = "host")]
            Self::Host(d) => d.supports_device_feature(feature),
        }
    }
}

/// Collection of every discovered compute device in a heterogeneous system,
/// with proportional work partitioning and concurrent multi-device dispatch.
#[derive(Debug)]
pub struct SystemDevices {
    devices: Vec<SystemDevice>,
    weights: Vec<u64>,
    report: SystemDiscoveryReport,
}

impl SystemDevices {
    /// Discover devices across all compiled and enabled backends according to
    /// `config`, deduplicating physical GPUs shared between native vendor
    /// runtimes (CUDA/ROCm) and WGPU.
    #[must_use]
    pub fn discover(config: &SystemDiscoveryConfig) -> Self {
        let mut devices = Vec::new();
        #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
        let mut native_claims = NativeDeviceClaims::default();

        let diagnostics = vec![
            // 1. Native NVIDIA CUDA.
            probe_cuda(
                config,
                &mut devices,
                #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
                &mut native_claims,
            ),
            // 2. Native AMD ROCm/HIP.
            probe_rocm(
                config,
                &mut devices,
                #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
                &mut native_claims,
            ),
            // 3. Portable WGPU (Intel Arc, Intel iGPU, AMD Vulkan, NVIDIA Vulkan, Apple Metal).
            probe_wgpu(
                config,
                &mut devices,
                #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
                &mut native_claims,
            ),
            // 4. Dedicated Apple Metal backend (deduplicated against WGPU when both are enabled).
            probe_metal(config, &mut devices),
            // 5. Host CPU.
            probe_host(config, &mut devices),
        ];

        // Deterministic preference-ordered sorting.
        devices.sort_by_key(|device| {
            let info = device.info();
            let tier = sort_tier(&info, config.device_preference);
            let weight = device.relative_weight();
            (tier, u64::MAX - weight, info.backend_ordinal)
        });

        let weights = devices.iter().map(SystemDevice::relative_weight).collect();

        Self {
            devices,
            weights,
            report: SystemDiscoveryReport {
                backends: diagnostics,
            },
        }
    }

    /// Borrow all discovered devices in ranked order.
    #[must_use]
    pub fn devices(&self) -> &[SystemDevice] {
        &self.devices
    }

    /// Total number of discovered devices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.devices.len()
    }

    /// Return `true` when no usable devices were discovered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.devices.is_empty()
    }

    /// Return the per-backend discovery diagnostics report.
    #[must_use]
    pub const fn report(&self) -> &SystemDiscoveryReport {
        &self.report
    }

    /// Iterate over all discovered GPU devices (including software adapters).
    pub fn gpus(&self) -> impl Iterator<Item = &SystemDevice> {
        self.devices.iter().filter(|d| d.is_gpu())
    }

    /// Iterate over all discovered discrete GPUs.
    pub fn discrete_gpus(&self) -> impl Iterator<Item = &SystemDevice> {
        self.devices
            .iter()
            .filter(|d| d.kind() == DeviceKind::DiscreteGpu)
    }

    /// Iterate over all discovered integrated GPUs.
    pub fn integrated_gpus(&self) -> impl Iterator<Item = &SystemDevice> {
        self.devices
            .iter()
            .filter(|d| d.kind() == DeviceKind::IntegratedGpu)
    }

    /// Return the host CPU device when present in this pool.
    #[must_use]
    pub fn cpu(&self) -> Option<&SystemDevice> {
        self.devices.iter().find(|d| d.is_cpu())
    }

    /// Iterate over all discovered devices belonging to `vendor`.
    pub fn by_vendor(&self, vendor: DeviceVendor) -> impl Iterator<Item = &SystemDevice> {
        self.devices.iter().filter(move |d| d.vendor() == vendor)
    }

    /// Iterate over all discovered devices matching `kind`.
    pub fn by_kind(&self, kind: DeviceKind) -> impl Iterator<Item = &SystemDevice> {
        self.devices.iter().filter(move |d| d.kind() == kind)
    }

    /// Current per-device weights used for [`Self::partition`],
    /// [`Self::scatter`], and [`Self::execute_partitioned`].
    #[must_use]
    pub fn weights(&self) -> &[u64] {
        &self.weights
    }

    /// Override per-device weights (e.g. after runtime benchmarking).
    ///
    /// Returns [`HephaestusError::LengthMismatch`] when `weights.len()` does
    /// not equal [`Self::len`].
    pub fn set_weights(&mut self, weights: Vec<u64>) -> Result<()> {
        if weights.len() != self.devices.len() {
            return Err(HephaestusError::LengthMismatch {
                host_len: weights.len(),
                device_len: self.devices.len(),
            });
        }
        self.weights = weights;
        Ok(())
    }

    /// Partition `0..total_items` across all active devices proportionally to
    /// [`Self::weights`].
    #[must_use]
    pub fn partition(&self, total_items: usize, alignment: usize) -> Vec<DeviceWorkSlice> {
        partition_work(total_items, &self.weights, alignment)
    }

    /// Execute `f` concurrently across every participating device on its
    /// assigned range from [`Self::partition`].
    ///
    /// Returns `(device_index, range, result)` in partition order, or the
    /// first error produced by any device.
    pub fn execute_partitioned<R, F>(
        &self,
        total_items: usize,
        alignment: usize,
        f: F,
    ) -> Result<Vec<(usize, Range<usize>, R)>>
    where
        R: Send,
        F: Fn(usize, &SystemDevice, Range<usize>) -> Result<R> + Sync,
    {
        let slices = self.partition(total_items, alignment);
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        let results: Vec<Result<(usize, Range<usize>, R)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = slices
                .into_iter()
                .map(|slice| {
                    let device = &self.devices[slice.device_index];
                    let f = &f;
                    scope.spawn(move || {
                        let out = f(slice.device_index, device, slice.range.clone())?;
                        Ok((slice.device_index, slice.range, out))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(HephaestusError::DispatchFailed {
                            message: "worker thread panicked during partitioned execution"
                                .to_owned(),
                        })
                    })
                })
                .collect()
        });
        results.into_iter().collect()
    }

    /// Concurrently upload proportional slices of `host` across all
    /// participating devices.
    pub fn scatter<T: Pod + Send + Sync>(
        &self,
        host: &[T],
        alignment: usize,
    ) -> Result<Vec<SystemShard<T>>> {
        self.execute_partitioned(host.len(), alignment, |_idx, device, range| {
            device.upload(&host[range])
        })
    }

    /// Concurrently download all shards from their owning devices and
    /// reassemble them into a single contiguous host `Vec<T>` of length
    /// `total_len`.
    pub fn gather<T: Pod + Send + Sync>(
        &self,
        shards: &[SystemShard<T>],
        total_len: usize,
    ) -> Result<Vec<T>> {
        for (device_index, range, buffer) in shards {
            if *device_index >= self.devices.len() {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "shard references device index {device_index} (only {} devices present)",
                        self.devices.len()
                    ),
                });
            }
            if range.end > total_len || range.start > range.end {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "shard range {range:?} is out of bounds for total length {total_len}"
                    ),
                });
            }
            if range.len() != buffer.len() {
                return Err(HephaestusError::LengthMismatch {
                    host_len: range.len(),
                    device_len: buffer.len(),
                });
            }
        }

        let downloaded: Vec<Result<(Range<usize>, Vec<T>)>> = std::thread::scope(|scope| {
            let handles: Vec<_> = shards
                .iter()
                .map(|(device_index, range, buffer)| {
                    let device = &self.devices[*device_index];
                    let range = range.clone();
                    scope.spawn(move || {
                        let data = device.download_owned(buffer)?;
                        Ok((range, data))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(HephaestusError::TransferFailed {
                            message: "worker thread panicked during shard gather".to_owned(),
                        })
                    })
                })
                .collect()
        });

        let mut out = vec![T::zeroed(); total_len];
        for item in downloaded {
            let (range, data) = item?;
            out[range].copy_from_slice(&data);
        }
        Ok(out)
    }

    /// Synchronize every discovered device concurrently.
    pub fn synchronize_all(&self) -> Result<()> {
        let outcomes: Vec<Result<()>> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .devices
                .iter()
                .map(|device| scope.spawn(move || device.synchronize()))
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(HephaestusError::TransferFailed {
                            message: "worker thread panicked during synchronize_all".to_owned(),
                        })
                    })
                })
                .collect()
        });
        for outcome in outcomes {
            outcome?;
        }
        Ok(())
    }

    /// Return complete [`DeviceProfile`] snapshots (including live
    /// [`DeviceLimits`]) for every discovered device.
    #[must_use]
    pub fn profiles(&self) -> Vec<DeviceProfile> {
        self.devices
            .iter()
            .map(|device| {
                let mut profile = ComputeDevice::device_profile(device);
                profile.limits = Some(device.device_limits());
                profile
            })
            .collect()
    }

    /// Return the deduplicated sorted set of [`MemoryDomainId`]s present in
    /// this pool.
    #[must_use]
    pub fn memory_domains(&self) -> Vec<MemoryDomainId> {
        let mut domains: Vec<MemoryDomainId> = self
            .devices
            .iter()
            .map(|d| ComputeDevice::memory_profile(d).locality.memory_domain)
            .collect();
        domains.sort();
        domains.dedup();
        domains
    }

    /// Compute the recommended [`TransferPlan`] between two devices in this pool.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when either index is
    /// out of bounds.
    pub fn transfer_plan(&self, src_index: usize, dst_index: usize) -> Result<TransferPlan> {
        let src =
            self.devices
                .get(src_index)
                .ok_or_else(|| HephaestusError::InvalidConfiguration {
                    message: format!(
                        "source device index {src_index} is out of bounds ({} devices)",
                        self.devices.len()
                    ),
                })?;
        let dst =
            self.devices
                .get(dst_index)
                .ok_or_else(|| HephaestusError::InvalidConfiguration {
                    message: format!(
                        "destination device index {dst_index} is out of bounds ({} devices)",
                        self.devices.len()
                    ),
                })?;
        Ok(TransferPlan::between(
            &ComputeDevice::device_profile(src),
            &ComputeDevice::device_profile(dst),
        ))
    }

    /// Return indices of devices whose capabilities satisfy `spec`.
    #[must_use]
    pub fn devices_for_workload(&self, spec: &WorkloadSpec) -> Vec<usize> {
        self.devices
            .iter()
            .enumerate()
            .filter_map(|(idx, device)| {
                let profile = ComputeDevice::dispatch_profile(device);
                let ok = profile
                    .supported_precisions
                    .contains_all(spec.required_precision)
                    && profile.supported_workloads.contains(spec.kind)
                    && (!spec.requires_dynamic_shapes || profile.supports_dynamic_shapes);
                ok.then_some(idx)
            })
            .collect()
    }

    /// Construct a default [`SystemMemoryRegulator`] initialized from the
    /// pool's current device profiles.
    #[must_use]
    pub fn default_memory_regulator(&self) -> SystemMemoryRegulator {
        SystemMemoryRegulator::from_profiles(&self.profiles())
    }

    /// Execute `f` across devices regulated by **Moirai** ([`DispatchRegulator`]
    /// + [`DispatchExecutor`]) and **Mnemosyne** ([`MemoryRegulator`]).
    ///
    /// Each participating shard reserves its estimated byte footprint before
    /// execution (releasing it automatically on completion or error), runs
    /// through `executor`, and feeds measured throughput/failure telemetry back
    /// into `dispatch`.
    ///
    /// # Errors
    ///
    /// Returns the first memory-admission error or shard execution error.
    pub fn execute_regulated<R, F>(
        &self,
        spec: &WorkloadSpec,
        dispatch: &dyn DispatchRegulator,
        memory: &dyn MemoryRegulator,
        executor: &dyn DispatchExecutor,
        f: F,
    ) -> Result<Vec<(usize, Range<usize>, R)>>
    where
        R: Send,
        F: Fn(usize, &SystemDevice, Range<usize>) -> Result<R> + Sync,
    {
        let profiles = self.profiles();
        let slices = dispatch.plan_dispatch(&profiles, &self.weights, memory, spec);
        if slices.is_empty() {
            return Ok(Vec::new());
        }

        for slice in &slices {
            if slice.device_index >= self.devices.len() {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "dispatch regulator returned device index {} (only {} devices present)",
                        slice.device_index,
                        self.devices.len()
                    ),
                });
            }
            if slice.range.start > slice.range.end || slice.range.end > spec.total_items {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "dispatch regulator returned out-of-bounds slice {:?} for {} total items",
                        slice.range, spec.total_items
                    ),
                });
            }
        }

        let mut reservations: Vec<MemoryReservation> = Vec::with_capacity(slices.len());
        for slice in &slices {
            let mem = &profiles[slice.device_index].memory;
            let bytes =
                (slice.range.len() as u64).saturating_mul(spec.estimated_bytes_per_item as u64);
            reservations.push(memory.admit_allocation(
                mem.locality.memory_domain,
                mem.primary_tier,
                bytes,
            )?);
        }

        type ShardSlot<T> = std::sync::Mutex<Option<Result<(usize, Range<usize>, T)>>>;
        let slots: Vec<ShardSlot<R>> = (0..slices.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = slices
            .into_iter()
            .zip(reservations)
            .zip(slots.iter())
            .map(|((slice, reservation), slot)| {
                let device = &self.devices[slice.device_index];
                let f = &f;
                let kind = spec.kind;
                Box::new(move || {
                    let start = std::time::Instant::now();
                    let result = f(slice.device_index, device, slice.range.clone());
                    let elapsed_nanos =
                        u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let failed = result.is_err();
                    dispatch.record_telemetry(DispatchTelemetry {
                        device_index: slice.device_index,
                        kind,
                        items_processed: if failed { 0 } else { slice.range.len() },
                        elapsed_nanos,
                        failed,
                    });
                    drop(reservation);
                    let outcome = result.map(|val| (slice.device_index, slice.range, val));
                    if let Ok(mut guard) = slot.lock() {
                        *guard = Some(outcome);
                    }
                }) as Box<dyn FnOnce() + Send + '_>
            })
            .collect();

        executor.try_execute_all(tasks)?;

        let mut out = Vec::with_capacity(slots.len());
        for slot in slots {
            let item = slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .ok_or_else(|| HephaestusError::DispatchFailed {
                    message: "regulated shard task did not produce a result".to_owned(),
                })?;
            out.push(item?);
        }
        Ok(out)
    }

    /// Concurrently upload proportional slices of `host` across regulated
    /// devices.
    ///
    /// GPU and accelerator destination buffers use [`themis::PlacementHint::Current`]
    /// (since portable backends such as WGPU/Metal reject host-pinned and DRAM
    /// tier hints on device buffers); host CPU buffers use their preferred
    /// NUMA/tier placement hint.
    ///
    /// # Errors
    ///
    /// Returns the first memory-admission or upload error.
    pub fn scatter_regulated<T: Pod + Send + Sync>(
        &self,
        host: &[T],
        spec: &WorkloadSpec,
        dispatch: &dyn DispatchRegulator,
        memory: &dyn MemoryRegulator,
        executor: &dyn DispatchExecutor,
    ) -> Result<Vec<SystemShard<T>>> {
        let profiles = self.profiles();
        let mut adjusted = *spec;
        adjusted.total_items = host.len();
        if adjusted.estimated_bytes_per_item == 0 {
            adjusted.estimated_bytes_per_item = core::mem::size_of::<T>();
        }
        self.execute_regulated(
            &adjusted,
            dispatch,
            memory,
            executor,
            |idx, device, range| {
                let dst_profile = &profiles[idx];
                let hint = if device.is_cpu() {
                    dst_profile
                        .memory
                        .locality
                        .preferred_placement_hint(dst_profile.memory.primary_tier)
                } else {
                    themis::PlacementHint::Current
                };
                device.upload_with_hint(&host[range], hint)
            },
        )
    }
}

fn sort_tier(info: &DeviceInfo, preference: DevicePreference) -> u8 {
    match preference {
        DevicePreference::HighPerformance => match (info.is_native_vendor_backend(), info.kind) {
            (_, DeviceKind::Tpu | DeviceKind::Asic) | (true, DeviceKind::DiscreteGpu) => 0,
            (false, DeviceKind::DiscreteGpu) => 1,
            (_, DeviceKind::Fpga) => 2,
            (_, DeviceKind::Npu) => 3,
            (_, DeviceKind::IntegratedGpu) => 4,
            (_, DeviceKind::VirtualGpu) => 5,
            (_, DeviceKind::Dsp) => 6,
            (_, DeviceKind::Cpu) => 8,
            (_, DeviceKind::SoftwareGpu) => 9,
            _ => 7,
        },
        DevicePreference::LowPower => match info.kind {
            DeviceKind::Npu | DeviceKind::IntegratedGpu | DeviceKind::Dsp => 0,
            DeviceKind::Cpu => 1,
            DeviceKind::Fpga => 2,
            DeviceKind::DiscreteGpu | DeviceKind::Tpu | DeviceKind::Asic => 3,
            DeviceKind::VirtualGpu => 4,
            DeviceKind::SoftwareGpu => 6,
            _ => 5,
        },
    }
}

#[cfg(feature = "cuda")]
fn probe_cuda(
    config: &SystemDiscoveryConfig,
    out: &mut Vec<SystemDevice>,
    claims: &mut NativeDeviceClaims,
) -> BackendDiagnostic {
    use hephaestus_core::ComputeDeviceAcquisition;
    if !config.include_cuda
        || (!config.vendor_filter.is_empty()
            && !config
                .vendor_filter
                .contains(&hephaestus_core::DeviceVendor::Nvidia))
    {
        return BackendDiagnostic {
            backend: "cuda",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    let cap = config.max_devices_per_backend.unwrap_or(usize::MAX);
    if cap == 0 {
        return BackendDiagnostic {
            backend: "cuda",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    let required_limits = config.required_limits.unwrap_or_else(permissive_limits);
    match hephaestus_cuda::CudaDevice::try_acquire_devices(
        &config.label_prefix,
        usize::MAX,
        config.device_preference,
        &config.optional_features,
        required_limits,
    ) {
        Ok(found) => {
            let mut acquired = 0_usize;
            for device in found {
                if acquired >= cap {
                    break;
                }
                let info = ComputeDevice::device_info(&device);
                if !config.accepts(&info) {
                    continue;
                }
                if config.deduplicate_native_gpus {
                    claims.record(&info);
                }
                out.push(SystemDevice::Cuda(device));
                acquired += 1;
            }
            BackendDiagnostic {
                backend: "cuda",
                status: if acquired > 0 {
                    BackendProbeStatus::CompiledAndAcquired
                } else {
                    BackendProbeStatus::Unavailable
                },
                acquired_count: acquired,
                deduplicated_count: 0,
                notes: Vec::new(),
            }
        }
        Err(error) => BackendDiagnostic {
            backend: "cuda",
            status: BackendProbeStatus::Unavailable,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: vec![error.to_string()],
        },
    }
}

#[cfg(not(feature = "cuda"))]
fn probe_cuda(
    _config: &SystemDiscoveryConfig,
    _out: &mut Vec<SystemDevice>,
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
    _claims: &mut NativeDeviceClaims,
) -> BackendDiagnostic {
    BackendDiagnostic {
        backend: "cuda",
        status: BackendProbeStatus::NotCompiled,
        acquired_count: 0,
        deduplicated_count: 0,
        notes: Vec::new(),
    }
}

#[cfg(feature = "rocm")]
fn probe_rocm(
    config: &SystemDiscoveryConfig,
    out: &mut Vec<SystemDevice>,
    claims: &mut NativeDeviceClaims,
) -> BackendDiagnostic {
    use hephaestus_core::ComputeDeviceAcquisition;
    if !config.include_rocm
        || (!config.vendor_filter.is_empty()
            && !config
                .vendor_filter
                .contains(&hephaestus_core::DeviceVendor::Amd))
    {
        return BackendDiagnostic {
            backend: "rocm",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    let cap = config.max_devices_per_backend.unwrap_or(usize::MAX);
    if cap == 0 {
        return BackendDiagnostic {
            backend: "rocm",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    let required_limits = config.required_limits.unwrap_or_else(permissive_limits);
    match hephaestus_rocm::RocmDevice::try_acquire_devices(
        &config.label_prefix,
        usize::MAX,
        config.device_preference,
        &config.optional_features,
        required_limits,
    ) {
        Ok(found) => {
            let mut acquired = 0_usize;
            for device in found {
                if acquired >= cap {
                    break;
                }
                let info = ComputeDevice::device_info(&device);
                if !config.accepts(&info) {
                    continue;
                }
                if config.deduplicate_native_gpus {
                    claims.record(&info);
                }
                out.push(SystemDevice::Rocm(device));
                acquired += 1;
            }
            BackendDiagnostic {
                backend: "rocm",
                status: if acquired > 0 {
                    BackendProbeStatus::CompiledAndAcquired
                } else {
                    BackendProbeStatus::Unavailable
                },
                acquired_count: acquired,
                deduplicated_count: 0,
                notes: Vec::new(),
            }
        }
        Err(error) => BackendDiagnostic {
            backend: "rocm",
            status: BackendProbeStatus::Unavailable,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: vec![error.to_string()],
        },
    }
}

#[cfg(not(feature = "rocm"))]
fn probe_rocm(
    _config: &SystemDiscoveryConfig,
    _out: &mut Vec<SystemDevice>,
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
    _claims: &mut NativeDeviceClaims,
) -> BackendDiagnostic {
    BackendDiagnostic {
        backend: "rocm",
        status: BackendProbeStatus::NotCompiled,
        acquired_count: 0,
        deduplicated_count: 0,
        notes: Vec::new(),
    }
}

#[cfg(feature = "wgpu")]
fn probe_wgpu(
    config: &SystemDiscoveryConfig,
    out: &mut Vec<SystemDevice>,
    claims: &mut NativeDeviceClaims,
) -> BackendDiagnostic {
    if !config.include_wgpu {
        return BackendDiagnostic {
            backend: "wgpu",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    let claims_opt = if config.deduplicate_native_gpus {
        Some(claims)
    } else {
        None
    };
    let (found, deduplicated, notes) =
        hephaestus_wgpu::WgpuDevice::try_enumerate_system_devices(config, claims_opt);
    let acquired = found.len();
    for device in found {
        out.push(SystemDevice::Wgpu(device));
    }
    BackendDiagnostic {
        backend: "wgpu",
        status: if acquired > 0 {
            BackendProbeStatus::CompiledAndAcquired
        } else {
            BackendProbeStatus::Unavailable
        },
        acquired_count: acquired,
        deduplicated_count: deduplicated,
        notes,
    }
}

#[cfg(not(feature = "wgpu"))]
fn probe_wgpu(
    _config: &SystemDiscoveryConfig,
    _out: &mut Vec<SystemDevice>,
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "wgpu"))]
    _claims: &mut NativeDeviceClaims,
) -> BackendDiagnostic {
    BackendDiagnostic {
        backend: "wgpu",
        status: BackendProbeStatus::NotCompiled,
        acquired_count: 0,
        deduplicated_count: 0,
        notes: Vec::new(),
    }
}

#[cfg(feature = "metal")]
fn probe_metal(config: &SystemDiscoveryConfig, out: &mut Vec<SystemDevice>) -> BackendDiagnostic {
    if !config.include_metal {
        return BackendDiagnostic {
            backend: "metal",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    if config.max_devices_per_backend == Some(0) {
        return BackendDiagnostic {
            backend: "metal",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    if config.deduplicate_native_gpus
        && out.iter().any(|d| {
            let info = d.info();
            info.backend == "wgpu"
                && info
                    .driver
                    .as_deref()
                    .is_some_and(|drv| drv.starts_with("Metal"))
        })
    {
        return BackendDiagnostic {
            backend: "metal",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 1,
            notes: vec!["Apple Metal adapter already acquired via WGPU".to_owned()],
        };
    }
    let cap = config.max_devices_per_backend.unwrap_or(usize::MAX);
    let required_limits = config.required_limits.unwrap_or_else(permissive_limits);
    match <hephaestus_metal::MetalDevice as hephaestus_core::ComputeDeviceAcquisition>::try_acquire_devices(
        &config.label_prefix,
        usize::MAX,
        config.device_preference,
        &config.optional_features,
        required_limits,
    ) {
        Ok(found) => {
            let mut acquired = 0_usize;
            for device in found {
                if acquired >= cap {
                    break;
                }
                let info = ComputeDevice::device_info(&device);
                if !config.accepts(&info) {
                    continue;
                }
                out.push(SystemDevice::Metal(device));
                acquired += 1;
            }
            BackendDiagnostic {
                backend: "metal",
                status: if acquired > 0 {
                    BackendProbeStatus::CompiledAndAcquired
                } else {
                    BackendProbeStatus::SkippedByConfig
                },
                acquired_count: acquired,
                deduplicated_count: 0,
                notes: if acquired > 0 {
                    Vec::new()
                } else {
                    vec!["filtered out by vendor/kind filter".to_owned()]
                },
            }
        }
        Err(error) => BackendDiagnostic {
            backend: "metal",
            status: BackendProbeStatus::Unavailable,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: vec![error.to_string()],
        },
    }
}

#[cfg(not(feature = "metal"))]
fn probe_metal(_config: &SystemDiscoveryConfig, _out: &mut Vec<SystemDevice>) -> BackendDiagnostic {
    BackendDiagnostic {
        backend: "metal",
        status: BackendProbeStatus::NotCompiled,
        acquired_count: 0,
        deduplicated_count: 0,
        notes: Vec::new(),
    }
}

#[cfg(feature = "host")]
fn probe_host(config: &SystemDiscoveryConfig, out: &mut Vec<SystemDevice>) -> BackendDiagnostic {
    if !config.include_host {
        return BackendDiagnostic {
            backend: "host",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    if config.max_devices_per_backend == Some(0) {
        return BackendDiagnostic {
            backend: "host",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: Vec::new(),
        };
    }
    let device = hephaestus_host::HostDevice::new();
    let info = ComputeDevice::device_info(&device);
    if !config.accepts(&info) {
        return BackendDiagnostic {
            backend: "host",
            status: BackendProbeStatus::SkippedByConfig,
            acquired_count: 0,
            deduplicated_count: 0,
            notes: vec!["filtered out by vendor/kind filter".to_owned()],
        };
    }
    out.push(SystemDevice::Host(device));
    BackendDiagnostic {
        backend: "host",
        status: BackendProbeStatus::CompiledAndAcquired,
        acquired_count: 1,
        deduplicated_count: 0,
        notes: Vec::new(),
    }
}

#[cfg(not(feature = "host"))]
fn probe_host(_config: &SystemDiscoveryConfig, _out: &mut Vec<SystemDevice>) -> BackendDiagnostic {
    BackendDiagnostic {
        backend: "host",
        status: BackendProbeStatus::NotCompiled,
        acquired_count: 0,
        deduplicated_count: 0,
        notes: Vec::new(),
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
const fn permissive_limits() -> DeviceLimits {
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
