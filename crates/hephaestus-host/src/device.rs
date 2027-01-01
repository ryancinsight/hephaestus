//! Host reference device and buffer implementation for the Hephaestus seams.

use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use eunomia::Pod;
use hephaestus_core::{
    ComputeDevice, ComputeDeviceAcquisition, ComputeDeviceCapabilities, DeviceBuffer,
    DeviceFeature, DeviceInfo, DeviceKind, DeviceLimits, DevicePreference, DeviceVendor,
    HephaestusError, Result,
};

/// Shared handle over host memory.
///
/// Interior mutability is required by the seams' shared-reference
/// mutation contract (`write_buffer(&self, &Buffer, ..)`); a lock is the
/// honest host analog of a device queue serializing access.
pub struct HostBuffer<T> {
    cells: Arc<RwLock<Vec<T>>>,
}

impl<T> Clone for HostBuffer<T> {
    fn clone(&self) -> Self {
        Self {
            cells: Arc::clone(&self.cells),
        }
    }
}

impl<T> HostBuffer<T> {
    fn new(cells: Vec<T>) -> Self {
        Self {
            cells: Arc::new(RwLock::new(cells)),
        }
    }

    pub(crate) fn from_vec(cells: Vec<T>) -> Self {
        Self::new(cells)
    }

    /// Read access to the underlying host memory.
    ///
    /// # Panics
    ///
    /// Panics when a prior holder poisoned the lock by panicking — the
    /// reference substrate treats poisoned state as unrecoverable test
    /// wreckage, not a runtime condition.
    pub fn read(&self) -> RwLockReadGuard<'_, Vec<T>> {
        self.cells
            .read()
            .expect("invariant: host buffer lock is never poisoned")
    }

    pub(crate) fn write(&self) -> RwLockWriteGuard<'_, Vec<T>> {
        self.cells
            .write()
            .expect("invariant: host buffer lock is never poisoned")
    }

    pub(crate) fn try_write(&self) -> Option<RwLockWriteGuard<'_, Vec<T>>> {
        match self.cells.try_write() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::WouldBlock) => None,
            Err(std::sync::TryLockError::Poisoned(_)) => {
                panic!("invariant: host buffer lock is never poisoned")
            }
        }
    }

    pub(crate) fn allocation_identity(&self) -> *const () {
        Arc::as_ptr(&self.cells).cast::<()>()
    }

    pub(crate) fn aliases<U>(&self, other: &HostBuffer<U>) -> bool {
        // Allocation identity through the shared block's address: two
        // live blocks never overlap, and one block has one address, so
        // this observes exactly the same-type sharing `Arc::ptr_eq` did
        // while also answering across element types (a `u32` index
        // buffer against a `T` value buffer), the way the device
        // backends' pointer-typed `aliases` does.
        std::ptr::eq(self.allocation_identity(), other.allocation_identity())
    }
}

impl<T> DeviceBuffer<T> for HostBuffer<T> {
    fn len(&self) -> usize {
        self.read().len()
    }

    fn tier(&self) -> themis::MemoryTier {
        themis::MemoryTier::Dram
    }
}

/// The host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostDevice;

impl HostDevice {
    /// Acquire the host device; infallible and allocation-free.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    pub(crate) fn require_matching_len(expected: usize, actual: usize) -> Result<()> {
        if expected == actual {
            Ok(())
        } else {
            Err(HephaestusError::LengthMismatch {
                host_len: actual,
                device_len: expected,
            })
        }
    }
}

pub(crate) fn map_leto_error<E: core::fmt::Display>(error: E) -> HephaestusError {
    HephaestusError::DispatchFailed {
        message: format!("leto rejected the host operation: {error}"),
    }
}

/// An empty vector with room for exactly `len` elements.
///
/// The host counterpart of a device allocation: a length whose bytes exceed
/// the address space, or that the allocator refuses, is
/// [`HephaestusError::AllocationFailed`] rather than the panic or abort of an
/// infallible `Vec`.
fn reserved<T>(len: usize) -> Result<Vec<T>> {
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(len)
        .map_err(|error| HephaestusError::AllocationFailed {
            message: format!("host allocation of {len} elements: {error}"),
        })?;
    Ok(cells)
}

/// An element count (a length, a window size, a position along an axis) as
/// the element type `T`, exactly or refused.
///
/// Float elements always accept the count; an integer element whose range does
/// not contain it is a configuration the operation cannot carry out, reported
/// as [`HephaestusError::InvalidConfiguration`] rather than a wrapped value.
pub(crate) fn element_count<T: eunomia::TryFromCount>(count: usize) -> Result<T> {
    T::try_from_count(count).map_err(|error| HephaestusError::InvalidConfiguration {
        message: error.to_string(),
    })
}

impl ComputeDevice for HostDevice {
    type Buffer<T: Pod> = HostBuffer<T>;

    fn backend_name(&self) -> &'static str {
        "host"
    }

    fn device_info(&self) -> DeviceInfo {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        DeviceInfo {
            backend: "host",
            name: format!("Host CPU ({threads} threads)"),
            vendor: DeviceVendor::HostCpu,
            vendor_id: None,
            device_id: None,
            kind: DeviceKind::Cpu,
            pci_bus_id: None,
            backend_ordinal: 0,
            driver: Some(format!("{threads} logical threads")),
        }
    }

    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let _ = hint;
        if len == 0 || core::mem::size_of::<T>() == 0 {
            return Ok(HostBuffer::new(vec![T::zeroed(); len]));
        }
        let layout = std::alloc::Layout::array::<T>(len).map_err(|error| {
            HephaestusError::AllocationFailed {
                message: format!("host allocation of {len} elements overflows layout: {error}"),
            }
        })?;
        if layout.size() > isize::MAX as usize {
            return Err(HephaestusError::AllocationFailed {
                message: format!(
                    "host allocation of {len} elements ({} bytes) exceeds isize::MAX",
                    layout.size()
                ),
            });
        }
        // SAFETY: `layout.size()` is nonzero (checked above) and does not
        // exceed `isize::MAX`; `alloc_zeroed` returns either a null pointer
        // (handled below) or a uniquely owned, properly aligned zeroed block
        // matching `layout` for `len` initialized `T: Pod` values.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(HephaestusError::AllocationFailed {
                message: format!(
                    "host allocation of {len} elements ({} bytes) failed",
                    layout.size()
                ),
            });
        }
        // SAFETY: `ptr` was allocated with the global allocator using
        // `Layout::array::<T>(len)`, all bytes are zero-initialized (valid for
        // `T: Pod`), and capacity equals `len`.
        #[expect(
            clippy::same_length_and_capacity,
            reason = "reconstructs exact Vec from alloc_zeroed allocation of len elements"
        )]
        let cells = unsafe { Vec::from_raw_parts(ptr.cast::<T>(), len, len) };
        Ok(HostBuffer::new(cells))
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        // Host vectors have no cheap uninitialized form worth unsafe here:
        // the reference substrate zero-fills, which satisfies the
        // must-overwrite-before-read contract trivially.
        self.alloc_zeroed_with_hint(len, hint)
    }

    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let _ = hint;
        let mut cells = reserved(host.len())?;
        cells.extend_from_slice(host);
        Ok(HostBuffer::new(cells))
    }

    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<()> {
        let cells = buffer.read();
        Self::require_matching_len(cells.len(), out.len())?;
        out.copy_from_slice(&cells);
        Ok(())
    }

    fn write_buffer<T: Pod>(&self, buffer: &Self::Buffer<T>, host: &[T]) -> Result<()> {
        let mut cells = buffer.write();
        Self::require_matching_len(cells.len(), host.len())?;
        cells.copy_from_slice(host);
        Ok(())
    }

    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &Self::Buffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        let mut cells = buffer.write();
        let end = offset
            .checked_add(host.len())
            .ok_or(HephaestusError::LengthMismatch {
                host_len: host.len(),
                device_len: cells.len(),
            })?;
        if end > cells.len() {
            return Err(HephaestusError::LengthMismatch {
                host_len: host.len(),
                device_len: cells.len(),
            });
        }
        cells[offset..end].copy_from_slice(host);
        Ok(())
    }

    fn copy_buffer<T: Pod>(&self, src: &Self::Buffer<T>, dst: &Self::Buffer<T>) -> Result<()> {
        if Arc::ptr_eq(&src.cells, &dst.cells) {
            return Ok(());
        }
        let (len_src, len_dst, src_data, mut dst_data);
        if (Arc::as_ptr(&src.cells) as usize) < (Arc::as_ptr(&dst.cells) as usize) {
            src_data = src.read();
            dst_data = dst.write();
        } else {
            dst_data = dst.write();
            src_data = src.read();
        }
        len_src = src_data.len();
        len_dst = dst_data.len();
        Self::require_matching_len(len_dst, len_src)?;
        dst_data.copy_from_slice(&src_data);
        Ok(())
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        // The host is not a GPU; there is no accelerator topology to
        // report, and fabricating one would defeat the reference role.
        None
    }

    fn synchronize(&self) -> Result<()> {
        // Host operations complete before returning; nothing is in flight.
        Ok(())
    }

    fn accelerator_topology(&self) -> Option<hephaestus_core::AcceleratorTopology> {
        themis::CpuTopology::detect().map(hephaestus_core::AcceleratorTopology::Cpu)
    }

    fn memory_profile(&self) -> hephaestus_core::MemoryProfile {
        hephaestus_core::MemoryProfile {
            primary_tier: themis::MemoryTier::Dram,
            locality: hephaestus_core::DeviceLocality {
                numa_node: themis::try_current_numa_node(),
                locality_domain: None,
                memory_domain: hephaestus_core::MemoryDomainId::HOST_UNIFIED,
                unified_with_host: true,
            },
            total_bytes: None,
            available_bytes: None,
            on_chip_sram_bytes: None,
            supports_host_pinned_staging: false,
            supports_unified_zero_copy: true,
        }
    }

    fn dispatch_profile(&self) -> hephaestus_core::DispatchProfile {
        use hephaestus_core::{
            DispatchProfile, ExecutionModel, LaunchOverhead, PrecisionSet, WorkloadKindSet,
        };
        DispatchProfile {
            execution_model: ExecutionModel::SimdMimd,
            supported_precisions: PrecisionSet::F64
                .union(PrecisionSet::F32)
                .union(PrecisionSet::F16)
                .union(PrecisionSet::BF16)
                .union(PrecisionSet::I32)
                .union(PrecisionSet::U32)
                .union(PrecisionSet::I16)
                .union(PrecisionSet::I8),
            preferred_precisions: PrecisionSet::F64.union(PrecisionSet::F32),
            supported_workloads: WorkloadKindSet::ALL_CPU,
            launch_overhead: LaunchOverhead::DirectCpu,
            preferred_alignment: 64,
            max_concurrent_queues: 1,
            supports_dynamic_shapes: true,
            supports_async_overlap: false,
            min_efficient_work_items: 1,
        }
    }
}

impl ComputeDeviceCapabilities for HostDevice {
    fn device_limits(&self) -> DeviceLimits {
        DeviceLimits {
            max_buffer_size: u64::MAX,
            max_compute_workgroup_size_x: 1,
            max_compute_workgroup_size_y: 1,
            max_compute_workgroup_size_z: 1,
            max_compute_invocations_per_workgroup: 1,
            max_compute_workgroup_storage_size: 0,
            max_storage_buffers_per_shader_stage: None,
            max_buffers_and_acceleration_structures_per_shader_stage: None,
            max_storage_buffer_binding_size: None,
            max_uniform_buffer_binding_size: None,
            max_immediate_size: 0,
        }
    }

    fn supports_device_feature(&self, feature: DeviceFeature) -> bool {
        // Host arithmetic is native Rust: f64 always; the other features
        // describe GPU shader machinery the host does not model.
        matches!(feature, DeviceFeature::ShaderF64)
    }
}

impl ComputeDeviceAcquisition for HostDevice {
    fn try_acquire_device(
        _label: &str,
        _device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        _required_limits: DeviceLimits,
    ) -> Result<Self> {
        Ok(Self::new())
    }

    fn try_acquire_devices(
        _label_prefix: &str,
        max_devices: usize,
        _device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        _required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        if max_devices == 0 {
            Ok(Vec::new())
        } else {
            Ok(vec![Self::new()])
        }
    }
}
