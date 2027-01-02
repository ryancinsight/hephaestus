use crate::domain::buffer::DeviceBuffer;
use crate::domain::error::Result;
use eunomia::Pod;

/// Backend-neutral device selection preference.
///
/// This is an acquisition policy hint, not a capability claim. Backends map it
/// onto their concrete adapter/device selection APIs while preserving the same
/// consumer-facing contract across WGPU, CUDA, ROCm, Metal, or future
/// providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DevicePreference {
    /// Prefer the highest-throughput device available.
    HighPerformance,
    /// Prefer a lower-power device when one is available.
    LowPower,
}

/// Backend-neutral optional device feature.
///
/// Backends map these capability names to their concrete feature flags. A
/// false result means the feature is not enabled on the acquired device; it is
/// not a statement about all adapters in the system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceFeature {
    /// GPU timestamp queries for profiling.
    TimestampQuery,
    /// 64-bit floating-point shader arithmetic.
    ShaderF64,
    /// 16-bit floating-point shader arithmetic.
    ShaderF16,
    /// Host-mappable primary buffers.
    MappablePrimaryBuffers,
    /// Immediate shader-data support.
    ImmediateData,
    /// Subgroup (warp/wavefront/SIMD-group) arithmetic and reductions.
    Subgroups,
}

/// Backend-neutral compute-resource limits.
///
/// Fields are the common compute limits used by Atlas consumers. Backend
/// crates map from their concrete device descriptors into this representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceLimits {
    /// Maximum single buffer size in bytes.
    pub max_buffer_size: u64,
    /// Maximum compute workgroup size along x.
    pub max_compute_workgroup_size_x: u32,
    /// Maximum compute workgroup size along y.
    pub max_compute_workgroup_size_y: u32,
    /// Maximum compute workgroup size along z.
    pub max_compute_workgroup_size_z: u32,
    /// Maximum total invocations per compute workgroup.
    pub max_compute_invocations_per_workgroup: u32,
    /// Maximum workgroup-local storage size in bytes.
    pub max_compute_workgroup_storage_size: u32,
    /// Maximum storage buffers available to one shader stage, when the backend
    /// has shader-stage storage binding slots.
    ///
    /// CUDA-style flat kernel arguments do not expose an equivalent per-stage
    /// storage-buffer slot limit, so CUDA reports `None` instead of fabricating
    /// a WGPU-shaped value.
    pub max_storage_buffers_per_shader_stage: Option<u32>,
    /// Maximum combined buffer + acceleration-structure bindings available to
    /// one shader stage.
    ///
    /// WGPU 30 folds storage buffers, uniform buffers, and acceleration
    /// structures into a single per-stage budget
    /// (`max_buffers_and_acceleration_structures_per_shader_stage`), so a kernel
    /// binding N storage buffers *and* a uniform buffer needs this limit at
    /// `N + 1`, independent of `max_storage_buffers_per_shader_stage`. `None`
    /// when the backend has no equivalent combined slot limit (CUDA flat
    /// kernel arguments).
    pub max_buffers_and_acceleration_structures_per_shader_stage: Option<u32>,
    /// Maximum storage-buffer binding size in bytes, when the backend enforces
    /// a per-binding storage limit separate from [`Self::max_buffer_size`].
    ///
    /// WGPU distinguishes the maximum buffer allocation size from the maximum
    /// bytes bindable to a single storage-buffer slot (defaulting to 128 MiB
    /// under downlevel/default limits even when larger buffers can be
    /// allocated). Backends without a separate per-binding limit report `None`.
    pub max_storage_buffer_binding_size: Option<u64>,
    /// Maximum uniform-buffer binding size in bytes, when the backend enforces
    /// a per-binding uniform limit separate from [`Self::max_buffer_size`].
    ///
    /// Backends without a separate per-binding limit report `None`.
    pub max_uniform_buffer_binding_size: Option<u64>,
    /// Maximum immediate shader-data byte count.
    pub max_immediate_size: u32,
}

impl DeviceLimits {
    /// Return a copy of `self` with [`Self::max_storage_buffer_binding_size`]
    /// set to `bytes`.
    #[must_use]
    pub const fn with_max_storage_buffer_binding_size(mut self, bytes: u64) -> Self {
        self.max_storage_buffer_binding_size = Some(bytes);
        self
    }

    /// Return a copy of `self` with [`Self::max_uniform_buffer_binding_size`]
    /// set to `bytes`.
    #[must_use]
    pub const fn with_max_uniform_buffer_binding_size(mut self, bytes: u64) -> Self {
        self.max_uniform_buffer_binding_size = Some(bytes);
        self
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! download_owned_into_vec {
    ($ty:ty, $len:expr, $allocation_context:expr, |$out:ident| $fill:expr) => {{
        let len = $len;
        let mut out = ::std::vec::Vec::<$ty>::new();
        out.try_reserve_exact(len)
            .map_err(|error| $crate::HephaestusError::AllocationFailed {
                message: format!(
                    "{} allocation for {len} elements failed: {error}",
                    $allocation_context
                ),
            })?;
        if ::core::mem::size_of::<$ty>() == 0 {
            out.resize(len, ::eunomia::Zeroable::zeroed());
            Ok(out)
        } else if len == 0 {
            Ok(out)
        } else {
            // `try_reserve_exact` established writable capacity for `len`
            // elements; pass the uninitialized slice directly as
            // `&mut [MaybeUninit<T>]` so `$fill` never observes `&mut [T]` over
            // uninitialized memory. `$fill` must initialize every element
            // before this macro publishes the vector length.
            let $out: &mut [::core::mem::MaybeUninit<$ty>] = &mut out.spare_capacity_mut()[..len];
            $fill?;
            // SAFETY: a successful `$fill` initialized every element of `$out`.
            unsafe { out.set_len(len) };
            Ok(out)
        }
    }};
}

/// The compute-device seam every accelerator backend implements.
///
/// This trait is a **deliberate extension seam** (atlas ADR 0001): the wgpu
/// backend, the CUDA backend, and the ROCm
/// backend substitute here without consumers changing. It is intentionally
/// *not* sealed — new backend crates in the hephaestus workspace implement it.
/// Consumers bind generically
/// (`<D: ComputeDevice>`) so dispatch is monomorphized; no `dyn` on hot paths.
///
/// Element types are bounded by [`eunomia::Pod`]: device transfer is a
/// byte-level copy, so only plain-old-data layouts are admissible, and the
/// bound makes that a compile-time contract instead of a runtime invariant.
pub trait ComputeDevice {
    /// The backend's typed device-buffer handle.
    type Buffer<T: Pod>: DeviceBuffer<T>;

    /// Human-readable backend identifier (e.g. `"wgpu"`).
    fn backend_name(&self) -> &'static str;

    /// Backend-neutral hardware identity and metadata for this device.
    ///
    /// Built-in backends override this with real vendor, device class, name,
    /// PCI bus address, and ordinal details. External implementors default to
    /// [`crate::domain::system::DeviceInfo::minimal`] carrying
    /// [`Self::backend_name`].
    #[inline]
    fn device_info(&self) -> crate::domain::system::DeviceInfo {
        crate::domain::system::DeviceInfo::minimal(self.backend_name())
    }

    /// Allocate a zero-initialized device buffer of `len` elements.
    #[inline]
    fn alloc_zeroed<T: Pod>(&self, len: usize) -> Result<Self::Buffer<T>> {
        self.alloc_zeroed_with_hint(len, themis::PlacementHint::default())
    }

    /// Allocate a zero-initialized device buffer of `len` elements with a placement hint.
    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>>;

    /// Allocate device storage without writing an initialization pattern.
    ///
    /// The returned buffer must be fully overwritten before any read. This
    /// contract exists for ownership-preserving copies and other producers
    /// that write every element exactly once; ordinary callers that require
    /// defined contents must use [`Self::alloc_zeroed_with_hint`] instead.
    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>>;

    /// Allocate device storage without an initialization pattern.
    #[inline]
    fn alloc_uninitialized<T: Pod>(&self, len: usize) -> Result<Self::Buffer<T>> {
        self.alloc_uninitialized_with_hint(len, themis::PlacementHint::default())
    }

    /// Allocate a device buffer initialized from a host slice (host→device).
    #[inline]
    fn upload<T: Pod>(&self, host: &[T]) -> Result<Self::Buffer<T>> {
        self.upload_with_hint(host, themis::PlacementHint::default())
    }

    /// Allocate a device buffer initialized from a host slice with a placement hint (host→device).
    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>>;

    /// Copy a device buffer's contents into a host slice (device→host).
    ///
    /// `out.len()` must equal the buffer's element count; backends reject a
    /// mismatch with [`HephaestusError::LengthMismatch`] before any transfer.
    ///
    /// [`HephaestusError::LengthMismatch`]: crate::domain::error::HephaestusError::LengthMismatch
    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<()>;

    /// Copy a device buffer into newly allocated host-owned storage.
    ///
    /// The default preserves compatibility for external backend implementors
    /// by allocating initialized storage and delegating to [`Self::download`].
    /// Backends whose synchronous transfer primitive can initialize reserved
    /// host capacity directly may override this method, provided no partially
    /// initialized vector is exposed when the transfer fails.
    ///
    /// # Errors
    ///
    /// Returns [`crate::HephaestusError::AllocationFailed`] when host storage
    /// cannot be reserved, or the backend's typed transfer error.
    fn download_owned<T: Pod>(&self, buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        let mut out = Vec::new();
        out.try_reserve_exact(buffer.len()).map_err(|error| {
            crate::HephaestusError::AllocationFailed {
                message: format!(
                    "host download allocation for {} elements failed: {error}",
                    buffer.len()
                ),
            }
        })?;
        out.resize(buffer.len(), eunomia::Zeroable::zeroed());
        self.download(buffer, &mut out)?;
        Ok(out)
    }

    /// Overwrite an existing device buffer with host data (host→device).
    ///
    /// Unlike [`upload`](Self::upload) which allocates a new buffer, this
    /// writes into an already-allocated buffer.  `host.len()` must equal the
    /// buffer's element count.
    fn write_buffer<T: Pod>(&self, buffer: &Self::Buffer<T>, host: &[T]) -> Result<()>;

    /// Overwrite a subrange of an existing device buffer with host data.
    ///
    /// Writes `host.len()` elements starting at element `offset`.
    /// The range `offset..offset + host.len()` must fit inside `buffer`.
    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &Self::Buffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()>;

    /// Copy a complete device buffer into equal-length device storage.
    ///
    /// The copy stays on the selected device: backends must not stage through
    /// host memory. The operation is complete before this method returns, so
    /// callers can immediately mutate or read `dst` without an additional
    /// synchronization step.
    ///
    /// # Errors
    ///
    /// Returns [`crate::HephaestusError::LengthMismatch`] when the buffers have
    /// different element counts, or the backend's typed transfer error when
    /// allocation context, encoding, submission, or synchronization fails.
    fn copy_buffer<T: Pod>(&self, src: &Self::Buffer<T>, dst: &Self::Buffer<T>) -> Result<()>;

    /// The device's hardware topology snapshot, when the backend probed
    /// one at initialization. `None` means the backend captured no
    /// snapshot (stub devices, handle-wrapping constructors); inside a
    /// snapshot, a zero field means that capacity is unreported by the
    /// backend's API, never a fabricated value (wgpu reports only warp
    /// width and memory tier).
    fn topology(&self) -> Option<&themis::GpuTopology>;

    /// Wait until previously submitted work and transfers visible to this
    /// device context have completed.
    ///
    /// Backends map this to their real synchronization primitive (`Device::poll`
    /// for WGPU, `cuCtxSynchronize` for CUDA, `hipDeviceSynchronize` for ROCm).
    /// Consumers use this for explicit blocking semantics without depending on a
    /// concrete GPU API.
    fn synchronize(&self) -> Result<()>;

    /// Return the architecture-neutral topology snapshot for this device, when
    /// available.
    ///
    /// Defaults to wrapping [`Self::topology`] in [`crate::AcceleratorTopology::Gpu`].
    fn accelerator_topology(&self) -> Option<crate::AcceleratorTopology> {
        self.topology()
            .cloned()
            .map(crate::AcceleratorTopology::Gpu)
    }

    /// Return memory-domain, locality, and capacity metadata for Mnemosyne
    /// regulation and transfer staging.
    fn memory_profile(&self) -> crate::MemoryProfile {
        let info = self.device_info();
        let topo = self.accelerator_topology();
        crate::MemoryProfile::from_device_info(&info, topo.as_ref())
    }

    /// Return execution-model, precision, workload, and launch-overhead
    /// metadata for Moirai dispatch regulation.
    fn dispatch_profile(&self) -> crate::DispatchProfile {
        let info = self.device_info();
        let topo = self.accelerator_topology();
        crate::DispatchProfile::from_device_info(&info, topo.as_ref())
    }

    /// Return the combined identity, topology, memory, and dispatch profile for
    /// this device.
    fn device_profile(&self) -> crate::DeviceProfile {
        crate::DeviceProfile {
            info: self.device_info(),
            topology: self.accelerator_topology(),
            memory: self.memory_profile(),
            dispatch: self.dispatch_profile(),
            limits: None,
        }
    }
}

/// Capability-query seam for accelerator backends.
///
/// Consumers that need device limits or optional feature checks bind to this
/// trait instead of a concrete backend API. WGPU, CUDA, ROCm, and future
/// providers map their native descriptors into the shared Hephaestus
/// vocabulary.
pub trait ComputeDeviceCapabilities: ComputeDevice {
    /// Return the enabled device limits in backend-neutral form.
    fn device_limits(&self) -> DeviceLimits;

    /// Return true when the acquired device has `feature` enabled.
    fn supports_device_feature(&self, feature: DeviceFeature) -> bool;
}

/// Backend-neutral device acquisition seam.
///
/// Consumers that need to acquire devices bind to this trait instead of a
/// concrete provider constructor. Backend crates map the shared feature and
/// limit request onto their native adapter/device APIs; unsupported backends
/// report an error instead of fabricating a device.
pub trait ComputeDeviceAcquisition: ComputeDeviceCapabilities + Sized {
    /// Acquire one device matching `device_preference`.
    ///
    /// `optional_features` are enabled only when the selected backend device
    /// supports them. `required_limits` are lower bounds on the compute
    /// resources the consumer needs.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific acquisition error when no matching device is
    /// available or when the requested limits cannot be satisfied.
    fn try_acquire_device(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self>;

    /// Acquire up to `max_devices` devices matching `device_preference`.
    ///
    /// Backends that expose only one usable device return at most one entry.
    /// A backend with no matching devices returns an empty vector or an
    /// acquisition error when probing itself fails.
    ///
    /// # Errors
    ///
    /// Returns a backend-specific acquisition error when device probing or
    /// logical-device creation fails.
    fn try_acquire_devices(
        label_prefix: &str,
        max_devices: usize,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Vec<Self>>;
}

/// Validate that a typed buffer's byte-size calculation cannot overflow.
///
/// Device implementations own physical alignment requirements. The logical
/// element count remains valid even when its byte length needs provider-local
/// padding for storage or transfer.
#[inline]
pub fn validate_buffer_size<T>(len: usize) -> Result<()> {
    len.checked_mul(core::mem::size_of::<T>()).ok_or_else(|| {
        crate::domain::error::HephaestusError::AllocationFailed {
            message: format!(
                "Buffer byte size calculation overflows (elements: {}, element size: {})",
                len,
                core::mem::size_of::<T>()
            ),
        }
    })?;
    Ok(())
}

/// Validate that a host slice's byte-size calculation cannot overflow.
///
/// Device implementations own physical transfer alignment and must preserve
/// the slice's exact logical element count.
#[inline]
pub fn validate_slice_alignment<T>(slice: &[T]) -> Result<()> {
    slice
        .len()
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| crate::domain::error::HephaestusError::TransferFailed {
            message: format!(
                "Transfer byte size calculation overflows (elements: {}, element size: {})",
                slice.len(),
                core::mem::size_of::<T>()
            ),
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_buffer_size_overflow() {
        assert!(validate_buffer_size::<f32>(usize::MAX).is_err());
    }

    #[test]
    fn validates_odd_logical_lengths_without_provider_alignment() {
        assert!(validate_buffer_size::<u8>(4).is_ok());
        assert!(validate_buffer_size::<u8>(3).is_ok());
        assert!(validate_buffer_size::<u16>(27).is_ok());
        assert!(validate_slice_alignment(&[0_u16; 27]).is_ok());
    }

    #[test]
    fn device_limits_builders_set_binding_sizes() {
        let base = DeviceLimits {
            max_buffer_size: 256,
            max_compute_workgroup_size_x: 64,
            max_compute_workgroup_size_y: 64,
            max_compute_workgroup_size_z: 64,
            max_compute_invocations_per_workgroup: 64,
            max_compute_workgroup_storage_size: 16384,
            max_storage_buffers_per_shader_stage: Some(4),
            max_buffers_and_acceleration_structures_per_shader_stage: Some(4),
            max_storage_buffer_binding_size: None,
            max_uniform_buffer_binding_size: None,
            max_immediate_size: 0,
        };
        let updated = base
            .with_max_storage_buffer_binding_size(512 * 1024 * 1024)
            .with_max_uniform_buffer_binding_size(64 * 1024);
        assert_eq!(
            updated.max_storage_buffer_binding_size,
            Some(512 * 1024 * 1024)
        );
        assert_eq!(updated.max_uniform_buffer_binding_size, Some(64 * 1024));
    }

    #[test]
    #[expect(
        unsafe_code,
        reason = "download_owned_into_vec! expands unsafe set_len for backend crates"
    )]
    fn download_owned_into_vec_initializes_without_exposing_uninit_slice() {
        let filled = (|| -> Result<Vec<u32>> {
            download_owned_into_vec!(u32, 4, "test", |out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    let val = u32::try_from(i).expect("index fits u32") * 10 + 1;
                    slot.write(val);
                }
                Ok::<(), crate::HephaestusError>(())
            })
        })()
        .expect("fill succeeds");
        assert_eq!(filled, vec![1, 11, 21, 31]);

        let failed = (|| -> Result<Vec<u32>> {
            download_owned_into_vec!(u32, 4, "test", |out| {
                assert_eq!(out.len(), 4);
                Err::<(), _>(crate::HephaestusError::TransferFailed {
                    message: "simulated".to_owned(),
                })
            })
        })();
        assert!(failed.is_err());

        let empty = (|| -> Result<Vec<u32>> {
            download_owned_into_vec!(u32, 0, "test", |_out| {
                panic!("empty fill must not run");
                #[expect(unreachable_code)]
                Ok::<(), crate::HephaestusError>(())
            })
        })()
        .expect("empty succeeds");
        assert!(empty.is_empty());

        let zst = (|| -> Result<Vec<[u8; 0]>> {
            download_owned_into_vec!([u8; 0], 3, "test", |_out| {
                panic!("ZST fill must not run");
                #[expect(unreachable_code)]
                Ok::<(), crate::HephaestusError>(())
            })
        })()
        .expect("ZST succeeds");
        assert_eq!(zst.len(), 3);
    }
}
