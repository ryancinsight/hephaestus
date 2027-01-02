use super::CudaDevice;
use crate::infrastructure::buffer::CudaBuffer;
use core::ffi::c_void;
use eunomia::Pod;
use hephaestus_core::{
    CommandStream, ComputeDevice, HephaestusError, KernelDevice, Result, validate_buffer_size,
    validate_slice_alignment,
};

/// SAFETY: `dst` must point to at least `dst_len * size_of::<T>()` writable bytes
/// that do not overlap device memory. On `Ok(())`, every byte has been written.
unsafe fn download_raw_cuda<T: Pod>(
    device: &CudaDevice,
    buffer: &CudaBuffer<T>,
    dst: *mut c_void,
    dst_len: usize,
) -> Result<()> {
    if !buffer.belongs_to(device) {
        return Err(HephaestusError::DispatchFailed {
            message: "CUDA buffer belongs to a different device context".to_owned(),
        });
    }
    let bytes = dst_len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| HephaestusError::TransferFailed {
            message: format!(
                "Transfer byte size calculation overflows (elements: {dst_len}, element size: {})",
                core::mem::size_of::<T>()
            ),
        })?;
    if dst_len != buffer.len {
        return Err(HephaestusError::LengthMismatch {
            host_len: dst_len,
            device_len: buffer.len,
        });
    }
    if bytes == 0 {
        return Ok(());
    }

    device.bind()?;
    // SAFETY: `buffer.ptr` addresses `bytes` of device memory (len matches,
    // checked above); caller guarantees `dst` is writable for `bytes`.
    let res = unsafe { (device.driver().memory.download)(dst, buffer.ptr, bytes) };
    if res != 0 {
        return Err(HephaestusError::TransferFailed {
            message: format!("download cuMemcpyDtoH_v2({bytes} bytes) -> {res}"),
        });
    }
    Ok(())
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
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let buffer = self.alloc_uninitialized_with_hint::<T>(len, hint)?;
        let bytes = len.checked_mul(core::mem::size_of::<T>()).ok_or_else(|| {
            HephaestusError::AllocationFailed {
                message: format!("byte count overflow for {len} elements"),
            }
        })?;
        if bytes == 0 {
            return Ok(buffer);
        }

        // SAFETY: `buffer.raw()` addresses `bytes` of device memory owned by
        // this buffer, and the checked byte count covers the allocation.
        let res = unsafe { (self.driver().memory.fill)(buffer.raw(), 0, bytes) };
        if res != 0 {
            return Err(HephaestusError::TransferFailed {
                message: format!("zero-init cuMemsetD8_v2 -> {res}"),
            });
        }
        Ok(buffer)
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        validate_buffer_size::<T>(len)?;
        let tier = Self::allocation_tier(hint)?;
        let bytes = len.checked_mul(core::mem::size_of::<T>()).ok_or_else(|| {
            HephaestusError::AllocationFailed {
                message: format!("byte count overflow for {len} elements"),
            }
        })?;
        if bytes == 0 {
            return Ok(CudaBuffer::new(0, len, tier, self.context.clone()));
        }
        let ptr = self.alloc_bytes(bytes)?;
        Ok(CudaBuffer::new(ptr, len, tier, self.context.clone()))
    }

    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        validate_slice_alignment(host)?;
        let len = host.len();
        let tier = Self::allocation_tier(hint)?;
        let bytes = core::mem::size_of_val(host);
        if bytes == 0 {
            return Ok(CudaBuffer::new(0, len, tier, self.context.clone()));
        }
        let ptr = self.alloc_bytes(bytes)?;

        // SAFETY: `ptr` addresses `bytes` of device memory just allocated;
        // `host` is `bytes` of readable host memory (`T: Pod`). The buffer owns
        // `ptr`, so it is freed if the copy fails.
        let res = unsafe {
            (self.driver().memory.upload)(ptr, host.as_ptr().cast::<core::ffi::c_void>(), bytes)
        };
        let buffer = CudaBuffer::<T>::new(ptr, len, tier, self.context.clone());
        if res != 0 {
            return Err(HephaestusError::TransferFailed {
                message: format!("upload cuMemcpyHtoD_v2({bytes} bytes) -> {res}"),
            });
        }
        Ok(buffer)
    }

    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<()> {
        // SAFETY: `out` is a valid writable host slice of `out.len()` `T: Pod` elements.
        unsafe { download_raw_cuda(self, buffer, out.as_mut_ptr().cast::<c_void>(), out.len()) }
    }

    fn download_owned<T: Pod>(&self, buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        hephaestus_core::download_owned_into_vec!(T, buffer.len, "CUDA host download", |out| {
            // SAFETY: `out` is a valid writable slice of `out.len()` `MaybeUninit<T>`
            // elements (`T: Pod`); on `Ok(())` `cuMemcpyDtoH_v2` wrote every byte.
            unsafe { download_raw_cuda(self, buffer, out.as_mut_ptr().cast::<c_void>(), out.len()) }
        })
    }

    fn write_buffer<T: Pod>(&self, buffer: &Self::Buffer<T>, host: &[T]) -> Result<()> {
        if !buffer.belongs_to(self) {
            return Err(HephaestusError::DispatchFailed {
                message: "CUDA buffer belongs to a different device context".to_owned(),
            });
        }
        validate_slice_alignment(host)?;
        if host.len() != buffer.len {
            return Err(HephaestusError::LengthMismatch {
                host_len: host.len(),
                device_len: buffer.len,
            });
        }
        if host.is_empty() || core::mem::size_of::<T>() == 0 {
            return Ok(());
        }
        self.bind()?;
        let bytes = std::mem::size_of_val(host);

        // SAFETY: `buffer.ptr` is a valid device pointer allocated by this
        // device; `host` is `bytes` of readable host memory (`T: Pod`).
        let res = unsafe {
            (self.driver().memory.upload)(buffer.raw(), host.as_ptr() as *const c_void, bytes)
        };
        if res != 0 {
            return Err(HephaestusError::TransferFailed {
                message: format!("write_buffer cuMemcpyHtoD_v2({bytes} bytes) -> {res}"),
            });
        }
        Ok(())
    }

    #[inline]
    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &Self::Buffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        CudaDevice::write_sub_buffer(self, buffer, offset, host)
    }

    fn copy_buffer<T: Pod>(&self, src: &CudaBuffer<T>, dst: &CudaBuffer<T>) -> Result<()> {
        let mut stream = self.stream()?;
        stream.copy(src, dst)?;
        stream.submit()?;
        self.synchronize_default_stream()
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        CudaDevice::topology(self)
    }

    fn synchronize(&self) -> Result<()> {
        self.bind()?;
        // SAFETY: the CUDA context is current for this thread after `bind`.
        let res = unsafe { (self.driver().context.synchronize)() };
        if res != 0 {
            return Err(HephaestusError::TransferFailed {
                message: format!("cuCtxSynchronize -> {res}"),
            });
        }
        Ok(())
    }

    fn memory_profile(&self) -> hephaestus_core::MemoryProfile {
        let info = ComputeDevice::device_info(self);
        let topo = self.accelerator_topology();
        let mut profile = hephaestus_core::MemoryProfile::from_device_info(&info, topo.as_ref());
        profile.available_bytes = self.free_memory_bytes().ok();
        profile.supports_host_pinned_staging = true;
        profile
    }

    fn dispatch_profile(&self) -> hephaestus_core::DispatchProfile {
        use hephaestus_core::{
            DispatchProfile, ExecutionModel, LaunchOverhead, PrecisionSet, WorkloadKindSet,
        };
        let info = ComputeDevice::device_info(self);
        let unified = info.kind.is_unified_memory_default();
        DispatchProfile {
            execution_model: ExecutionModel::Simt,
            supported_precisions: PrecisionSet::F64
                .union(PrecisionSet::F32)
                .union(PrecisionSet::TF32)
                .union(PrecisionSet::F16)
                .union(PrecisionSet::BF16)
                .union(PrecisionSet::I32)
                .union(PrecisionSet::U32)
                .union(PrecisionSet::I8),
            preferred_precisions: PrecisionSet::F32
                .union(PrecisionSet::TF32)
                .union(PrecisionSet::F16)
                .union(PrecisionSet::BF16),
            supported_workloads: WorkloadKindSet::ALL_SIMT,
            launch_overhead: if unified {
                LaunchOverhead::LowLatencyLocal
            } else {
                LaunchOverhead::DriverQueued
            },
            preferred_alignment: 256,
            max_concurrent_queues: 4,
            supports_dynamic_shapes: true,
            supports_async_overlap: true,
            min_efficient_work_items: if unified { 1024 } else { 4096 },
        }
    }
}

impl CudaDevice {
    /// Wait for every operation enqueued on the legacy/null default stream.
    ///
    /// Crate-internal barrier for async-copy paths whose enqueued transfers
    /// must not outlive their enclosing frame (2-D region copies drain it on
    /// every exit, error exits included).
    pub(crate) fn synchronize_default_stream(&self) -> Result<()> {
        self.bind()?;
        // SAFETY: this device's context is current after `bind`; a null stream
        // handle denotes the default stream used by synchronous-form copies.
        let res = unsafe { (self.driver().context.synchronize_stream)(core::ptr::null_mut()) };
        if res != 0 {
            return Err(HephaestusError::TransferFailed {
                message: format!("cuStreamSynchronize(default) -> {res}"),
            });
        }
        Ok(())
    }
}
