use core::{ffi::c_void, ptr};

use eunomia::Pod;
use hephaestus_core::{
    CommandStream, ComputeDevice, DeviceInfo, HephaestusError, KernelDevice, Result,
    validate_buffer_size, validate_slice_alignment,
};

use super::device::RocmDevice;
use super::driver::{HIP_SUCCESS, HipMemcpyKind};
use super::{DevicePtr, buffer::RocmBuffer};

fn checked_bytes<T>(len: usize) -> Result<usize> {
    validate_buffer_size::<T>(len)?;
    len.checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| HephaestusError::AllocationFailed {
            message: format!(
                "ROCm buffer byte size calculation overflows (elements: {len}, element size: {})",
                core::mem::size_of::<T>()
            ),
        })
}

fn checked_transfer_bytes<T>(slice: &[T]) -> Result<usize> {
    validate_slice_alignment(slice)?;
    slice
        .len()
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| HephaestusError::TransferFailed {
            message: format!(
                "ROCm transfer byte size calculation overflows (elements: {}, element size: {})",
                slice.len(),
                core::mem::size_of::<T>()
            ),
        })
}

/// SAFETY: `dst` must point to at least `dst_len * size_of::<T>()` writable bytes
/// that do not overlap device memory. On `Ok(())`, every byte has been written.
unsafe fn download_raw_rocm<T: Pod>(
    device: &RocmDevice,
    buffer: &RocmBuffer<T>,
    dst: *mut c_void,
    dst_len: usize,
) -> Result<()> {
    if !buffer.belongs_to(device) {
        return Err(HephaestusError::DispatchFailed {
            message: "ROCm buffer belongs to a different device context".to_owned(),
        });
    }
    if dst_len != buffer.len {
        return Err(HephaestusError::LengthMismatch {
            host_len: dst_len,
            device_len: buffer.len,
        });
    }
    let bytes = dst_len
        .checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| HephaestusError::TransferFailed {
            message: format!(
                "ROCm transfer byte size calculation overflows (elements: {dst_len}, element size: {})",
                core::mem::size_of::<T>()
            ),
        })?;
    if bytes == 0 {
        return Ok(());
    }
    device.context.set_current()?;
    let driver = device.context.driver();
    // SAFETY: `buffer.raw()` is owned HIP device memory for the current
    // device; caller guarantees `dst` is writable for exactly `bytes`.
    let status = unsafe {
        (driver.memcpy)(
            dst,
            buffer.raw().cast_const(),
            bytes,
            HipMemcpyKind::DeviceToHost,
        )
    };
    if status == HIP_SUCCESS {
        Ok(())
    } else {
        Err(HephaestusError::TransferFailed {
            message: super::device::status_message(driver, status, "hipMemcpy device-to-host"),
        })
    }
}

impl ComputeDevice for RocmDevice {
    type Buffer<T: Pod> = RocmBuffer<T>;

    #[inline]
    fn backend_name(&self) -> &'static str {
        "rocm"
    }

    #[inline]
    fn device_info(&self) -> DeviceInfo {
        RocmDevice::device_info(self).clone()
    }

    fn alloc_zeroed_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let bytes = checked_bytes::<T>(len)?;
        let buffer = self.alloc_uninitialized_with_hint::<T>(len, hint)?;
        if bytes == 0 {
            return Ok(buffer);
        }
        self.context.set_current()?;
        let driver = self.context.driver();
        // SAFETY: `buffer.raw()` is the live HIP allocation created above and
        // `bytes` is its checked size.
        let status = unsafe { (driver.memset)(buffer.raw(), 0, bytes) };
        if status != HIP_SUCCESS {
            return Err(HephaestusError::AllocationFailed {
                message: super::device::status_message(driver, status, "hipMemset"),
            });
        }
        Ok(buffer)
    }

    fn alloc_uninitialized_with_hint<T: Pod>(
        &self,
        len: usize,
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let tier = Self::allocation_tier(hint)?;
        let bytes = checked_bytes::<T>(len)?;
        self.context.set_current()?;
        let driver = self.context.driver();
        let ptr = if bytes == 0 {
            ptr::null_mut()
        } else {
            let mut ptr: DevicePtr = ptr::null_mut();
            // SAFETY: `ptr` is a valid out-pointer and `bytes` was checked for
            // overflow before crossing the HIP allocation boundary.
            let status = unsafe { (driver.malloc)(&mut ptr, bytes) };
            if status != HIP_SUCCESS {
                return Err(HephaestusError::AllocationFailed {
                    message: super::device::status_message(driver, status, "hipMalloc"),
                });
            }
            ptr
        };
        Ok(RocmBuffer::new(ptr, len, tier, self.context.clone()))
    }

    fn upload_with_hint<T: Pod>(
        &self,
        host: &[T],
        hint: themis::PlacementHint,
    ) -> Result<Self::Buffer<T>> {
        let buffer = self.alloc_uninitialized_with_hint(host.len(), hint)?;
        self.write_buffer(&buffer, host)?;
        Ok(buffer)
    }

    fn download<T: Pod>(&self, buffer: &Self::Buffer<T>, out: &mut [T]) -> Result<()> {
        // SAFETY: `out` is a valid writable host slice of `out.len()` `T: Pod` elements.
        unsafe { download_raw_rocm(self, buffer, out.as_mut_ptr().cast::<c_void>(), out.len()) }
    }

    fn download_owned<T: Pod>(&self, buffer: &Self::Buffer<T>) -> Result<Vec<T>> {
        hephaestus_core::download_owned_into_vec!(T, buffer.len, "ROCm host download", |out| {
            // SAFETY: `out` is a valid writable slice of `out.len()` `MaybeUninit<T>`
            // elements (`T: Pod`); on `Ok(())` `hipMemcpy` wrote every byte.
            unsafe { download_raw_rocm(self, buffer, out.as_mut_ptr().cast::<c_void>(), out.len()) }
        })
    }

    fn write_buffer<T: Pod>(&self, buffer: &Self::Buffer<T>, host: &[T]) -> Result<()> {
        if !buffer.belongs_to(self) {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm buffer belongs to a different device context".to_owned(),
            });
        }
        if host.len() != buffer.len {
            return Err(HephaestusError::LengthMismatch {
                host_len: host.len(),
                device_len: buffer.len,
            });
        }
        let bytes = checked_transfer_bytes(host)?;
        if bytes == 0 {
            return Ok(());
        }
        self.context.set_current()?;
        let driver = self.context.driver();
        // SAFETY: `buffer.raw()` is owned HIP device memory for the current
        // device; `host` is a valid readable host slice of exactly `bytes`.
        let status = unsafe {
            (driver.memcpy)(
                buffer.raw(),
                host.as_ptr().cast::<c_void>(),
                bytes,
                HipMemcpyKind::HostToDevice,
            )
        };
        if status == HIP_SUCCESS {
            Ok(())
        } else {
            Err(HephaestusError::TransferFailed {
                message: super::device::status_message(driver, status, "hipMemcpy host-to-device"),
            })
        }
    }

    fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &Self::Buffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        if !buffer.belongs_to(self) {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm buffer belongs to a different device context".to_owned(),
            });
        }
        let end =
            offset
                .checked_add(host.len())
                .ok_or_else(|| HephaestusError::TransferFailed {
                    message: format!(
                        "ROCm sub-buffer range overflows: offset {offset}, length {}",
                        host.len()
                    ),
                })?;
        if end > buffer.len {
            return Err(HephaestusError::LengthMismatch {
                host_len: end,
                device_len: buffer.len,
            });
        }
        let bytes = checked_transfer_bytes(host)?;
        if bytes == 0 {
            return Ok(());
        }
        let offset_bytes = offset
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| HephaestusError::TransferFailed {
                message: format!("ROCm sub-buffer byte offset overflows: offset {offset}"),
            })?;
        self.context.set_current()?;
        let driver = self.context.driver();
        // SAFETY: `end <= buffer.len` and the checked byte arithmetic prove
        // that the HIP allocation contains the complete destination range.
        let destination = unsafe { buffer.raw().cast::<u8>().add(offset_bytes).cast::<c_void>() };
        // SAFETY: `destination` is the in-bounds HIP device subrange above;
        // `host` is a valid readable host slice of exactly `bytes`.
        let status = unsafe {
            (driver.memcpy)(
                destination,
                host.as_ptr().cast::<c_void>(),
                bytes,
                HipMemcpyKind::HostToDevice,
            )
        };
        if status == HIP_SUCCESS {
            Ok(())
        } else {
            Err(HephaestusError::TransferFailed {
                message: super::device::status_message(
                    driver,
                    status,
                    "hipMemcpy host-to-device subrange",
                ),
            })
        }
    }

    fn copy_buffer<T: Pod>(&self, src: &RocmBuffer<T>, dst: &RocmBuffer<T>) -> Result<()> {
        let mut stream = self.stream()?;
        stream.copy(src, dst)?;
        stream.submit()
    }

    fn topology(&self) -> Option<&themis::GpuTopology> {
        RocmDevice::topology(self)
    }

    fn synchronize(&self) -> Result<()> {
        self.context.set_current()?;
        let driver = self.context.driver();
        // SAFETY: no pointers are passed; HIP synchronizes the current device.
        let status = unsafe { (driver.device_synchronize)() };
        if status == HIP_SUCCESS {
            Ok(())
        } else {
            Err(HephaestusError::TransferFailed {
                message: super::device::status_message(driver, status, "hipDeviceSynchronize"),
            })
        }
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
                .union(PrecisionSet::F16)
                .union(PrecisionSet::BF16)
                .union(PrecisionSet::I32)
                .union(PrecisionSet::U32)
                .union(PrecisionSet::I8),
            preferred_precisions: PrecisionSet::F32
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
