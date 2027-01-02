//! Host-device transfer operations.

use super::{ReadbackRegion, WgpuDevice, device_wait_deadline};
use crate::infrastructure::buffer::WgpuBuffer;
use eunomia::Pod;
use hephaestus_core::{HephaestusError, Result, validate_slice_alignment};
use std::time::Duration;

impl WgpuDevice {
    unsafe fn download_raw_into<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        dst: *mut u8,
        dst_len: usize,
        timeout: Duration,
    ) -> Result<()> {
        let byte_len =
            dst_len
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
        if dst_len == 0 || core::mem::size_of::<T>() == 0 {
            return Ok(());
        }

        let region = ReadbackRegion::new(0, Self::byte_size::<T>(buffer.len)?)?;
        self.stage_and_read(buffer, region, timeout, "hephaestus-download", |bytes| {
            assert_eq!(bytes.len(), byte_len);
            // SAFETY: caller guarantees `dst` is valid for `byte_len` writable
            // bytes and does not alias the mapped staging buffer slice `bytes`.
            unsafe {
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            }
        })
    }

    pub(super) fn download_into<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        out: &mut [T],
        timeout: Duration,
    ) -> Result<()> {
        // SAFETY: `out` is a valid, exclusively borrowed writable buffer of
        // `out.len()` elements of `T: Pod` and cannot alias the staging map.
        unsafe { self.download_raw_into(buffer, out.as_mut_ptr().cast::<u8>(), out.len(), timeout) }
    }

    pub(super) fn download_into_uninit<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        out: &mut [core::mem::MaybeUninit<T>],
        timeout: Duration,
    ) -> Result<()> {
        // SAFETY: `out` is a valid, exclusively borrowed writable buffer of
        // `out.len()` elements of `MaybeUninit<T>` (`T: Pod`) and cannot alias
        // the staging map. On `Ok(())`, every byte in `out` has been copied.
        unsafe { self.download_raw_into(buffer, out.as_mut_ptr().cast::<u8>(), out.len(), timeout) }
    }

    /// Copy a device buffer into a host slice with an explicit completion deadline.
    ///
    /// [`ComputeDevice::download`](hephaestus_core::ComputeDevice::download) already carries a deadline; use this form
    /// only when the caller's own bound differs from the backend default.
    ///
    /// # Errors
    ///
    /// Returns the same validation and transfer errors as
    /// [`ComputeDevice::download`](hephaestus_core::ComputeDevice::download), plus
    /// [`HephaestusError::DeviceWaitTimeout`] when the device does not
    /// complete before `timeout`.
    pub fn download_with_timeout<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        out: &mut [T],
        timeout: std::time::Duration,
    ) -> Result<()> {
        self.download_into(buffer, out, timeout)
    }

    /// Copy a subset of a device buffer's contents into a host slice (device→host).
    ///
    /// The transfer starts at element `offset` in the device buffer and copies
    /// `out.len()` elements. The range `offset..offset + out.len()` must be within
    /// `buffer.len`. The element offset need not be aligned to a WGPU copy
    /// boundary. Adjacent bytes used for alignment are excluded from the result.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::LengthMismatch`] if the requested range falls outside the buffer bounds.
    /// [`HephaestusError::AllocationFailed`] if element byte conversion overflows `u64`.
    pub fn download_sub_buffer<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        offset: usize,
        out: &mut [T],
    ) -> Result<()> {
        validate_slice_alignment(out)?;
        let end =
            offset
                .checked_add(out.len())
                .ok_or_else(|| HephaestusError::AllocationFailed {
                    message: format!("offset {offset} + out.len() {} overflows usize", out.len()),
                })?;
        if end > buffer.len {
            return Err(HephaestusError::LengthMismatch {
                host_len: end,
                device_len: buffer.len,
            });
        }
        if out.is_empty() || core::mem::size_of::<T>() == 0 {
            return Ok(());
        }

        let region = ReadbackRegion::new(
            Self::byte_size::<T>(offset)?,
            Self::byte_size::<T>(out.len())?,
        )?;
        self.stage_and_read(
            buffer,
            region,
            device_wait_deadline(),
            "hephaestus-download-sub",
            |bytes| eunomia::layout::cast_slice_mut(out).copy_from_slice(bytes),
        )
    }

    /// Overwrite a subset of a device buffer with host data (host→device).
    ///
    /// Writes `host.len()` elements starting at element `offset` in the device buffer.
    /// The range `offset..offset + host.len()` must be within `buffer.len`.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::LengthMismatch`] if the requested range falls outside the buffer bounds.
    /// [`HephaestusError::AllocationFailed`] if byte conversion, host padding, or
    /// queue staging allocation fails. [`HephaestusError::TransferFailed`] if
    /// the requested interior range is not copy-aligned.
    /// [`HephaestusError::DispatchFailed`] if the destination belongs to another
    /// device or WGPU rejects the write. Rejected requests preserve its values.
    pub fn write_sub_buffer<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        offset: usize,
        host: &[T],
    ) -> Result<()> {
        validate_slice_alignment(host)?;
        let end =
            offset
                .checked_add(host.len())
                .ok_or_else(|| HephaestusError::AllocationFailed {
                    message: format!(
                        "offset {offset} + host.len() {} overflows usize",
                        host.len()
                    ),
                })?;
        if end > buffer.len {
            return Err(HephaestusError::LengthMismatch {
                host_len: end,
                device_len: buffer.len,
            });
        }
        if host.is_empty() {
            return Ok(());
        }

        // Byte offset reuses the existing checked multiplication.
        let byte_offset = Self::byte_size::<T>(offset)?;
        Self::validate_copy_offset(byte_offset)?;
        let bytes = eunomia::layout::cast_slice(host);
        if end == buffer.len {
            Self::with_padded_host_bytes(host, |payload| {
                self.write_bytes(buffer, byte_offset, payload)
            })
        } else if bytes.len() % (wgpu::COPY_BUFFER_ALIGNMENT as usize) == 0 {
            self.write_bytes(buffer, byte_offset, bytes)
        } else {
            Err(HephaestusError::TransferFailed {
                message: format!(
                    "interior sub-buffer byte length {} must be a multiple of {} bytes",
                    bytes.len(),
                    wgpu::COPY_BUFFER_ALIGNMENT
                ),
            })
        }
    }

    pub(super) fn write_bytes<T: Pod>(
        &self,
        buffer: &WgpuBuffer<T>,
        offset: u64,
        bytes: &[u8],
    ) -> Result<()> {
        // WGPU resource IDs belong to an instance. A foreign handle can fail
        // resource lookup before WGPU reaches its scoped validation path.
        if !buffer.belongs_to(&self.pipeline_cache) {
            return Err(HephaestusError::DispatchFailed {
                message: "WGPU transfer destination belongs to a different device".to_owned(),
            });
        }
        self.flush_batch()?;
        self.scoped_operation("hephaestus-buffer-write", || {
            self.queue.write_buffer(buffer.raw(), offset, bytes);
            Ok(())
        })
    }
}

impl WgpuDevice {
    pub(crate) fn validate_readback_buffer<T>(&self, buffer: &WgpuBuffer<T>) -> Result<()> {
        if !buffer.belongs_to(&self.pipeline_cache) {
            return Err(HephaestusError::DispatchFailed {
                message: "WGPU readback buffer belongs to a different device".to_owned(),
            });
        }
        Ok(())
    }

    pub(super) fn stage_and_read<T, R>(
        &self,
        source: &WgpuBuffer<T>,
        region: ReadbackRegion,
        timeout: Duration,
        label: &str,
        consume: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.validate_readback_buffer(source)?;
        let staging = self.get_staging_buffer(region.copy_size)?;
        self.read_staging(
            &staging,
            region.copy_size,
            timeout,
            label,
            |encoder| {
                encoder.copy_buffer_to_buffer(
                    source.raw(),
                    region.copy_offset,
                    &staging,
                    0,
                    region.copy_size,
                );
                Ok(())
            },
            |bytes| consume(&bytes[region.prefix..region.prefix + region.len]),
        )
    }
}
