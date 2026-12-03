//! Mapped-buffer lifetime and validated readback region metadata.

use std::time::{Duration, Instant};

use hephaestus_core::{HephaestusError, Result};

use super::{WgpuDevice, poll_failure};

/// Cancels a pending map or releases an active mapping before pooled staging
/// storage can be recycled, including error and unwind exits.
struct MappingLifecycle<'a>(&'a wgpu::Buffer);

#[derive(Clone, Copy)]
pub(super) struct ReadbackRegion {
    pub(super) copy_offset: u64,
    pub(super) copy_size: u64,
    pub(super) prefix: usize,
    pub(super) len: usize,
}

impl ReadbackRegion {
    pub(super) fn new(byte_offset: u64, byte_len: u64) -> Result<Self> {
        let alignment = wgpu::COPY_BUFFER_ALIGNMENT;
        let prefix = byte_offset % alignment;
        let unpadded =
            byte_len
                .checked_add(prefix)
                .ok_or_else(|| HephaestusError::AllocationFailed {
                    message: "readback byte length and alignment prefix overflow u64".to_owned(),
                })?;
        let copy_size = WgpuDevice::aligned_size(unpadded, alignment)?;
        let end = usize::try_from(unpadded).map_err(|_| HephaestusError::AllocationFailed {
            message: format!("readback byte range {unpadded} exceeds host index range"),
        })?;
        let copy_offset = byte_offset - prefix;
        let prefix = usize::try_from(prefix).expect("copy alignment fits the host index");
        Ok(Self {
            copy_offset,
            copy_size,
            prefix,
            len: end - prefix,
        })
    }
}

impl Drop for MappingLifecycle<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.unmap();
    }
}

impl WgpuDevice {
    /// Submit a staging transfer and read its initialized byte range with one
    /// shared budget for GPU completion and callback delivery.
    pub(crate) fn read_staging<R>(
        &self,
        staging: &wgpu::Buffer,
        copy_size: u64,
        timeout: Duration,
        label: &str,
        encode: impl FnOnce(&mut wgpu::CommandEncoder) -> Result<()>,
        consume: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        if copy_size == 0
            || copy_size > staging.size()
            || !copy_size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(HephaestusError::TransferFailed {
                message: format!("{label}: invalid staging readback size {copy_size}"),
            });
        }

        let expected =
            usize::try_from(copy_size).map_err(|_| HephaestusError::AllocationFailed {
                message: format!("{label}: staging size {copy_size} exceeds host index range"),
            })?;
        // Acquire both owners before submission. If the callback is delivered
        // on another polling thread, its slot stays claimed until both exit.
        let (completion, callback) = self.map_completion_pool.acquire();
        let submission = self.buffer_operation(label, || {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            encode(&mut encoder)?;
            Ok(self.queue.submit(Some(encoder.finish())))
        })?;
        let slice = staging.slice(..copy_size);
        slice.map_async(wgpu::MapMode::Read, move |result| callback.complete(result));
        let _mapping = MappingLifecycle(staging);

        let started = Instant::now();
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(timeout),
            })
            .map_err(|error| poll_failure(label, timeout, &error))?;
        completion.wait(started, timeout, label)?;

        // Drop the mapped view before the mapping guard unmaps the buffer,
        // including when the consumer unwinds.
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| HephaestusError::TransferFailed {
                message: format!("{label}: mapped-range acquisition failed: {error}"),
            })?;
        if mapped.len() != expected {
            return Err(HephaestusError::TransferFailed {
                message: format!(
                    "{label}: mapped {} bytes, expected {expected}",
                    mapped.len()
                ),
            });
        }
        Ok(consume(&mapped))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_windows_cover_unaligned_ranges_within_padded_storage() {
        let data: [u8; 20] = std::array::from_fn(|i| u8::try_from(i).expect("test index"));
        let logical_len = 19;
        for start in 0..logical_len {
            for end in start + 1..=logical_len {
                let region = ReadbackRegion::new(start as u64, (end - start) as u64)
                    .expect("representable readback");
                let first = usize::try_from(region.copy_offset).expect("copy offset fits");
                let size = usize::try_from(region.copy_size).expect("copy size fits");
                assert_eq!(first % 4, 0);
                assert_eq!(size % 4, 0);
                let mapped = &data[first..first + size];
                assert_eq!(
                    &mapped[region.prefix..region.prefix + region.len],
                    &data[start..end]
                );
            }
        }
    }
}
