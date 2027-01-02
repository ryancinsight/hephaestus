//! Device accessors and size arithmetic.

use super::WgpuDevice;
use eunomia::Pod;
use hephaestus_core::{DeviceFeature, DeviceLimits, HephaestusError, Result};
#[cfg(test)]
use std::borrow::Cow;
use std::sync::Arc;

impl WgpuDevice {
    /// Borrow the inner wgpu device for pipeline construction.
    #[must_use]
    #[inline]
    pub fn inner(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the wgpu device `Arc`.
    #[must_use]
    #[inline]
    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Borrow the wgpu queue `Arc`.
    #[must_use]
    #[inline]
    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Return whether the typed buffer belongs to this Hephaestus device.
    ///
    /// Clones of a device share the same provenance.
    #[must_use]
    #[inline]
    pub fn owns_buffer<T>(&self, buffer: &crate::WgpuBuffer<T>) -> bool {
        buffer.belongs_to(&self.pipeline_cache)
    }

    /// Return the enabled WGPU feature set for this provider.
    #[must_use]
    #[inline]
    pub fn features(&self) -> wgpu::Features {
        self.enabled_features
    }

    /// Return the WGPU limits for this provider.
    #[must_use]
    #[inline]
    pub fn limits(&self) -> wgpu::Limits {
        (*self.enabled_limits).clone()
    }

    /// Borrow the cached enabled WGPU limits without hitting `wgpu-core`'s hub lock.
    #[must_use]
    #[inline]
    pub(crate) fn cached_limits(&self) -> &wgpu::Limits {
        &self.enabled_limits
    }

    /// Cached WGPU backend discriminant (avoids `device.adapter_info()` allocation/lock).
    #[must_use]
    #[inline]
    pub(crate) fn backend(&self) -> wgpu::Backend {
        self.backend
    }

    /// The enabled device limits mapped into the backend-neutral Hephaestus vocabulary.
    #[must_use]
    #[inline]
    pub fn device_limits(&self) -> DeviceLimits {
        Self::device_limits_from_wgpu(&self.enabled_limits)
    }

    /// Return true when the acquired device has `feature` enabled.
    #[must_use]
    #[inline]
    pub fn supports_device_feature(&self, feature: DeviceFeature) -> bool {
        self.enabled_features.contains(Self::wgpu_feature(feature))
    }

    /// Snapshot hit/miss/eviction counters for the bounded runtime-fusion pipeline cache.
    #[must_use]
    #[inline]
    pub fn fusion_pipeline_cache_stats(&self) -> super::FusionPipelineCacheStats {
        self.fusion_pipeline_cache.stats()
    }

    /// Clear all cached runtime-fusion compute pipelines on this device.
    #[inline]
    pub fn clear_fusion_pipeline_cache(&self) {
        self.fusion_pipeline_cache.clear();
    }

    /// Return true when subgroups are enabled and the adapter guarantees
    /// fixed 32-lane hardware subgroups (`subgroup_min_size == 32 &&
    /// subgroup_max_size == 32`, or Apple Silicon Metal where hardware SIMD
    /// width is fixed at 32 even though wgpu reports the Metal API range 4..=64).
    #[must_use]
    #[inline]
    pub(crate) fn has_fixed_32_subgroups(&self) -> bool {
        self.supports_device_feature(DeviceFeature::Subgroups)
            && self.adapter_info.as_ref().is_some_and(|info| {
                (info.subgroup_min_size == 32 && info.subgroup_max_size == 32)
                    || (info.backend == wgpu::Backend::Metal
                        && info.name.starts_with("Apple")
                        && info.subgroup_min_size <= 32
                        && info.subgroup_max_size >= 32)
            })
    }

    /// Exact byte size of `len` elements of `T`.
    pub(crate) fn byte_size<T>(len: usize) -> Result<u64> {
        len.checked_mul(core::mem::size_of::<T>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| HephaestusError::AllocationFailed {
                message: format!(
                    "buffer length {len} overflows byte size for {}-byte elements",
                    core::mem::size_of::<T>()
                ),
            })
    }

    /// Size in bytes of `len` elements of `T`, padded to wgpu copy alignment.
    pub(crate) fn padded_size<T>(len: usize) -> Result<u64> {
        let bytes = Self::byte_size::<T>(len)?;
        Self::aligned_size(bytes, wgpu::COPY_BUFFER_ALIGNMENT)
    }

    /// Borrow host bytes when they already meet WGPU's copy alignment; otherwise
    /// append zeroed physical padding outside the logical typed range.
    #[cfg(test)]
    pub(crate) fn padded_host_bytes<T: Pod>(host: &[T]) -> Result<Cow<'_, [u8]>> {
        let bytes: &[u8] = eunomia::layout::cast_slice(host);
        let padded_len = usize::try_from(Self::padded_size::<T>(host.len())?).map_err(|_| {
            HephaestusError::AllocationFailed {
                message: format!(
                    "padded byte size does not fit usize for {} elements of {} bytes",
                    host.len(),
                    core::mem::size_of::<T>()
                ),
            }
        })?;
        if bytes.len() == padded_len {
            return Ok(Cow::Borrowed(bytes));
        }

        let mut padded = Vec::new();
        padded.try_reserve_exact(padded_len).map_err(|error| {
            HephaestusError::AllocationFailed {
                message: format!(
                    "WGPU host padding allocation for {padded_len} bytes failed: {error}"
                ),
            }
        })?;
        padded.extend_from_slice(bytes);
        padded.resize(padded_len, 0);
        Ok(Cow::Owned(padded))
    }

    /// Borrow copy-aligned host bytes directly, or stage zero-padded bytes
    /// through a bounded thread-local [`mnemosyne_arena::ScratchPool`] (capped
    /// at 4 MiB) when padding is required, avoiding per-transfer heap
    /// allocations without pinning oversized spikes.
    pub(crate) fn with_padded_host_bytes<T: Pod, R>(
        host: &[T],
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        let bytes: &[u8] = eunomia::layout::cast_slice(host);
        let padded_len = usize::try_from(Self::padded_size::<T>(host.len())?).map_err(|_| {
            HephaestusError::AllocationFailed {
                message: format!(
                    "padded byte size does not fit usize for {} elements of {} bytes",
                    host.len(),
                    core::mem::size_of::<T>()
                ),
            }
        })?;
        if bytes.len() == padded_len {
            return f(bytes);
        }
        Self::with_bounded_padding_bytes(bytes, padded_len, f)
    }

    fn with_bounded_padding_bytes<R>(
        bytes: &[u8],
        padded_len: usize,
        f: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<R> {
        if padded_len > MAX_RETAINED_SCRATCH_BYTES {
            let mut padded = Vec::new();
            padded.try_reserve_exact(padded_len).map_err(|error| {
                HephaestusError::AllocationFailed {
                    message: format!(
                        "WGPU host padding allocation for {padded_len} bytes failed: {error}"
                    ),
                }
            })?;
            padded.extend_from_slice(bytes);
            padded.resize(padded_len, 0);
            return f(&padded);
        }
        PADDING_POOL.with(|pool| {
            let _guard = ScratchCapGuard {
                pool,
                max_bytes: MAX_RETAINED_SCRATCH_BYTES,
            };
            pool.with_scratch(padded_len, |scratch| {
                let target = &mut scratch[..padded_len];
                target[..bytes.len()].copy_from_slice(bytes);
                target[bytes.len()..].fill(0);
                f(target)
            })
        })
    }

    /// Ensure a WGPU copy starts at a valid byte boundary.
    pub(super) fn validate_copy_offset(byte_offset: u64) -> Result<()> {
        if !byte_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(HephaestusError::TransferFailed {
                message: format!(
                    "sub-buffer offset {byte_offset} must be a multiple of {} bytes",
                    wgpu::COPY_BUFFER_ALIGNMENT
                ),
            });
        }
        Ok(())
    }

    /// Align `size` upward to `alignment`.
    pub(super) fn aligned_size(size: u64, alignment: u64) -> Result<u64> {
        if alignment == 0 {
            return Err(HephaestusError::AllocationFailed {
                message: format!("buffer byte size {size} cannot be aligned to 0 bytes"),
            });
        }
        size.checked_add(alignment - 1)
            .and_then(|bytes| (bytes / alignment).checked_mul(alignment))
            .ok_or_else(|| HephaestusError::AllocationFailed {
                message: format!("buffer byte size {size} cannot be aligned to {alignment} bytes"),
            })
    }
}

const MAX_RETAINED_SCRATCH_BYTES: usize = 4 * 1024 * 1024;

thread_local! {
    static PADDING_POOL: mnemosyne_arena::ScratchPool<u8> =
        const { mnemosyne_arena::ScratchPool::new() };
}

struct ScratchCapGuard<'a> {
    pool: &'a mnemosyne_arena::ScratchPool<u8>,
    max_bytes: usize,
}

impl Drop for ScratchCapGuard<'_> {
    fn drop(&mut self) {
        if self.pool.borrow_depth() == 0 && self.pool.total_capacity_bytes() > self.max_bytes {
            self.pool.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_RETAINED_SCRATCH_BYTES, PADDING_POOL, WgpuDevice};

    #[test]
    fn aligned_size_rejects_zero_and_overflow() {
        assert!(WgpuDevice::aligned_size(16, 0).is_err());
        assert!(WgpuDevice::aligned_size(u64::MAX, 16).is_err());
        assert_eq!(WgpuDevice::aligned_size(13, 4).expect("aligned"), 16);
    }

    #[test]
    fn padding_pool_caps_retained_bytes_after_oversized_call() {
        let small = [1u8, 2, 3];
        WgpuDevice::with_padded_host_bytes(&small, |buf| {
            assert_eq!(buf, &[1, 2, 3, 0]);
            Ok(())
        })
        .expect("small pad");
        let warm = PADDING_POOL.with(mnemosyne_arena::ScratchPool::total_capacity_bytes);
        assert!(warm > 0 && warm <= MAX_RETAINED_SCRATCH_BYTES);

        let oversized = vec![7u8; MAX_RETAINED_SCRATCH_BYTES + 1];
        WgpuDevice::with_padded_host_bytes(&oversized, |buf| {
            assert_eq!(buf.len(), MAX_RETAINED_SCRATCH_BYTES + 4);
            assert_eq!(buf[MAX_RETAINED_SCRATCH_BYTES], 7);
            assert_eq!(&buf[MAX_RETAINED_SCRATCH_BYTES + 1..], &[0, 0, 0]);
            Ok(())
        })
        .expect("oversized pad");
        let after = PADDING_POOL.with(mnemosyne_arena::ScratchPool::total_capacity_bytes);
        assert!(after <= MAX_RETAINED_SCRATCH_BYTES);
    }
}
