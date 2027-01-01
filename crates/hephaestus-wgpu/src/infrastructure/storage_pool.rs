//! 16-byte-aligned size-class storage slab pooling for [`WgpuDevice`](super::device::WgpuDevice).
//!
//! Uses 4 equal sub-bins per power of two (octave) starting at 64 bytes,
//! capping internal fragmentation at 25% while keeping every slab 16-byte
//! aligned (a multiple of `wgpu::COPY_BUFFER_ALIGNMENT`).

use smallvec::{SmallVec, smallvec};
use std::sync::Mutex;

/// Minimum pooled storage slab size in bytes.
pub(crate) const MIN_SLAB_BYTES: u64 = 64;
/// Default retention cap for the storage slab pool (256 MiB).
pub(crate) const DEFAULT_STORAGE_POOL_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// Number of equal sub-bins per power-of-two octave.
const SUB_BINS_PER_OCTAVE: u32 = 4;
/// Base octave (`2^6 == 64`).
const MIN_OCTAVE: u32 = 6;

/// Telemetry snapshot for a device's size-class storage slab pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoragePoolStats {
    /// Number of slab allocations satisfied from a recycled buffer.
    pub hits: u64,
    /// Number of slab allocations that required creating a fresh `wgpu::Buffer`.
    pub misses: u64,
    /// Number of buffers dropped because of byte-cap eviction, oversize,
    /// non-size-class rejection, or drain.
    pub evictions: u64,
    /// Total physical bytes currently retained in the pool.
    pub pooled_bytes: u64,
    /// High-water mark of physical bytes retained in the pool.
    pub peak_bytes: u64,
}

/// Round `bytes` upward to the smallest 16-byte-aligned 4-sub-bin log2 size class.
///
/// Returns `(class_index, slab_bytes)`, or `None` if `bytes == 0` or rounding overflows `u64`.
#[must_use]
pub(crate) fn size_class_bytes(bytes: u64) -> Option<(usize, u64)> {
    if bytes == 0 {
        return None;
    }
    let clamped = bytes.max(MIN_SLAB_BYTES);
    let octave = clamped.ilog2();
    let step_shift = octave - 2; // octave >= 6 => step_shift >= 4 => step >= 16 bytes
    let step = 1_u64 << step_shift;
    let rounded = clamped.checked_add(step - 1)? & !(step - 1);
    let rounded_octave = rounded.ilog2();
    let sub = (rounded >> (rounded_octave - 2)) & 0b11;
    let class_index =
        usize::try_from(u64::from((rounded_octave - MIN_OCTAVE) * SUB_BINS_PER_OCTAVE) + sub)
            .ok()?;
    Some((class_index, rounded))
}

#[derive(Debug)]
struct StorageSlabPoolInner {
    max_bytes: u64,
    buckets: Vec<Vec<wgpu::Buffer>>,
    /// Bitmask of non-empty buckets for `class_index < 128` (covers up to 128 GiB
    /// slabs), enabling O(1) largest-slab eviction via `leading_zeros`.
    occupied_mask: u128,
    stats: StoragePoolStats,
}

impl StorageSlabPoolInner {
    #[inline]
    fn set_occupied(&mut self, class_index: usize) {
        if class_index < 128 {
            self.occupied_mask |= 1_u128 << class_index;
        }
    }

    #[inline]
    fn clear_occupied(&mut self, class_index: usize) {
        if class_index < 128 {
            self.occupied_mask &= !(1_u128 << class_index);
        }
    }

    fn pop_largest(&mut self) -> Option<wgpu::Buffer> {
        if self.buckets.len() > 128 {
            for bucket in self.buckets[128..].iter_mut().rev() {
                if let Some(buf) = bucket.pop() {
                    return Some(buf);
                }
            }
        }
        if self.occupied_mask == 0 {
            return None;
        }
        let idx = 127 - (self.occupied_mask.leading_zeros() as usize);
        let bucket = &mut self.buckets[idx];
        let buf = bucket.pop();
        if bucket.is_empty() {
            self.clear_occupied(idx);
        }
        buf
    }
}

/// Thread-safe size-class storage buffer slab pool.
#[derive(Debug)]
pub(crate) struct StorageSlabPool {
    inner: Mutex<StorageSlabPoolInner>,
}

impl StorageSlabPool {
    /// Create a new slab pool with the default byte cap.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(DEFAULT_STORAGE_POOL_MAX_BYTES)
    }

    /// Create a new slab pool retaining at most `max_bytes` of idle storage.
    #[must_use]
    pub(crate) fn with_max_bytes(max_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(StorageSlabPoolInner {
                max_bytes,
                buckets: Vec::new(),
                occupied_mask: 0,
                stats: StoragePoolStats::default(),
            }),
        }
    }

    /// Pop a buffer for exact `class_index`, recording a hit or miss.
    pub(crate) fn take(&self, class_index: usize) -> Option<wgpu::Buffer> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (buffer, became_empty) = match inner.buckets.get_mut(class_index) {
            Some(bucket) => {
                let buf = bucket.pop();
                (buf, bucket.is_empty())
            }
            None => (None, false),
        };
        if let Some(ref buf) = buffer {
            if became_empty {
                inner.clear_occupied(class_index);
            }
            inner.stats.hits = inner.stats.hits.saturating_add(1);
            inner.stats.pooled_bytes = inner.stats.pooled_bytes.saturating_sub(buf.size());
        } else {
            inner.stats.misses = inner.stats.misses.saturating_add(1);
        }
        buffer
    }

    /// Recycle a uniquely owned storage buffer into its exact size-class bucket.
    ///
    /// Evicts largest idle slabs if needed to stay within `max_bytes`. Drops the
    /// buffer immediately if its size exceeds `max_bytes` or does not match an
    /// exact size class.
    ///
    /// Returns any previously pooled idle slabs evicted to enforce `max_bytes`
    /// so callers can selectively invalidate secondary caches that might still
    /// retain strong handles to those slabs before dropping them.
    pub(crate) fn recycle(&self, buffer: wgpu::Buffer) -> SmallVec<[wgpu::Buffer; 4]> {
        let size = buffer.size();
        let Some((class_index, class_bytes)) = size_class_bytes(size) else {
            return smallvec![buffer];
        };
        if size != class_bytes {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.stats.evictions = inner.stats.evictions.saturating_add(1);
            return smallvec![buffer];
        }

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if size > inner.max_bytes {
            inner.stats.evictions = inner.stats.evictions.saturating_add(1);
            return smallvec![buffer];
        }
        // Guard against double-recycle on cloneable `WgpuBuffer` handles so
        // the same GPU allocation can never be handed out twice and alias.
        if inner
            .buckets
            .get(class_index)
            .is_some_and(|bucket| bucket.iter().any(|existing| existing == &buffer))
        {
            return SmallVec::new();
        }
        let mut evicted = SmallVec::new();
        while inner.stats.pooled_bytes.saturating_add(size) > inner.max_bytes {
            let Some(victim) = inner.pop_largest() else {
                break;
            };
            inner.stats.pooled_bytes = inner.stats.pooled_bytes.saturating_sub(victim.size());
            inner.stats.evictions = inner.stats.evictions.saturating_add(1);
            evicted.push(victim);
        }
        if inner.buckets.len() <= class_index {
            inner.buckets.resize_with(class_index + 1, Vec::new);
        }
        inner.buckets[class_index].push(buffer);
        inner.set_occupied(class_index);
        inner.stats.pooled_bytes = inner.stats.pooled_bytes.saturating_add(size);
        if inner.stats.pooled_bytes > inner.stats.peak_bytes {
            inner.stats.peak_bytes = inner.stats.pooled_bytes;
        }
        evicted
    }

    /// Snapshot current pool telemetry counters.
    #[must_use]
    pub(crate) fn stats(&self) -> StoragePoolStats {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.stats
    }

    /// Drop every idle buffer currently retained in the pool.
    pub(crate) fn drain(&self) {
        let drained = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut drained = Vec::new();
            let mut mask = inner.occupied_mask;
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(bucket) = inner.buckets.get_mut(idx) {
                    drained.append(bucket);
                }
            }
            if inner.buckets.len() > 128 {
                for bucket in &mut inner.buckets[128..] {
                    drained.append(bucket);
                }
            }
            inner.occupied_mask = 0;
            if !drained.is_empty() {
                inner.stats.evictions = inner
                    .stats
                    .evictions
                    .saturating_add(u64::try_from(drained.len()).unwrap_or(u64::MAX));
            }
            inner.stats.pooled_bytes = 0;
            drained
        };
        drop(drained);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_are_16b_aligned_monotonic_and_bounded_waste() {
        assert_eq!(size_class_bytes(0), None);
        assert_eq!(size_class_bytes(1), Some((0, 64)));
        assert_eq!(size_class_bytes(64), Some((0, 64)));
        assert_eq!(size_class_bytes(65), Some((1, 80)));
        assert_eq!(size_class_bytes(80), Some((1, 80)));
        assert_eq!(size_class_bytes(81), Some((2, 96)));
        assert_eq!(size_class_bytes(97), Some((3, 112)));
        assert_eq!(size_class_bytes(113), Some((4, 128)));
        assert_eq!(size_class_bytes(129), Some((5, 160)));
        assert_eq!(size_class_bytes(160), Some((5, 160)));
        assert_eq!(size_class_bytes(256), Some((8, 256)));
        assert_eq!(size_class_bytes(257), Some((9, 320)));

        let mut prev_bytes = 0;
        let mut prev_idx = 0;
        for b in [
            1_u64,
            4,
            16,
            63,
            64,
            65,
            79,
            80,
            127,
            128,
            129,
            1023,
            1024,
            1025,
            1 << 20,
            (1 << 20) + 1,
            (1 << 30) + 7,
        ] {
            let (idx, class_bytes) = size_class_bytes(b).expect("non-zero class");
            assert!(class_bytes >= b);
            assert_eq!(class_bytes % 16, 0);
            assert!(idx >= prev_idx);
            assert!(class_bytes >= prev_bytes);
            if b >= MIN_SLAB_BYTES {
                // 4 sub-bins per octave => max overhead strictly < 25%.
                assert!(
                    class_bytes * 4 < b * 5,
                    "overhead too high for {b}: {class_bytes}"
                );
            }
            prev_idx = idx;
            prev_bytes = class_bytes;
        }
    }

    #[test]
    fn occupied_mask_tracks_largest_occupied_bucket() {
        let mut inner = StorageSlabPoolInner {
            max_bytes: 1024,
            buckets: Vec::new(),
            occupied_mask: 0,
            stats: StoragePoolStats::default(),
        };
        assert_eq!(inner.occupied_mask, 0);
        inner.set_occupied(3);
        inner.set_occupied(42);
        inner.set_occupied(127);
        assert_eq!(127 - inner.occupied_mask.leading_zeros() as usize, 127);
        inner.clear_occupied(127);
        assert_eq!(127 - inner.occupied_mask.leading_zeros() as usize, 42);
        inner.clear_occupied(42);
        assert_eq!(127 - inner.occupied_mask.leading_zeros() as usize, 3);
        inner.clear_occupied(3);
        assert_eq!(inner.occupied_mask, 0);
    }
}
