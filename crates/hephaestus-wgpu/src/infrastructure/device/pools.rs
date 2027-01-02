//! Staging and uniform transient pools.

use super::WgpuDevice;
use super::batch::{ARENA_CAPACITY_BYTES, ARENA_POOL_MAX_BUFFERS};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::pool::{BufferOrigin, PooledBuffer};
use crate::infrastructure::storage_pool::{StoragePoolStats, size_class_bytes};
use core::marker::PhantomData;
use eunomia::Pod;
use hephaestus_core::{HephaestusError, Result, validate_buffer_size};
use std::sync::Arc;

const STORAGE_USAGES: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::INDIRECT);

impl WgpuDevice {
    /// Retrieve a staging buffer of size >= size from the bounded pool, or
    /// create a new one. The size is automatically aligned to
    /// `wgpu::MAP_ALIGNMENT` (8 bytes).
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AllocationFailed`] when `size` cannot be aligned
    /// without overflowing `u64`, exceeds the enabled device buffer limit, or
    /// allocation fails. [`HephaestusError::DispatchFailed`] preserves scoped
    /// WGPU validation and internal errors.
    pub(crate) fn get_staging_buffer(&self, size: u64) -> Result<PooledBuffer> {
        let staging_size = Self::aligned_size(size, wgpu::MAP_ALIGNMENT)?;
        self.maybe_decay_staging();
        Ok(PooledBuffer::new(
            if let Some(buffer) = self.staging_pool.take_at_least(staging_size) {
                self.staging_accounting.record_hit(buffer.0.size());
                buffer.0
            } else {
                self.staging_accounting.record_miss();
                self.allocate_buffer(&wgpu::BufferDescriptor {
                    label: Some("hephaestus-recycled-staging"),
                    size: staging_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })?
            },
            BufferOrigin::Staging {
                pool: Arc::clone(&self.staging_pool),
                accounting: Arc::clone(&self.staging_accounting),
            },
        ))
    }

    /// Release parked staging retention when no staging transfer has happened
    /// for [`super::retention::STAGING_POOL_IDLE_DECAY`]. Runs on the staging acquire path so
    /// decay needs no timer infrastructure; when warm it costs one clock read
    /// and two relaxed loads.
    fn maybe_decay_staging(&self) {
        if let Some(snapshot) = self.staging_accounting.try_claim_idle_decay() {
            self.staging_pool.clear();
            self.staging_accounting.clear_retained_up_to(snapshot);
        }
    }

    /// Retrieve a uniform buffer of size ≥ `size` from the pool, or create
    /// one. Retention is bounded by count and bytes. Contents are written
    /// with `queue.write_buffer`, which is ordered on the queue timeline
    /// relative to submissions, so a recycled uniform can be rewritten for
    /// the next dispatch without racing in-flight work on the same queue.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AllocationFailed`] when `size` cannot be aligned
    /// without overflowing `u64`, exceeds the enabled device buffer limit, or
    /// allocation fails. [`HephaestusError::DispatchFailed`] preserves scoped
    /// WGPU validation and internal errors.
    pub(crate) fn get_uniform_buffer(&self, size: u64) -> Result<PooledBuffer> {
        let uniform_size = Self::aligned_size(size, wgpu::COPY_BUFFER_ALIGNMENT)?;
        Ok(PooledBuffer::new(
            if let Some(buffer) = self.uniform_pool.take_at_least(uniform_size) {
                buffer.0
            } else {
                self.allocate_buffer(&wgpu::BufferDescriptor {
                    label: Some("hephaestus-recycled-uniform"),
                    size: uniform_size,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })?
            },
            BufferOrigin::Uniform {
                pool: Arc::clone(&self.uniform_pool),
            },
        ))
    }

    /// Drop transient staging and uniform buffers retained for reuse.
    ///
    /// The bounded pools avoid repeated staging and uniform allocations on hot
    /// paths. Bindings and short-lived host integrations can call this at an
    /// ownership boundary to release cached allocations before the host runtime
    /// tears down GPU state. The small fixed readback-completion slots remain
    /// device-owned because pending WGPU callbacks can still reference them.
    ///
    /// Transient allocations are provider-owned. Custom interop allocations
    /// created through [`Self::device`] remain caller-owned and cannot be
    /// inserted into these pools.
    ///
    /// ```compile_fail
    /// use hephaestus_wgpu::WgpuDevice;
    /// let owner = WgpuDevice::try_default("owner").unwrap();
    /// let donor = WgpuDevice::try_default("donor").unwrap();
    /// let foreign = donor.get_staging_buffer(8).unwrap();
    /// owner.recycle_staging_buffer(foreign);
    /// ```
    ///
    /// ```compile_fail
    /// use hephaestus_wgpu::WgpuDevice;
    /// let owner = WgpuDevice::try_default("owner").unwrap();
    /// let donor = WgpuDevice::try_default("donor").unwrap();
    /// let foreign = donor.get_uniform_buffer(4).unwrap();
    /// owner.recycle_uniform_buffer(foreign);
    /// ```
    #[inline]
    pub fn clear_transient_pools(&self) {
        // Release cached bind groups before dropping pooled uniform/arena buffers
        // so secondary references do not keep evicted allocations alive.
        self.bind_group_cache.clear();
        let staging_snapshot = self.staging_accounting.retained_bytes_snapshot();
        self.staging_pool.clear();
        self.uniform_pool.clear();
        self.clear_uniform_arena_pool();
        self.clear_scratch_pool();
        // Subtract only the pre-clear snapshot so buffers recycled while
        // clearing remain accounted for.
        self.staging_accounting
            .clear_retained_up_to(staging_snapshot);
    }

    pub(super) fn clear_staging_pool(&self) {
        let staging_snapshot = self.staging_accounting.retained_bytes_snapshot();
        self.staging_pool.clear();
        self.staging_accounting
            .clear_retained_up_to(staging_snapshot);
    }

    /// Allocate an uninitialized storage buffer backed by the 16-byte-aligned
    /// size-class slab pool.
    ///
    /// The returned [`WgpuBuffer<T>`] always reports the exact requested
    /// logical length `buf.len() == len`, while its underlying `wgpu::Buffer`
    /// may be rounded up to a size-class slab `buf.raw().size() >= padded_size(len)`.
    /// Contents are **not** guaranteed to be zeroed when served from a recycled
    /// slab; overwrite every element before reading or call
    /// [`Self::clear_buffer_zero`].
    ///
    /// # Errors
    ///
    /// Returns [`hephaestus_core::HephaestusError::AllocationFailed`] if `len` overflows byte
    /// size, exceeds `max_buffer_size`, or GPU allocation fails even after
    /// draining idle storage and staging pools.
    pub fn allocate_uninitialized_slab<T: Pod>(&self, len: usize) -> Result<WgpuBuffer<T>> {
        validate_buffer_size::<T>(len)?;
        let padded_bytes = self.storage_size::<T>(len)?;
        let max_buf = self.cached_limits().max_buffer_size;
        let buffer = match size_class_bytes(padded_bytes) {
            Some((class_index, slab_bytes)) if slab_bytes <= max_buf => {
                if let Some(reused) = self.storage_pool.take(class_index) {
                    reused
                } else {
                    self.allocate_buffer(&wgpu::BufferDescriptor {
                        label: Some("hephaestus-storage-slab"),
                        size: slab_bytes,
                        usage: STORAGE_USAGES,
                        mapped_at_creation: false,
                    })?
                }
            }
            _ => self.allocate_storage("hephaestus-storage", padded_bytes, None)?,
        };
        Ok(WgpuBuffer {
            buffer,
            len,
            tier: themis::MemoryTier::Device,
            owner: self.pipeline_cache.clone(),
            marker: PhantomData,
        })
    }

    /// Return a uniquely owned storage buffer to the device's size-class slab
    /// pool for reuse.
    ///
    /// Foreign buffers, buffers with non-standard usage flags, and buffers
    /// whose physical size does not match an exact size class are dropped
    /// immediately rather than pooled.
    ///
    /// # Aliasing Safety
    ///
    /// Only call this once no other clone of `buffer` will be read or written,
    /// and no other owner retains or has queued future mutations on it;
    /// `WgpuBuffer::clone` shares the underlying GPU handle. Duplicate recycles
    /// of a handle already sitting in the pool are ignored rather than
    /// double-inserted.
    pub fn recycle_storage_buffer<T: Pod>(&self, buffer: WgpuBuffer<T>) {
        if !buffer.belongs_to(&self.pipeline_cache) || buffer.buffer.usage() != STORAGE_USAGES {
            return;
        }
        let evicted = self.storage_pool.recycle(buffer.buffer);
        if !evicted.is_empty() {
            self.bind_group_cache.evict_buffers(&evicted);
            drop(evicted);
        }
    }

    /// Snapshot current telemetry counters for the size-class storage slab pool.
    #[must_use]
    #[inline]
    pub fn storage_pool_stats(&self) -> StoragePoolStats {
        self.storage_pool.stats()
    }

    /// Drop every idle buffer currently retained in the size-class storage slab pool
    /// and batch scratch pool, and clear cached dynamic-offset bind groups that may
    /// reference drained allocations.
    #[inline]
    pub fn drain_storage_pool(&self) {
        self.bind_group_cache.clear();
        self.storage_pool.drain();
        self.clear_scratch_pool();
    }

    pub(super) fn acquire_uniform_arena_buffer(&self) -> Result<wgpu::Buffer> {
        let pooled = {
            let mut pool = self
                .uniform_arena_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pool.pop()
        };
        if let Some(buffer) = pooled {
            return Ok(buffer);
        }
        let size =
            u64::try_from(ARENA_CAPACITY_BYTES).map_err(|_| HephaestusError::AllocationFailed {
                message: "uniform arena capacity overflows u64".to_owned(),
            })?;
        self.allocate_buffer(&wgpu::BufferDescriptor {
            label: Some("hephaestus-batch-uniform-arena"),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub(super) fn recycle_uniform_arena_buffer(&self, buffer: wgpu::Buffer) {
        let mut pool = self
            .uniform_arena_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pool.len() < ARENA_POOL_MAX_BUFFERS {
            pool.push(buffer);
        } else {
            drop(pool);
            // Evict cached bind groups referencing the discarded arena buffer
            // so strong buffer clones do not pin it alive in VRAM.
            self.bind_group_cache.evict_buffer_refs(&[&buffer]);
            drop(buffer);
        }
    }
}
