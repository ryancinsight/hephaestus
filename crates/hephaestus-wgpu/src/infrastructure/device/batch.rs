//! Thread-safe deferred command-encoder batching for [`WgpuDevice`].
//!
//! While one or more [`BatchGuard`] scopes are active on a device (or any
//! clone sharing its queue), compute passes routed through
//! `WgpuDevice::submit_or_batch` accumulate into a single
//! `wgpu::CommandEncoder` and submit together when the outermost guard ends,
//! when the batch hits `BATCH_AUTO_FLUSH_OPS`, when the batched uniform arena
//! overflows `ARENA_CAPACITY_BYTES`, or whenever a host-visible barrier
//! (`download`, `write_buffer`, `synchronize`, raw status reset, or
//! `WgpuCommandStream::submit_indexed`) calls [`WgpuDevice::flush_batch`].
//!
//! Transient per-dispatch uniform payloads staged through
//! [`WgpuDevice::stage_uniform`] (or [`WgpuDevice::stage_uniform_pair`]) inside
//! an active batch are appended into a single host staging vector and uploaded
//! into one pooled `UNIFORM | COPY_DST` arena buffer via a single
//! `queue.write_buffer()` immediately before `queue.submit()`. This avoids
//! saturating `wgpu-core`'s per-write staging buffer and blit-overlap tracking.
//!
//! Pooled uniform buffers bound by recorded passes are retained inside the
//! batch and dropped strictly *after* `queue.submit()` returns, preventing
//! later ops in the same batch from recycling and overwriting uniform bytes
//! before the encoder is submitted. The batch mutex is never held across
//! `queue.write_buffer()` or `queue.submit()`.

use super::WgpuDevice;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::pool::PooledBuffer;
use eunomia::Pod;
use hephaestus_core::{HephaestusError, Result};
use smallvec::SmallVec;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Capacity in bytes of each pooled batch uniform arena buffer (512 KiB =
/// 2,048 aligned 256-byte slots).
pub(crate) const ARENA_CAPACITY_BYTES: usize = 512 * 1024;

/// Maximum number of idle uniform arena buffers retained per device.
pub(super) const ARENA_POOL_MAX_BUFFERS: usize = 4;

/// Maximum number of idle batch scratch storage buffers retained per device.
pub(super) const SCRATCH_POOL_MAX_BUFFERS: usize = 4;

/// Minimum rounded size for a batch-owned reusable scratch storage buffer (64 KiB).
const SCRATCH_MIN_BYTES: u64 = 64 * 1024;

const SCRATCH_USAGES: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::INDIRECT);

/// Initial heap reservation for the per-batch uniform staging vector (64 KiB).
const ARENA_STAGING_INITIAL_CAPACITY: usize = 64 * 1024;

/// Maximum recorded ops before an open batch automatically flushes.
pub(super) const BATCH_AUTO_FLUSH_OPS: usize = 2048;

/// Reference-counted lease keeping a pooled buffer out of its recycle pool until
/// every holder drops, and ordering cross-thread readers strictly after its
/// host-to-device upload finishes.
#[derive(Debug)]
pub(crate) struct PoolLease<B> {
    buffer: Option<B>,
    pool: Arc<Mutex<Vec<B>>>,
    max_buffers: usize,
    uploaded: AtomicBool,
    upload_gate: (Mutex<bool>, Condvar),
}

struct UploadGuard<'a, B>(&'a PoolLease<B>);

impl<B> Drop for UploadGuard<'_, B> {
    fn drop(&mut self) {
        self.0.mark_uploaded();
    }
}

impl<B> PoolLease<B> {
    fn new(buffer: B, pool: Arc<Mutex<Vec<B>>>, max_buffers: usize) -> Arc<Self> {
        Arc::new(Self {
            buffer: Some(buffer),
            pool,
            max_buffers,
            uploaded: AtomicBool::new(false),
            upload_gate: (Mutex::new(false), Condvar::new()),
        })
    }

    #[inline]
    fn buffer(&self) -> &B {
        self.buffer
            .as_ref()
            .expect("PoolLease buffer stays present until Drop")
    }

    #[inline]
    fn is_uploaded(&self) -> bool {
        self.uploaded.load(Ordering::Acquire)
    }

    fn mark_uploaded(&self) {
        if self.uploaded.swap(true, Ordering::Release) {
            return;
        }
        let mut done = self
            .upload_gate
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *done = true;
        self.upload_gate.1.notify_all();
    }

    fn wait_uploaded(&self) {
        if self.is_uploaded() {
            return;
        }
        let mut done = self
            .upload_gate
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*done {
            done = self
                .upload_gate
                .1
                .wait(done)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn begin_upload(&self) -> UploadGuard<'_, B> {
        UploadGuard(self)
    }
}

impl<B> Drop for PoolLease<B> {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut pool = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if pool.len() < self.max_buffers {
                pool.push(buffer);
            } else {
                drop(pool);
                drop(buffer);
            }
        }
    }
}

pub(crate) type ArenaLease = PoolLease<wgpu::Buffer>;

/// Pooled uniform buffer kept alive until strictly after `queue.submit()`
/// returns.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "inner pooled buffers are retained solely for Drop ordering after queue.submit()"
)]
pub(crate) enum RetainedUniform {
    Owned(PooledBuffer),
    Shared(Arc<PooledBuffer>),
    Arena(Arc<ArenaLease>),
}

/// Uniform buffer binding returned by [`WgpuDevice::stage_uniform`].
///
/// Outside a batch (or when a payload exceeds [`ARENA_CAPACITY_BYTES`]) this
/// owns a recycled [`PooledBuffer`] written via `queue.write_buffer`. Inside a
/// batch it slices into the batch's shared uniform arena buffer, which is
/// uploaded in one `queue.write_buffer` on batch flush.
#[derive(Debug)]
pub(crate) enum UniformBinding {
    Pooled {
        buffer: PooledBuffer,
        size: NonZeroU64,
    },
    Arena {
        lease: Arc<ArenaLease>,
        offset: u64,
        size: NonZeroU64,
    },
}

impl UniformBinding {
    /// Return the `wgpu::BindingResource` covering this uniform payload.
    #[inline]
    pub(crate) fn as_binding(&self) -> wgpu::BindingResource<'_> {
        match self {
            Self::Pooled { buffer, size } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: Some(*size),
            }),
            Self::Arena {
                lease,
                offset,
                size,
            } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: lease.buffer(),
                offset: *offset,
                size: Some(*size),
            }),
        }
    }

    /// Return `(buffer, binding_size, dynamic_offset, cacheable)` for explicit
    /// dynamic-uniform `BindGroupLayout`s.
    ///
    /// Arena slices are cacheable because the underlying arena buffer stays
    /// stable across dispatches while only the dynamic offset advances.
    /// Unbatched pooled buffers bypass the cache and bind at dynamic offset `0`
    /// with the exact padded payload size (so a larger recycled uniform buffer
    /// never exceeds `max_uniform_buffer_binding_size`).
    #[inline]
    pub(crate) fn dynamic_binding(&self) -> (&wgpu::Buffer, Option<NonZeroU64>, u32, bool) {
        match self {
            Self::Pooled { buffer, size } => (buffer, Some(*size), 0, false),
            Self::Arena {
                lease,
                offset,
                size,
            } => (
                lease.buffer(),
                Some(*size),
                u32::try_from(*offset).expect("arena <= 512 KiB fits u32"),
                true,
            ),
        }
    }

    /// Extract the retention guard required until strictly after
    /// `queue.submit()` returns. Arena leases keep the underlying arena buffer
    /// out of the pool and let submission order detached cross-thread submits
    /// after the arena upload.
    #[inline]
    pub(crate) fn into_retained(self) -> Option<RetainedUniform> {
        match self {
            Self::Pooled { buffer, .. } => Some(RetainedUniform::Owned(buffer)),
            Self::Arena { lease, .. } => Some(RetainedUniform::Arena(lease)),
        }
    }
}

struct BatchFlushPayload {
    encoder: wgpu::CommandEncoder,
    uniforms: Vec<RetainedUniform>,
    arena_buf: Option<Arc<ArenaLease>>,
    scratch_buf: Option<wgpu::Buffer>,
    retired_scratch: Vec<wgpu::Buffer>,
    staging: mnemosyne_arena::AlignedVec<u8>,
}

struct StagedUniformGroup<const N: usize> {
    buffer: Arc<ArenaLease>,
    slices: [(u64, NonZeroU64); N],
}

#[derive(Debug, Default)]
pub(super) struct BatchInner {
    depth: usize,
    // Declared before `encoder` so Drop always ends the active compute pass
    // before the owning command encoder is dropped.
    compute_pass: Option<wgpu::ComputePass<'static>>,
    encoder: Option<wgpu::CommandEncoder>,
    op_count: usize,
    uniforms: Vec<RetainedUniform>,
    uniform_arena_buf: Option<Arc<ArenaLease>>,
    batch_scratch: Option<wgpu::Buffer>,
    retired_scratch: Vec<wgpu::Buffer>,
    uniform_staging: mnemosyne_arena::AlignedVec<u8>,
    uniform_staging_spare: mnemosyne_arena::AlignedVec<u8>,
}

#[inline]
fn checked_round_up(value: usize, align: usize) -> Option<usize> {
    if align.is_power_of_two() {
        let mask = align - 1;
        value.checked_add(mask).map(|v| v & !mask)
    } else {
        let rem = value % align;
        if rem == 0 {
            Some(value)
        } else {
            value.checked_add(align - rem)
        }
    }
}

#[inline]
fn uniform_aligned_len(len: usize) -> Option<usize> {
    let align = usize::try_from(wgpu::COPY_BUFFER_ALIGNMENT).ok()?;
    checked_round_up(len.max(align), align)
}

#[inline]
fn nonzero_uniform_size(padded_len: usize) -> Result<NonZeroU64> {
    let bytes = u64::try_from(padded_len).map_err(|_| HephaestusError::AllocationFailed {
        message: "uniform binding size overflows u64".to_owned(),
    })?;
    NonZeroU64::new(bytes).ok_or_else(|| HephaestusError::AllocationFailed {
        message: "uniform binding size must be nonzero".to_owned(),
    })
}

/// Shared deferred command-encoder batching state for a [`WgpuDevice`].
#[derive(Debug, Default)]
pub(super) struct BatchState {
    /// Mirror of `inner.depth`, updated under `inner` with `Release` so
    /// unbatched dispatches can skip locking `inner` via an `Acquire` load.
    pub(super) active_depth: AtomicUsize,
    /// Mirror of `inner.encoder.is_some()`, updated under `inner` with
    /// `Release` so `flush_batch()` can return lock-free when idle.
    pub(super) has_encoder: AtomicBool,
    pub(super) inner: Mutex<BatchInner>,
}

/// Scoped guard keeping a deferred command-encoder batch open on a [`WgpuDevice`].
///
/// Nesting is supported: only closing the outermost guard flushes the
/// accumulated command encoder. Call [`Self::finish`] to observe any flush
/// error; dropping the guard also ends the batch scope and flushes if it was
/// outermost.
#[must_use = "batch guard closes the batch scope when dropped"]
pub struct BatchGuard<'a> {
    device: &'a WgpuDevice,
    closed: bool,
}

impl BatchGuard<'_> {
    /// End this batch scope, flushing the accumulated encoder if this was the
    /// outermost active guard.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by the flush.
    pub fn finish(mut self) -> Result<()> {
        self.closed = true;
        self.device.end_batch()
    }
}

impl Drop for BatchGuard<'_> {
    fn drop(&mut self) {
        if !self.closed {
            let _result = self.device.end_batch();
        }
    }
}

impl WgpuDevice {
    /// Open a deferred command-encoder batching scope on this device.
    ///
    /// Dispatches routed through internal batching while the guard is alive
    /// share a single `wgpu::CommandEncoder` and submit together when the
    /// outermost guard ends (or on auto-flush / explicit flush / readback /
    /// host write barriers).
    #[inline]
    pub fn begin_batch(&self) -> BatchGuard<'_> {
        let mut state = self
            .batch_state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.depth = state.depth.saturating_add(1);
        self.batch_state
            .active_depth
            .store(state.depth, Ordering::Release);
        BatchGuard {
            device: self,
            closed: false,
        }
    }

    /// Flush any pending deferred command-encoder batch without closing active
    /// [`BatchGuard`] scopes.
    ///
    /// Safe and cheap when no batch is open or no commands are buffered.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported when flushing
    /// the accumulated encoder.
    pub fn flush_batch(&self) -> Result<()> {
        if !self.batch_state.has_encoder.load(Ordering::Acquire) {
            return Ok(());
        }
        let payload = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.take_flush_payload(&mut state)
        };
        if let Some(payload) = payload {
            self.submit_flush_payload("hephaestus-batch-flush", payload)?;
        }
        Ok(())
    }

    /// Execute `f` inside a deferred command-encoder batching scope and flush
    /// when `f` completes (if this is the outermost batch scope).
    ///
    /// # Errors
    ///
    /// Returns the error produced by `f`, or the flush error if `f` succeeded
    /// and flushing the outermost batch failed.
    pub fn with_batch<R>(&self, f: impl FnOnce(&Self) -> Result<R>) -> Result<R> {
        let guard = self.begin_batch();
        let result = f(self);
        let end_result = guard.finish();
        let value = result?;
        end_result?;
        Ok(value)
    }

    /// Stage a transient uniform payload for immediate consumption by the next
    /// dispatch on this device.
    ///
    /// Outside a batch (or when the payload exceeds [`ARENA_CAPACITY_BYTES`]),
    /// this falls back to a pooled uniform buffer written immediately via
    /// `queue.write_buffer`. Inside a batch, the bytes are copied into the
    /// batch's staging buffer and uploaded with a single `queue.write_buffer`
    /// on flush; if the arena lacks room, the current batch is auto-flushed
    /// first and the payload is staged at offset 0 of a fresh arena slot.
    ///
    /// Keep calls immediately adjacent to the corresponding
    /// `submit_pass_or_batch_retained` / `submit_or_batch_retained` call so an
    /// intervening flush cannot separate the staged binding from its dispatch.
    ///
    /// # Errors
    ///
    /// Returns any allocation, alignment, validation, or auto-flush error.
    pub(crate) fn stage_uniform(&self, bytes: &[u8]) -> Result<UniformBinding> {
        match self.stage_uniform_group([bytes])? {
            Some(StagedUniformGroup {
                buffer,
                slices: [(offset, size)],
            }) => Ok(UniformBinding::Arena {
                lease: buffer,
                offset,
                size,
            }),
            None => self.upload_pooled_uniform(bytes),
        }
    }

    /// Stage two transient uniform payloads that must be bound by the same
    /// dispatch.
    ///
    /// Inside a batch, both payloads are guaranteed to reside in the same
    /// arena buffer and are never split across an arena-overflow auto-flush.
    ///
    /// # Errors
    ///
    /// Returns any allocation, alignment, validation, or auto-flush error.
    pub(crate) fn stage_uniform_pair(
        &self,
        first: &[u8],
        second: &[u8],
    ) -> Result<(UniformBinding, UniformBinding)> {
        match self.stage_uniform_group([first, second])? {
            Some(StagedUniformGroup {
                buffer,
                slices: [(offset_a, size_a), (offset_b, size_b)],
            }) => Ok((
                UniformBinding::Arena {
                    lease: buffer.clone(),
                    offset: offset_a,
                    size: size_a,
                },
                UniformBinding::Arena {
                    lease: buffer,
                    offset: offset_b,
                    size: size_b,
                },
            )),
            None => Ok((
                self.upload_pooled_uniform(first)?,
                self.upload_pooled_uniform(second)?,
            )),
        }
    }

    /// Drop all idle uniform arena buffers retained for reuse.
    pub(super) fn clear_uniform_arena_pool(&self) {
        let drained = {
            let mut pool = self
                .uniform_arena_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *pool)
        };
        drop(drained);
    }

    /// Drop all idle batch scratch buffers retained for reuse.
    pub(super) fn clear_scratch_pool(&self) {
        let drained = {
            let mut pool = self
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *pool)
        };
        drop(drained);
    }

    /// Acquire a reusable storage scratch buffer of at least `min_bytes`.
    ///
    /// Inside an active batch scope, returns the batch's stable scratch buffer
    /// (grown to a power-of-two size starting at 64 KiB and capped at
    /// `min(max_storage_buffer_binding_size, max_buffer_size)`) along with
    /// `cacheable = true` so callers may cache dynamic bind groups referencing
    /// it. Resizing mid-batch moves the previous buffer into `retired_scratch`
    /// so it stays alive until strictly after `queue.submit()` returns.
    ///
    /// Outside a batch scope, allocates an unpooled ephemeral buffer and
    /// returns `cacheable = false` so `BindGroupCache` is bypassed.
    ///
    /// # Safety Contract (Intra-Batch Aliasing)
    ///
    /// Sequential dispatches in the same batch share the returned buffer in
    /// queue submission order. Callers must consume scratch contents before
    /// returning so no two live operations overlap on the same scratch buffer.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `min_bytes`
    /// exceeds the device's storage binding or buffer size limit, or any
    /// allocation error returned by WGPU.
    pub(crate) fn acquire_batch_scratch(&self, min_bytes: u64) -> Result<(wgpu::Buffer, bool)> {
        let limits = self.cached_limits();
        let max_scratch = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if min_bytes > max_scratch {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "batch scratch request ({min_bytes} bytes) exceeds device storage limit ({max_scratch} bytes)"
                ),
            });
        }
        if self.batch_state.active_depth.load(Ordering::Acquire) == 0 {
            let unbatched_bytes = Self::aligned_size(min_bytes.max(16), 4)?.min(max_scratch);
            let buf = self.allocate_buffer(&wgpu::BufferDescriptor {
                label: Some("hephaestus-ephemeral-scratch"),
                size: unbatched_bytes.max(min_bytes),
                usage: SCRATCH_USAGES,
                mapped_at_creation: false,
            })?;
            return Ok((buf, false));
        }
        let rounded = min_bytes
            .max(SCRATCH_MIN_BYTES)
            .checked_next_power_of_two()
            .map_or(max_scratch, |sz| sz.min(max_scratch));
        let target_bytes = if rounded >= min_bytes {
            rounded
        } else {
            min_bytes
        };

        let needs_alloc = {
            let state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.depth == 0 {
                None
            } else if let Some(buf) = state.batch_scratch.as_ref()
                && buf.size() >= min_bytes
                && buf.size() <= max_scratch
            {
                return Ok((buf.clone(), true));
            } else {
                Some(target_bytes)
            }
        };

        let Some(alloc_bytes) = needs_alloc else {
            let unbatched_bytes = Self::aligned_size(min_bytes.max(16), 4)?.min(max_scratch);
            let buf = self.allocate_buffer(&wgpu::BufferDescriptor {
                label: Some("hephaestus-ephemeral-scratch"),
                size: unbatched_bytes.max(min_bytes),
                usage: SCRATCH_USAGES,
                mapped_at_creation: false,
            })?;
            return Ok((buf, false));
        };

        let fresh = self.acquire_scratch_buffer(alloc_bytes)?;
        let (result, recycle_extra) = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.depth == 0 {
                ((fresh, false), None)
            } else if let Some(existing) = state.batch_scratch.as_ref()
                && existing.size() >= min_bytes
                && existing.size() <= max_scratch
            {
                ((existing.clone(), true), Some(fresh))
            } else {
                if let Some(old) = state.batch_scratch.replace(fresh.clone()) {
                    state.retired_scratch.push(old);
                }
                ((fresh, true), None)
            }
        };
        if let Some(extra) = recycle_extra {
            self.recycle_scratch_buffer(extra);
        }
        Ok(result)
    }

    fn acquire_scratch_buffer(&self, bytes: u64) -> Result<wgpu::Buffer> {
        let pooled = {
            let mut pool = self
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let best_idx = pool
                .iter()
                .enumerate()
                .filter(|(_, b)| b.size() >= bytes)
                .min_by_key(|(_, b)| b.size())
                .map(|(idx, _)| idx);
            best_idx.map(|idx| pool.swap_remove(idx))
        };
        if let Some(buffer) = pooled {
            return Ok(buffer);
        }
        self.allocate_buffer(&wgpu::BufferDescriptor {
            label: Some("hephaestus-batch-scratch"),
            size: bytes,
            usage: SCRATCH_USAGES,
            mapped_at_creation: false,
        })
    }

    fn recycle_scratch_buffer(&self, buffer: wgpu::Buffer) {
        let evicted = {
            let mut pool = self
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if pool.len() < SCRATCH_POOL_MAX_BUFFERS {
                pool.push(buffer);
                None
            } else if let Some((min_idx, _)) = pool.iter().enumerate().min_by_key(|(_, b)| b.size())
                && buffer.size() > pool[min_idx].size()
            {
                Some(std::mem::replace(&mut pool[min_idx], buffer))
            } else {
                Some(buffer)
            }
        };
        if let Some(discarded) = evicted {
            // Evict only cached bind groups referencing the discarded scratch
            // buffer instead of flushing the entire cache.
            self.bind_group_cache.evict_buffer_refs(&[&discarded]);
            drop(discarded);
        }
    }

    fn acquire_uniform_arena_buffer(&self) -> Result<wgpu::Buffer> {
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

    fn recycle_uniform_arena_buffer(&self, buffer: wgpu::Buffer) {
        let mut pool = self
            .uniform_arena_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if pool.len() < ARENA_POOL_MAX_BUFFERS {
            pool.push(buffer);
        } else {
            drop(pool);
            drop(buffer);
        }
    }

    fn recycle_uniform_staging(&self, staging: mnemosyne_arena::AlignedVec<u8>) {
        if staging.capacity() == 0 {
            return;
        }
        let mut state = self
            .batch_state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.uniform_staging.capacity() == 0 && state.uniform_staging.is_empty() {
            state.uniform_staging = staging;
        } else if state.uniform_staging_spare.capacity() < staging.capacity() {
            state.uniform_staging_spare = staging;
        }
    }

    fn upload_pooled_uniform(&self, bytes: &[u8]) -> Result<UniformBinding> {
        let padded_len =
            uniform_aligned_len(bytes.len()).ok_or_else(|| HephaestusError::AllocationFailed {
                message: "uniform payload size overflows alignment".to_owned(),
            })?;
        let size = nonzero_uniform_size(padded_len)?;
        let padded_u64 = size.get();
        let buffer = self.get_uniform_buffer(padded_u64)?;
        if bytes.len() == padded_len {
            self.queue.write_buffer(&buffer, 0, bytes);
        } else if padded_len <= 256 {
            let mut padded = [0u8; 256];
            padded[..bytes.len()].copy_from_slice(bytes);
            self.queue.write_buffer(&buffer, 0, &padded[..padded_len]);
        } else {
            Self::with_padded_host_bytes(bytes, |padded| {
                self.queue.write_buffer(&buffer, 0, padded);
                Ok(())
            })?;
        }
        Ok(UniformBinding::Pooled { buffer, size })
    }

    fn uniform_offset_alignment(&self) -> usize {
        self.uniform_offset_alignment
    }

    fn stage_uniform_group<const N: usize>(
        &self,
        slices: [&[u8]; N],
    ) -> Result<Option<StagedUniformGroup<N>>> {
        if self.batch_state.active_depth.load(Ordering::Acquire) == 0 {
            return Ok(None);
        }
        let mut padded = [0_usize; N];
        let mut sizes = [NonZeroU64::MIN; N];
        for i in 0..N {
            let Some(len) = uniform_aligned_len(slices[i].len()) else {
                return Ok(None);
            };
            padded[i] = len;
            sizes[i] = nonzero_uniform_size(len)?;
        }
        let align = self.uniform_offset_alignment();
        let group_bytes = padded.iter().try_fold(0_usize, |acc, &len| {
            checked_round_up(acc, align)?.checked_add(len)
        });
        if group_bytes.is_none_or(|total| total > ARENA_CAPACITY_BYTES) {
            return Ok(None);
        }

        let mut spare_arena: Option<wgpu::Buffer> = None;
        loop {
            enum Step<const M: usize> {
                Staged(Arc<ArenaLease>, [usize; M]),
                Unbatched,
                NeedArena,
                Flush {
                    payload: Option<BatchFlushPayload>,
                    orphan_arena: Option<Arc<ArenaLease>>,
                    orphan_staging: mnemosyne_arena::AlignedVec<u8>,
                },
            }

            let step: Step<N> = {
                let mut state = self
                    .batch_state
                    .inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if state.depth == 0 {
                    Step::Unbatched
                } else {
                    let mut cursor = state.uniform_staging.len();
                    let mut offsets = [0_usize; N];
                    let mut overflow = false;
                    for i in 0..N {
                        let Some(offset) = checked_round_up(cursor, align) else {
                            overflow = true;
                            break;
                        };
                        let Some(end) = offset.checked_add(padded[i]) else {
                            overflow = true;
                            break;
                        };
                        if end > ARENA_CAPACITY_BYTES {
                            overflow = true;
                            break;
                        }
                        offsets[i] = offset;
                        cursor = end;
                    }
                    if overflow {
                        let payload = self.take_flush_payload(&mut state);
                        let (orphan_arena, orphan_staging) = if payload.is_none() {
                            (
                                state.uniform_arena_buf.take(),
                                std::mem::take(&mut state.uniform_staging),
                            )
                        } else {
                            (None, mnemosyne_arena::AlignedVec::default())
                        };
                        Step::Flush {
                            payload,
                            orphan_arena,
                            orphan_staging,
                        }
                    } else if state.uniform_arena_buf.is_none() && spare_arena.is_none() {
                        Step::NeedArena
                    } else {
                        if state.uniform_arena_buf.is_none()
                            && let Some(raw_arena) = spare_arena.take()
                        {
                            state.uniform_arena_buf = Some(PoolLease::new(
                                raw_arena,
                                Arc::clone(&self.uniform_arena_pool),
                                ARENA_POOL_MAX_BUFFERS,
                            ));
                        }
                        let Some(arena_buf) = state.uniform_arena_buf.clone() else {
                            continue;
                        };
                        if state.uniform_staging.capacity() == 0 {
                            state.uniform_staging = mnemosyne_arena::AlignedVec::with_capacity(
                                ARENA_STAGING_INITIAL_CAPACITY.max(cursor),
                            );
                        }
                        for i in 0..N {
                            state.uniform_staging.resize(offsets[i], 0);
                            state.uniform_staging.extend_from_slice(slices[i]);
                            let end = offsets[i] + padded[i];
                            if state.uniform_staging.len() < end {
                                state.uniform_staging.resize(end, 0);
                            }
                        }
                        Step::Staged(arena_buf, offsets)
                    }
                }
            };

            match step {
                Step::Staged(buffer, offsets) => {
                    if let Some(unused) = spare_arena.take() {
                        self.recycle_uniform_arena_buffer(unused);
                    }
                    let mut bindings = [(0_u64, NonZeroU64::MIN); N];
                    for i in 0..N {
                        let offset = u64::try_from(offsets[i]).map_err(|_| {
                            HephaestusError::AllocationFailed {
                                message: "uniform arena offset overflows u64".to_owned(),
                            }
                        })?;
                        bindings[i] = (offset, sizes[i]);
                    }
                    return Ok(Some(StagedUniformGroup {
                        buffer,
                        slices: bindings,
                    }));
                }
                Step::Unbatched => {
                    if let Some(unused) = spare_arena.take() {
                        self.recycle_uniform_arena_buffer(unused);
                    }
                    return Ok(None);
                }
                Step::NeedArena => {
                    spare_arena = Some(self.acquire_uniform_arena_buffer()?);
                }
                Step::Flush {
                    payload,
                    orphan_arena,
                    orphan_staging,
                } => {
                    if let Some(payload) = payload {
                        self.submit_flush_payload("hephaestus-batch-flush", payload)?;
                    } else {
                        self.finish_orphan_arena(orphan_arena, orphan_staging);
                    }
                }
            }
        }
    }

    fn finish_orphan_arena(
        &self,
        orphan_arena: Option<Arc<ArenaLease>>,
        mut orphan_staging: mnemosyne_arena::AlignedVec<u8>,
    ) {
        if let Some(lease) = orphan_arena {
            if !orphan_staging.is_empty() && Arc::strong_count(&lease) > 1 {
                // Another thread still holds a `UniformBinding::Arena` or
                // `RetainedUniform::Arena` referencing this detached buffer;
                // flush its staged bytes before releasing the upload gate.
                let upload_guard = lease.begin_upload();
                self.queue
                    .write_buffer(lease.buffer(), 0, orphan_staging.as_slice());
                drop(upload_guard);
            } else {
                lease.mark_uploaded();
            }
            drop(lease);
        }
        orphan_staging.clear();
        self.recycle_uniform_staging(orphan_staging);
    }

    fn take_flush_payload(&self, state: &mut BatchInner) -> Option<BatchFlushPayload> {
        if state.encoder.is_none() {
            // Re-sync `has_encoder` in case a prior batched `encode` closure
            // unwound after taking `state.encoder`.
            self.batch_state.has_encoder.store(false, Ordering::Release);
            return None;
        }
        drop(state.compute_pass.take());
        let encoder = state.encoder.take()?;
        self.batch_state.has_encoder.store(false, Ordering::Release);
        let uniforms = std::mem::take(&mut state.uniforms);
        let (arena_buf, staging) = if state.uniform_staging.is_empty() {
            // Keep an unused arena buffer attached to the batch if nothing was
            // written to it yet; `end_batch` recycles it when `depth == 0`.
            (None, mnemosyne_arena::AlignedVec::default())
        } else {
            let replacement = std::mem::take(&mut state.uniform_staging_spare);
            let staging = std::mem::replace(&mut state.uniform_staging, replacement);
            (state.uniform_arena_buf.take(), staging)
        };
        let scratch_buf = state.batch_scratch.take();
        let retired_scratch = std::mem::take(&mut state.retired_scratch);
        state.op_count = 0;
        Some(BatchFlushPayload {
            encoder,
            uniforms,
            arena_buf,
            scratch_buf,
            retired_scratch,
            staging,
        })
    }

    pub(super) fn end_batch(&self) -> Result<()> {
        let (payload, orphan_arena, orphan_scratch, orphan_retired, orphan_staging) = {
            let mut state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.depth = state.depth.saturating_sub(1);
            self.batch_state
                .active_depth
                .store(state.depth, Ordering::Release);
            if state.depth > 0 {
                return Ok(());
            }
            let payload = self.take_flush_payload(&mut state);
            let orphan_arena = state.uniform_arena_buf.take();
            let orphan_scratch = state.batch_scratch.take();
            let orphan_retired = std::mem::take(&mut state.retired_scratch);
            let orphan_staging = if state.uniform_staging.is_empty() {
                mnemosyne_arena::AlignedVec::default()
            } else {
                std::mem::take(&mut state.uniform_staging)
            };
            (
                payload,
                orphan_arena,
                orphan_scratch,
                orphan_retired,
                orphan_staging,
            )
        };
        if let Some(payload) = payload {
            self.submit_flush_payload("hephaestus-batch-flush", payload)?;
        }
        self.finish_orphan_arena(orphan_arena, orphan_staging);
        if let Some(scratch) = orphan_scratch {
            self.recycle_scratch_buffer(scratch);
        }
        for retired in orphan_retired {
            self.recycle_scratch_buffer(retired);
        }
        Ok(())
    }

    fn submit_flush_payload(&self, label: &'static str, payload: BatchFlushPayload) -> Result<()> {
        let BatchFlushPayload {
            encoder,
            uniforms,
            arena_buf,
            scratch_buf,
            retired_scratch,
            mut staging,
        } = payload;
        let upload_guard = arena_buf.as_deref().map(PoolLease::begin_upload);
        let submit_result = self.scoped_operation(label, || {
            if let Some(arena) = arena_buf.as_ref()
                && !staging.is_empty()
            {
                self.queue
                    .write_buffer(arena.buffer(), 0, staging.as_slice());
            }
            drop(upload_guard);
            let _index = self.queue.submit(Some(encoder.finish()));
            Ok(())
        });
        // Drop pooled uniforms and release arena lease + scratch buffers +
        // staging Vec only strictly *after* `queue.submit()` returns. The
        // underlying arena buffer returns to `uniform_arena_pool` only when
        // the final `Arc<ArenaLease>` drops.
        drop(uniforms);
        drop(arena_buf);
        if let Some(scratch) = scratch_buf {
            self.recycle_scratch_buffer(scratch);
        }
        for retired in retired_scratch {
            self.recycle_scratch_buffer(retired);
        }
        staging.clear();
        self.recycle_uniform_staging(staging);
        submit_result
    }

    fn submit_encoder_with_uniforms(
        &self,
        label: &'static str,
        encoder: wgpu::CommandEncoder,
        uniforms: SmallVec<[RetainedUniform; 4]>,
    ) -> Result<()> {
        let submit_result = self.scoped_operation(label, || {
            let _index = self.queue.submit(Some(encoder.finish()));
            Ok(())
        });
        // Drop pooled uniforms only strictly *after* `queue.submit()` returns.
        drop(uniforms);
        submit_result
    }

    /// Encode `encode` into the active deferred batch encoder when a batch
    /// scope is open, or submit immediately when unbatched.
    ///
    /// `uniforms` are retained until *after* `queue.submit()` returns.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_or_batch(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = PooledBuffer>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        self.submit_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Owned),
            encode,
        )
    }

    /// Variant of [`Self::submit_or_batch`] retaining shared [`Arc`] pooled
    /// uniform handles owned by reusable `Prepared*` dispatch objects.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_or_batch_shared(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = Arc<PooledBuffer>>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        self.submit_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Shared),
            encode,
        )
    }

    /// Zero the logical copy-aligned range of `dst`, recording onto the active
    /// deferred batch encoder when a batch scope is open.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::DispatchFailed`] if `dst` belongs to another
    /// device or if encoding/submission fails, or
    /// [`HephaestusError::AllocationFailed`] if byte-size padding overflows.
    pub fn clear_buffer_zero<T: Pod>(&self, dst: &WgpuBuffer<T>) -> Result<()> {
        if !dst.belongs_to(&self.pipeline_cache) {
            return Err(HephaestusError::DispatchFailed {
                message: "WGPU clear_buffer_zero destination belongs to a different device"
                    .to_owned(),
            });
        }
        let clear_bytes = Self::padded_size::<T>(dst.len)?;
        if clear_bytes == 0 {
            return Ok(());
        }
        self.submit_or_batch("hephaestus-clear-zero", [], |encoder| {
            encoder.clear_buffer(dst.raw(), 0, Some(clear_bytes));
        })
    }

    /// Encode a single compute dispatch into the shared open batch compute pass
    /// when a batch scope is active, or submit immediately when unbatched.
    ///
    /// `uniforms` are retained until strictly *after* `queue.submit()` returns.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_pass_or_batch(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = PooledBuffer>,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) -> Result<()> {
        self.submit_pass_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Owned),
            encode,
        )
    }

    /// Variant of [`Self::submit_pass_or_batch`] retaining shared [`Arc`]
    /// pooled uniform handles owned by reusable `Prepared*` dispatch objects.
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_pass_or_batch_shared(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = Arc<PooledBuffer>>,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) -> Result<()> {
        self.submit_pass_or_batch_retained(
            label,
            uniforms.into_iter().map(RetainedUniform::Shared),
            encode,
        )
    }

    fn first_pending_detached_arena(
        uniforms: &[RetainedUniform],
        current: Option<&Arc<ArenaLease>>,
    ) -> Option<Arc<ArenaLease>> {
        uniforms.iter().find_map(|entry| match entry {
            RetainedUniform::Arena(lease)
                if !lease.is_uploaded() && !current.is_some_and(|cur| Arc::ptr_eq(cur, lease)) =>
            {
                Some(Arc::clone(lease))
            }
            _ => None,
        })
    }

    fn wait_all_arena_uploads(uniforms: &[RetainedUniform]) {
        for entry in uniforms {
            if let RetainedUniform::Arena(lease) = entry {
                lease.wait_uploaded();
            }
        }
    }

    fn lock_batch_for_uniforms(
        &self,
        uniforms: &[RetainedUniform],
    ) -> Option<std::sync::MutexGuard<'_, BatchInner>> {
        if self.batch_state.active_depth.load(Ordering::Acquire) == 0 {
            return None;
        }
        loop {
            let state = self
                .batch_state
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.depth == 0 {
                return None;
            }
            if let Some(detached) =
                Self::first_pending_detached_arena(uniforms, state.uniform_arena_buf.as_ref())
            {
                drop(state);
                detached.wait_uploaded();
                continue;
            }
            return Some(state);
        }
    }

    /// Encode a single compute dispatch into the shared open batch compute pass
    /// retaining arbitrary [`RetainedUniform`] guards (e.g. from
    /// [`UniformBinding::into_retained`]).
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_pass_or_batch_retained(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = RetainedUniform>,
        encode: impl FnOnce(&mut wgpu::ComputePass<'_>),
    ) -> Result<()> {
        let uniforms_buf: SmallVec<[RetainedUniform; 4]> = uniforms.into_iter().collect();
        let Some(mut state) = self.lock_batch_for_uniforms(&uniforms_buf) else {
            Self::wait_all_arena_uploads(&uniforms_buf);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                encode(&mut pass);
            }
            return self.submit_encoder_with_uniforms(label, encoder, uniforms_buf);
        };
        let flush_payload = {
            // Move encoder then pass out so an unwind drops `pass` before
            // `encoder` without leaving a half-recorded pass in `BatchState`.
            let mut encoder = state.encoder.take().unwrap_or_else(|| {
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("hephaestus-batch"),
                    })
            });
            let mut pass = state.compute_pass.take().unwrap_or_else(|| {
                encoder
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("hephaestus-batch-pass"),
                        timestamp_writes: None,
                    })
                    .forget_lifetime()
            });
            encode(&mut pass);
            state.op_count = state.op_count.saturating_add(1);
            state.uniforms.extend(uniforms_buf);
            if state.op_count >= BATCH_AUTO_FLUSH_OPS {
                drop(pass);
                state.encoder = Some(encoder);
                self.take_flush_payload(&mut state)
            } else {
                state.compute_pass = Some(pass);
                state.encoder = Some(encoder);
                self.batch_state.has_encoder.store(true, Ordering::Release);
                None
            }
        };
        drop(state);
        if let Some(payload) = flush_payload {
            self.submit_flush_payload("hephaestus-batch-flush", payload)?;
        }
        Ok(())
    }

    /// Encode `encode` into the active deferred batch encoder retaining
    /// arbitrary [`RetainedUniform`] guards (e.g. from
    /// [`UniformBinding::into_retained`]).
    ///
    /// # Errors
    ///
    /// Returns any WGPU validation or submission error reported by immediate
    /// submission or auto-flush.
    pub(crate) fn submit_or_batch_retained(
        &self,
        label: &'static str,
        uniforms: impl IntoIterator<Item = RetainedUniform>,
        encode: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<()> {
        let uniforms_buf: SmallVec<[RetainedUniform; 4]> = uniforms.into_iter().collect();
        let Some(mut state) = self.lock_batch_for_uniforms(&uniforms_buf) else {
            Self::wait_all_arena_uploads(&uniforms_buf);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            encode(&mut encoder);
            return self.submit_encoder_with_uniforms(label, encoder, uniforms_buf);
        };
        let flush_payload = {
            // Strictly end any open coalesced compute pass before raw encoder
            // commands (`clear_buffer`, `copy_buffer_to_buffer`, nested passes).
            drop(state.compute_pass.take());
            let mut encoder = state.encoder.take().unwrap_or_else(|| {
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("hephaestus-batch"),
                    })
            });
            // Move the encoder out before invoking `encode` so an unwind drops
            // the half-recorded encoder cleanly instead of poisoning `BatchState`.
            encode(&mut encoder);
            state.op_count = state.op_count.saturating_add(1);
            state.uniforms.extend(uniforms_buf);
            if state.op_count >= BATCH_AUTO_FLUSH_OPS {
                state.encoder = Some(encoder);
                self.take_flush_payload(&mut state)
            } else {
                state.encoder = Some(encoder);
                self.batch_state.has_encoder.store(true, Ordering::Release);
                None
            }
        };
        drop(state);
        if let Some(payload) = flush_payload {
            self.submit_flush_payload("hephaestus-batch-flush", payload)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_pool_evicts_smallest_when_larger_buffer_recycled() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-scratch-evict-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let make = |sz: u64| {
            device.inner().create_buffer(&wgpu::BufferDescriptor {
                label: Some("test-scratch"),
                size: sz,
                usage: SCRATCH_USAGES,
                mapped_at_creation: false,
            })
        };
        device.clear_scratch_pool();
        for sz in [64_u64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024] {
            device.recycle_scratch_buffer(make(sz));
        }
        // Inserting a 1 MiB buffer must evict the 64 KiB buffer and retain 1 MiB.
        device.recycle_scratch_buffer(make(1024 * 1024));
        {
            let pool = device
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(pool.len(), SCRATCH_POOL_MAX_BUFFERS);
            let mut sizes: Vec<u64> = pool.iter().map(wgpu::Buffer::size).collect();
            sizes.sort_unstable();
            assert_eq!(sizes, vec![128 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024]);
        }
        // Inserting a buffer smaller than or equal to the minimum drops incoming.
        device.recycle_scratch_buffer(make(128 * 1024));
        {
            let pool = device
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut sizes: Vec<u64> = pool.iter().map(wgpu::Buffer::size).collect();
            sizes.sort_unstable();
            assert_eq!(sizes, vec![128 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024]);
        }
        // drain_storage_pool and clear_transient_pools both clear scratch_pool.
        device.drain_storage_pool();
        assert!(
            device
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
        device.recycle_scratch_buffer(make(64 * 1024));
        device.clear_transient_pools();
        assert!(
            device
                .scratch_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
    }

    #[test]
    fn flush_batch_resets_has_encoder_after_encode_panic() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-batch-panic-has-encoder-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let guard = device.begin_batch();
        // Record one no-op pass so `state.encoder` is populated and `has_encoder` becomes `true`.
        device
            .submit_pass_or_batch_retained("seed-pass", [], |_| {})
            .expect("seed batched pass must succeed");
        assert!(
            device.batch_state.has_encoder.load(Ordering::Acquire),
            "seeded batched pass must set has_encoder"
        );

        // Simulate an `encode` closure panicking after `state.encoder.take()` in a batched op.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = device.submit_pass_or_batch_retained("panicking-pass", [], |_| {
                panic!("simulated encode unwind");
            });
        }));
        assert!(panicked.is_err(), "simulated panic must unwind");

        // Ending/flushing the batch must reset `has_encoder` back to `false` so
        // subsequent `flush_batch()` calls return on the lock-free fast path.
        guard.finish().expect("end_batch after unwind must succeed");
        assert_eq!(device.batch_state.active_depth.load(Ordering::Acquire), 0);
        assert!(
            !device.batch_state.has_encoder.load(Ordering::Acquire),
            "has_encoder must not remain permanently stuck true after an encode unwind"
        );
    }

    #[test]
    fn concurrent_batch_and_unbatched_dispatches_keep_mirrors_consistent() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-batch-concurrent-mirrors-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let handles: Vec<_> = (0..4)
            .map(|tid| {
                let dev = device.clone();
                std::thread::spawn(move || {
                    for iter in 0..32 {
                        if (tid + iter) % 2 == 0 {
                            let guard = dev.begin_batch();
                            dev.submit_pass_or_batch_retained("concurrent-batched", [], |_| {})
                                .expect("batched pass");
                            if iter % 4 == 0 {
                                dev.flush_batch().expect("mid-batch flush");
                            }
                            guard.finish().expect("end_batch");
                        } else {
                            dev.submit_pass_or_batch_retained("concurrent-unbatched", [], |_| {})
                                .expect("unbatched pass");
                            dev.flush_batch().expect("idle flush");
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("worker thread must not panic");
        }
        assert_eq!(device.batch_state.active_depth.load(Ordering::Acquire), 0);
        assert!(!device.batch_state.has_encoder.load(Ordering::Acquire));
    }

    #[test]
    fn pool_lease_defers_recycling_until_final_arc_drops() {
        let pool = Arc::new(Mutex::new(Vec::<u64>::new()));
        let lease_a = PoolLease::new(42_u64, Arc::clone(&pool), 1);
        let lease_b = Arc::clone(&lease_a);

        drop(lease_a);
        assert!(
            pool.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty(),
            "buffer must not return to pool while another Arc<PoolLease> exists"
        );
        assert_eq!(*lease_b.buffer(), 42_u64);

        drop(lease_b);
        assert_eq!(
            *pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![42_u64]
        );
    }

    #[test]
    fn pool_lease_respects_max_buffers_cap_on_drop() {
        let pool = Arc::new(Mutex::new(Vec::<u64>::new()));
        let first = PoolLease::new(1_u64, Arc::clone(&pool), 1);
        let second = PoolLease::new(2_u64, Arc::clone(&pool), 1);
        drop(first);
        drop(second);
        assert_eq!(
            *pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            vec![1_u64]
        );
    }

    #[test]
    fn pool_lease_wait_uploaded_orders_after_upload_guard_and_unwind() {
        let pool = Arc::new(Mutex::new(Vec::<u64>::new()));
        let lease = PoolLease::new(7_u64, Arc::clone(&pool), 4);
        let published = Arc::new(AtomicUsize::new(0));

        let waiter_lease = Arc::clone(&lease);
        let waiter_pub = Arc::clone(&published);
        let waiter = std::thread::spawn(move || {
            waiter_lease.wait_uploaded();
            waiter_pub.load(Ordering::Acquire)
        });

        let guard = lease.begin_upload();
        published.store(99, Ordering::Release);
        assert!(!lease.is_uploaded());
        drop(guard);

        assert_eq!(waiter.join().expect("waiter must not panic"), 99);
        assert!(lease.is_uploaded());

        // Verify unwind inside an UploadGuard still releases waiters.
        let panic_lease = PoolLease::new(8_u64, pool, 4);
        let p_waiter_lease = Arc::clone(&panic_lease);
        let p_waiter = std::thread::spawn(move || p_waiter_lease.wait_uploaded());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = panic_lease.begin_upload();
            panic!("simulated write_buffer panic");
        }));
        assert!(unwound.is_err());
        p_waiter.join().expect("waiter must wake after unwind");
        assert!(panic_lease.is_uploaded());
    }
}
