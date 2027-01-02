//! Page-locked ("pinned") host memory (CU-P6/CU-M3).
//!
//! Every host<->device transfer in this crate previously staged through a
//! plain `Vec<T>` (pageable memory): the CUDA driver has to bounce pageable
//! transfers through its own internal pinned staging buffer, and the copy is
//! always fully synchronous (`cuMemcpyHtoD_v2`/`cuMemcpyDtoH_v2`). Allocating
//! the host side directly as pinned memory via `cuMemAllocHost_v2` removes
//! that extra bounce (full PCIe DMA bandwidth) and makes the async copy
//! variants (`cuMemcpyHtoDAsync_v2`/`cuMemcpyDtoHAsync_v2`) genuinely
//! asynchronous instead of silently degrading to synchronous behavior on
//! pageable memory.

use crate::infrastructure::device::{CudaContext, CurrentContext};
use core::marker::PhantomData;
use eunomia::Pod;
use hephaestus_core::{HephaestusError, Result};
use moirai_sync::{ShardedResourcePool, SizeBounded};
use std::sync::Arc;

/// Maximum number of idle pinned host slabs retained per device across all shards.
pub(crate) const PINNED_POOL_MAX_BUFFERS: usize = 32;

/// Maximum total bytes of idle pinned host slabs retained per device across all shards.
///
/// `ShardedResourcePool` divides this ceiling across its 4 thread-affine shards
/// and never pools a single slab larger than `PINNED_POOL_MAX_BYTES / 4`.
/// Setting 512 MiB gives 128 MiB per shard (matching `hephaestus-wgpu`'s
/// staging pool), allowing routine 64 MiB volumetric transfers to be reused
/// instead of silently discarded on drop.
pub(crate) const PINNED_POOL_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// A reusable raw page-locked host allocation owned by a [`CudaContext`].
///
/// Freed via `cuMemFreeHost` when dropped (never pooled again) so pooled
/// transfers amortize driver pinning cost across repeated downloads.
pub(crate) struct PinnedSlab {
    ptr: *mut std::ffi::c_void,
    byte_capacity: usize,
    context: Arc<CudaContext>,
}

// SAFETY: `PinnedSlab` uniquely owns a page-locked host allocation and carries
// an `Arc<CudaContext>` for the drop-time bind; no aliased pointer exists.
unsafe impl Send for PinnedSlab {}
// SAFETY: `PinnedSlab` exposes no interior mutability; `&PinnedSlab` only reads
// immutable metadata (`byte_capacity`).
unsafe impl Sync for PinnedSlab {}

impl SizeBounded for PinnedSlab {
    fn size(&self) -> u64 {
        self.byte_capacity as u64
    }
}

impl Drop for PinnedSlab {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        // Freeing requires the owning context current; restore the previously
        // current context so drop-time binding never retargets the thread.
        let Ok(previous) = CurrentContext::capture(self.context.driver) else {
            return;
        };
        if self.context.bind().is_ok() {
            // SAFETY: `self.ptr` is non-null and was returned by
            // `cuMemAllocHost_v2` in this context; this slab owns it uniquely.
            let res = unsafe { (self.context.driver.memory.free_host)(self.ptr) };
            if res != 0 {
                tracing::error!(
                    operation = "cuMemFreeHost",
                    status = res,
                    "CUDA resource release failed; resource retained"
                );
                previous.restore();
                return;
            }
        }
        previous.restore();
    }
}

/// A page-locked host buffer of `len` elements of `T`, returned to its owning
/// [`ShardedResourcePool`] or freed via `cuMemFreeHost` on drop.
///
/// Behaves like a `Vec<T>` for host-side reads/writes (`Deref`/`DerefMut` to
/// `[T]`) but the backing allocation is DMA-eligible, so passing its pointer
/// to `cuMemcpyHtoDAsync_v2`/`cuMemcpyDtoHAsync_v2` transfers at full
/// bandwidth instead of the driver's implicit pageable-memory staging copy.
pub(crate) struct PinnedHostBuffer<T> {
    ptr: *mut T,
    len: usize,
    byte_capacity: usize,
    context: Arc<CudaContext>,
    pool: Option<Arc<ShardedResourcePool<PinnedSlab>>>,
    marker: PhantomData<T>,
}

// SAFETY: `PinnedHostBuffer<T>` uniquely owns a page-locked host allocation
// (never aliased — no other handle to `ptr` exists) and carries an `Arc` for
// the drop-time context bind; sending it across threads is sound whenever
// `T` itself is `Send`, exactly like `Vec<T>`. Likewise `&PinnedHostBuffer<T>`
// is safe to share across threads whenever `T: Sync`, matching `Vec<T>`.
unsafe impl<T: Send> Send for PinnedHostBuffer<T> {}
unsafe impl<T: Sync> Sync for PinnedHostBuffer<T> {}

impl<T: Pod> PinnedHostBuffer<T> {
    /// Allocate an uninitialized pinned host buffer of `len` elements.
    ///
    /// # Safety
    ///
    /// The caller must fully initialize all `len` elements (e.g. as the
    /// destination of a completed `cuMemcpy*` device-to-host transfer, or by
    /// writing every element through the raw pointer) before any read through
    /// `Deref`/`DerefMut`; until then the contents are uninitialized bytes.
    ///
    /// # Errors
    /// Returns [`HephaestusError::AllocationFailed`] if the byte size
    /// overflows `usize` or the driver allocation fails.
    pub(crate) unsafe fn uninitialized(context: Arc<CudaContext>, len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                byte_capacity: 0,
                context,
                pool: None,
                marker: PhantomData,
            });
        }

        context.bind()?;
        let byte_len = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            HephaestusError::AllocationFailed {
                message: format!("pinned host buffer of {len} elements overflows byte size"),
            }
        })?;

        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: the context is current (`bind` above); `raw` is a valid
        // out-pointer for one pointer-sized value; `byte_len` is the exact
        // byte size requested, matching `cuMemAllocHost_v2`'s contract.
        let res = unsafe { (context.driver.memory.allocate_host)(&mut raw, byte_len) };
        if res != 0 || raw.is_null() {
            return Err(HephaestusError::AllocationFailed {
                message: format!("cuMemAllocHost_v2({byte_len} bytes) failed with code {res}"),
            });
        }

        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            byte_capacity: byte_len,
            context,
            pool: None,
            marker: PhantomData,
        })
    }

    /// Acquire an uninitialized pinned host buffer from `pool` when a suitably
    /// sized and aligned slab is available, otherwise allocate via
    /// `cuMemAllocHost_v2`. Dropping the buffer recycles its slab back to `pool`.
    ///
    /// # Safety
    ///
    /// Same initialization contract as [`Self::uninitialized`].
    ///
    /// # Errors
    /// Returns [`HephaestusError::AllocationFailed`] if the byte size
    /// overflows `usize` or the driver allocation fails.
    pub(crate) unsafe fn allocate_pooled(
        context: Arc<CudaContext>,
        pool: &Arc<ShardedResourcePool<PinnedSlab>>,
        len: usize,
    ) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
                byte_capacity: 0,
                context,
                pool: None,
                marker: PhantomData,
            });
        }

        let byte_len = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            HephaestusError::AllocationFailed {
                message: format!("pinned host buffer of {len} elements overflows byte size"),
            }
        })?;
        let max_slack = byte_len.saturating_mul(2).max(4096);
        let align = std::mem::align_of::<T>();

        if let Some(mut slab) = take_compatible_slab(
            pool,
            byte_len,
            |s| Arc::ptr_eq(&s.context, &context),
            |s| s.byte_capacity <= max_slack && s.ptr.addr().is_multiple_of(align),
        ) {
            let ptr = slab.ptr.cast::<T>();
            let byte_capacity = slab.byte_capacity;
            // Transfer ownership of the raw allocation to `self`.
            slab.ptr = std::ptr::null_mut();
            drop(slab);
            return Ok(Self {
                ptr,
                len,
                byte_capacity,
                context,
                pool: Some(Arc::clone(pool)),
                marker: PhantomData,
            });
        }

        // SAFETY: caller upholds `uninitialized`'s initialization contract.
        let mut fresh = unsafe { Self::uninitialized(context, len)? };
        fresh.pool = Some(Arc::clone(pool));
        Ok(fresh)
    }

    /// Raw pointer for a `cuMemcpy*` call that writes into this buffer (e.g.
    /// as the destination of a device-to-host transfer). Takes `&mut self`
    /// so the write-through-raw-pointer is backed by a genuine unique
    /// borrow, not one derived from a shared reference.
    #[inline]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
        self.ptr.cast::<std::ffi::c_void>()
    }
}

impl<T: Pod> core::ops::Deref for PinnedHostBuffer<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr` is non-null (the `len == 0` case returns above) and
        // points to `len` values of `T` that the caller fully initialized
        // before this read, per [`uninitialized`](Self::uninitialized)'s
        // caller-upheld contract (every construction site completes its
        // `cuMemcpy*` writes into the allocation before any `Deref`);
        // `T: Pod` admits every initialized bit pattern, and this shared
        // borrow's lifetime is tied to `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Pod> core::ops::DerefMut for PinnedHostBuffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: as `deref` above (caller-upheld full initialization before
        // any read), with unique access via `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let slab = PinnedSlab {
            ptr: self.ptr.cast::<std::ffi::c_void>(),
            byte_capacity: self.byte_capacity,
            context: Arc::clone(&self.context),
        };
        self.ptr = std::ptr::null_mut();
        if let Some(pool) = self.pool.take() {
            pool.recycle(slab);
        } else {
            drop(slab);
        }
    }
}

fn take_compatible_slab<S: SizeBounded>(
    pool: &ShardedResourcePool<S>,
    byte_len: usize,
    same_context: impl Fn(&S) -> bool,
    is_compatible: impl Fn(&S) -> bool,
) -> Option<S> {
    let min_bytes = u64::try_from(byte_len).unwrap_or(u64::MAX);
    let slab = pool.take_at_least(min_bytes)?;
    if !same_context(&slab) {
        drop(slab);
        return None;
    }
    if is_compatible(&slab) {
        return Some(slab);
    }
    // Recycle healthy same-context mismatched slabs instead of destroying them.
    pool.recycle(slab);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummySlab {
        bytes: u64,
        context_id: u32,
    }

    impl SizeBounded for DummySlab {
        fn size(&self) -> u64 {
            self.bytes
        }
    }

    #[test]
    fn pinned_pool_per_shard_budget_holds_volumetric_transfer() {
        const VOLUMETRIC_64_MIB: u64 = 64 * 1024 * 1024;
        const { assert!(PINNED_POOL_MAX_BYTES / 4 >= VOLUMETRIC_64_MIB) };
    }

    #[test]
    fn take_compatible_slab_recycles_mismatched_same_context_slab_and_drops_foreign() {
        let pool = ShardedResourcePool::new(PINNED_POOL_MAX_BUFFERS, PINNED_POOL_MAX_BYTES);
        let sixty_four_mib: u64 = 64 * 1024 * 1024;
        pool.recycle(DummySlab {
            bytes: sixty_four_mib,
            context_id: 1,
        });

        // A small acquire finds the 64 MiB slab oversized (> 2x slack) but
        // must recycle it rather than destroying it.
        let small = take_compatible_slab(&pool, 1024, |s| s.context_id == 1, |s| s.bytes <= 4096);
        assert!(small.is_none());

        // Subsequent matching 64 MiB acquire reuses the recycled slab.
        let reused = take_compatible_slab(
            &pool,
            64 * 1024 * 1024,
            |s| s.context_id == 1,
            |s| s.bytes <= sixty_four_mib * 2,
        )
        .expect("oversized same-context slab must remain pooled");
        assert_eq!(reused.bytes, sixty_four_mib);

        // A foreign-context slab is dropped instead of recycled back into the pool.
        pool.recycle(DummySlab {
            bytes: sixty_four_mib,
            context_id: 2,
        });
        assert!(
            take_compatible_slab(&pool, 64 * 1024 * 1024, |s| s.context_id == 1, |_| true)
                .is_none()
        );
        assert!(pool.take_at_least(1).is_none());
    }
}
