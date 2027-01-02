//! Transient buffer and readback-completion pooling.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use hephaestus_core::{HephaestusError, Result};

use crate::infrastructure::device::StagingPoolAccounting;
use moirai_sync::ShardedResourcePool;

const MAP_PENDING: u8 = 0;
const MAP_SUCCEEDED: u8 = 1;
const MAP_FAILED: u8 = 2;

#[derive(Debug)]
#[repr(align(64))]
struct MapCompletionSlot {
    state: AtomicU8,
    delivery: Mutex<()>,
    delivered: Condvar,
    retained_claimed: AtomicBool,
    retained_users: AtomicU8,
}

impl MapCompletionSlot {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(MAP_PENDING),
            delivery: Mutex::new(()),
            delivered: Condvar::new(),
            retained_claimed: AtomicBool::new(false),
            retained_users: AtomicU8::new(0),
        }
    }
}

/// One owner of completion state for an asynchronous WGPU buffer mapping.
///
/// The pool creates exactly two owners per mapping: the synchronous reader and
/// the WGPU callback. A retained slot stays claimed until both owners drop, so
/// a delayed callback can never write into state reused by another mapping.
#[derive(Debug)]
pub(crate) struct MapCompletion {
    storage: MapCompletionStorage,
}

#[derive(Debug)]
enum MapCompletionStorage {
    Retained {
        pool: Arc<MapCompletionPool>,
        index: usize,
    },
    Overflow(Arc<MapCompletionSlot>),
}

impl MapCompletion {
    fn retained(pool: Arc<MapCompletionPool>, index: usize) -> Self {
        Self {
            storage: MapCompletionStorage::Retained { pool, index },
        }
    }

    fn overflow(slot: Arc<MapCompletionSlot>) -> Self {
        Self {
            storage: MapCompletionStorage::Overflow(slot),
        }
    }

    fn slot(&self) -> &MapCompletionSlot {
        match &self.storage {
            MapCompletionStorage::Retained { pool, index } => &pool.slots[*index],
            MapCompletionStorage::Overflow(slot) => slot,
        }
    }

    pub(crate) fn complete(self, result: core::result::Result<(), wgpu::BufferAsyncError>) {
        self.finish(if result.is_ok() {
            MAP_SUCCEEDED
        } else {
            MAP_FAILED
        });
    }

    fn finish(self, state: u8) {
        let slot = self.slot();
        // The same guard protects publication/notification and the reader's
        // predicate check/parking, so notification cannot be lost between
        // checking MAP_PENDING and going to sleep. No user code runs under it.
        let _delivery = slot
            .delivery
            .lock()
            .expect("invariant: completion delivery guard cannot be poisoned");
        // The release publishes the callback result to the reader's acquire.
        slot.state.store(state, Ordering::Release);
        slot.delivered.notify_one();
    }

    /// Wait for callback publication within the submission's original budget.
    ///
    /// WGPU may extract this callback on a different polling thread and invoke
    /// it after this reader's submission wait returns. Submission completion
    /// alone therefore does not establish callback delivery. A terminal acquire
    /// load is the readback precondition; a wakeup alone is not sufficient.
    ///
    /// Every park uses `timeout - started.elapsed()`, including after spurious
    /// wakeups. Pending state at expiry is a timeout, never a mapping failure.
    /// Reader ownership spans this wait; callback ownership spans notification.
    /// Their joint reclamation preserves retained and overflow generation safety.
    pub(crate) fn wait(&self, started: Instant, timeout: Duration, context: &str) -> Result<()> {
        let slot = self.slot();
        let mut state = slot.state.load(Ordering::Acquire);
        if state == MAP_PENDING {
            let mut delivery = slot
                .delivery
                .lock()
                .expect("invariant: completion delivery guard cannot be poisoned");
            loop {
                state = slot.state.load(Ordering::Acquire);
                if state != MAP_PENDING {
                    break;
                }
                let remaining = timeout.saturating_sub(started.elapsed());
                if remaining.is_zero() {
                    return Err(HephaestusError::DeviceWaitTimeout {
                        deadline: timeout,
                        message: format!("{context}: map_async callback delivery"),
                    });
                }
                (delivery, _) = slot
                    .delivered
                    .wait_timeout(delivery, remaining)
                    .expect("invariant: completion delivery guard cannot be poisoned");
            }
        }
        // The acquire observes all callback work sequenced before completion.
        match state {
            MAP_SUCCEEDED => Ok(()),
            MAP_FAILED => Err(HephaestusError::TransferFailed {
                message: "buffer mapping failed".to_owned(),
            }),
            _ => unreachable!("invariant: a completed mapping has a terminal result"),
        }
    }
}

impl Drop for MapCompletion {
    fn drop(&mut self) {
        let MapCompletionStorage::Retained { pool, index } = &self.storage else {
            return;
        };
        let slot = &pool.slots[*index];
        if slot.retained_users.fetch_sub(1, Ordering::AcqRel) == 1 {
            // The release prevents a later acquirer from resetting the slot
            // before both the reader and callback have finished with it.
            // Slots 0..64 synchronize ownership exclusively through `free_mask`;
            // slots >= 64 synchronize through `retained_claimed`.
            if *index < u64::BITS as usize {
                pool.free_mask.fetch_or(1_u64 << *index, Ordering::Release);
            } else {
                slot.retained_claimed.store(false, Ordering::Release);
            }
        }
    }
}

/// Bounded retained completion slots for synchronous readback callbacks.
///
/// Each acquisition claims one fixed slot and returns independent reader and
/// callback owners. Concurrency above the retained capacity allocates an
/// unpooled overflow slot before any GPU submission rather than serializing
/// device work. Pending callbacks keep their slot quarantined until WGPU drops
/// or invokes them.
#[derive(Debug)]
pub(crate) struct MapCompletionPool {
    slots: Box<[MapCompletionSlot]>,
    /// Bit `i` (for `i < min(slots.len(), 64)`) is 1 while `slots[i]` is free,
    /// enabling O(1) slot acquisition without scanning claimed slots' cache lines.
    free_mask: AtomicU64,
    #[cfg(test)]
    overflow_allocations: std::sync::atomic::AtomicU64,
}

impl MapCompletionPool {
    pub(crate) fn new(retained_capacity: usize) -> Self {
        let slots: Box<[MapCompletionSlot]> = (0..retained_capacity)
            .map(|_| MapCompletionSlot::new())
            .collect();
        let initial_mask = match retained_capacity {
            0 => 0,
            n if n >= u64::BITS as usize => u64::MAX,
            n => (1_u64 << n) - 1,
        };
        Self {
            slots,
            free_mask: AtomicU64::new(initial_mask),
            #[cfg(test)]
            overflow_allocations: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Acquire reader and callback owners for one mapping.
    ///
    /// This must run before queue submission so capacity overflow cannot make
    /// an already-dispatched transfer fallible due to a host allocation.
    pub(crate) fn acquire(self: &Arc<Self>) -> (MapCompletion, MapCompletion) {
        let mut mask = self.free_mask.load(Ordering::Acquire);
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            let bit = 1_u64 << index;
            match self.free_mask.compare_exchange_weak(
                mask,
                mask & !bit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let slot = &self.slots[index];
                    slot.state.store(MAP_PENDING, Ordering::Relaxed);
                    slot.retained_users.store(2, Ordering::Relaxed);
                    return (
                        MapCompletion::retained(Arc::clone(self), index),
                        MapCompletion::retained(Arc::clone(self), index),
                    );
                }
                Err(actual) => mask = actual,
            }
        }

        for (offset, slot) in self.slots.iter().skip(u64::BITS as usize).enumerate() {
            // Read-only pre-check avoids taking exclusive cache-line ownership
            // (RFO) on slots already claimed by concurrent readbacks.
            if slot.retained_claimed.load(Ordering::Relaxed) {
                continue;
            }
            // The acquire pairs with the prior last owner's release. Setting
            // `true` grants this thread exclusive initialization of the slot.
            if slot
                .retained_claimed
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                let index = u64::BITS as usize + offset;
                slot.state.store(MAP_PENDING, Ordering::Relaxed);
                slot.retained_users.store(2, Ordering::Relaxed);
                return (
                    MapCompletion::retained(Arc::clone(self), index),
                    MapCompletion::retained(Arc::clone(self), index),
                );
            }
        }

        #[cfg(test)]
        self.overflow_allocations.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(MapCompletionSlot::new());
        (
            MapCompletion::overflow(Arc::clone(&slot)),
            MapCompletion::overflow(slot),
        )
    }

    #[cfg(test)]
    fn retained_in_flight_count(&self) -> usize {
        let bitmask_slots = self.slots.len().min(u64::BITS as usize);
        let full_mask = match bitmask_slots {
            0 => 0,
            n if n == u64::BITS as usize => u64::MAX,
            n => (1_u64 << n) - 1,
        };
        let free = self.free_mask.load(Ordering::Acquire) & full_mask;
        let bitmask_in_flight = (full_mask & !free).count_ones() as usize;
        let tail_in_flight = self
            .slots
            .iter()
            .skip(u64::BITS as usize)
            .filter(|slot| slot.retained_claimed.load(Ordering::Acquire))
            .count();
        bitmask_in_flight + tail_in_flight
    }

    #[cfg(test)]
    pub(crate) fn overflow_allocation_count(&self) -> u64 {
        self.overflow_allocations.load(Ordering::Relaxed)
    }
}

/// Zero-cost orphan-rule wrapper around wgpu::Buffer that implements SizeBounded.
#[repr(transparent)]
pub struct PoolBuffer(pub wgpu::Buffer);

impl moirai_sync::SizeBounded for PoolBuffer {
    #[inline]
    fn size(&self) -> u64 {
        self.0.size()
    }
}

impl std::ops::Deref for PoolBuffer {
    type Target = wgpu::Buffer;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// A transient allocation held until its commands have been submitted.
///
/// Only provider code can borrow the raw handle. External raw-handle clones
/// could outlive recycling and alias a later borrower or destroy its buffer.
#[derive(Debug)]
#[must_use]
pub(crate) struct PooledBuffer {
    buffer: Option<wgpu::Buffer>,
    origin: BufferOrigin,
}

#[derive(Debug)]
pub(super) enum BufferOrigin {
    Staging {
        pool: Arc<ShardedResourcePool<PoolBuffer>>,
        accounting: Arc<StagingPoolAccounting>,
    },
    Uniform {
        pool: Arc<ShardedResourcePool<PoolBuffer>>,
    },
}

impl PooledBuffer {
    pub(super) fn new(buffer: wgpu::Buffer, origin: BufferOrigin) -> Self {
        Self {
            buffer: Some(buffer),
            origin,
        }
    }
}

impl std::ops::Deref for PooledBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &Self::Target {
        self.buffer
            .as_ref()
            .expect("invariant: the owner retains its buffer until destruction")
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            match &self.origin {
                BufferOrigin::Staging { pool, accounting } => {
                    let size = buffer.size();
                    pool.recycle(PoolBuffer(buffer));
                    accounting.record_recycle(size);
                }
                BufferOrigin::Uniform { pool } => pool.recycle(PoolBuffer(buffer)),
            }
        }
    }
}

#[cfg(test)]
#[path = "pool/completion_wait_tests.rs"]
mod completion_wait_tests;

#[cfg(test)]
mod completion_tests {
    use super::*;

    struct ModelSlot {
        state: loom::sync::atomic::AtomicU8,
        claimed: loom::sync::atomic::AtomicBool,
        users: loom::sync::atomic::AtomicU8,
    }

    impl ModelSlot {
        fn acquired() -> Self {
            Self {
                state: loom::sync::atomic::AtomicU8::new(MAP_PENDING),
                claimed: loom::sync::atomic::AtomicBool::new(true),
                users: loom::sync::atomic::AtomicU8::new(2),
            }
        }

        fn release(&self) {
            if self.users.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.claimed.store(false, Ordering::Release);
            }
        }

        fn try_reacquire(&self, callback_finishes: bool) -> bool {
            match self
                .claimed
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(false) => {
                    assert_eq!(
                        self.users.load(Ordering::Acquire),
                        0,
                        "a retained slot cannot be reacquired while either prior owner remains"
                    );
                    if callback_finishes {
                        assert_eq!(
                            self.state.load(Ordering::Acquire),
                            MAP_SUCCEEDED,
                            "callback completion must be published before the slot is released"
                        );
                    }
                    true
                }
                Err(true) => false,
                result => panic!("invalid one-slot claim transition: {result:?}"),
            }
        }
    }

    fn model_two_owner_reclamation(callback_finishes: bool) {
        loom::model(move || {
            let slot = loom::sync::Arc::new(ModelSlot::acquired());

            assert_eq!(
                slot.claimed
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed,),
                Err(true),
                "capacity-plus-one must overflow while both retained owners remain"
            );

            let reader_slot = loom::sync::Arc::clone(&slot);
            let reader = loom::thread::spawn(move || reader_slot.release());

            let callback_slot = loom::sync::Arc::clone(&slot);
            let callback = loom::thread::spawn(move || {
                if callback_finishes {
                    callback_slot.state.store(MAP_SUCCEEDED, Ordering::Release);
                }
                callback_slot.release();
            });

            let acquirer_slot = loom::sync::Arc::clone(&slot);
            let acquirer =
                loom::thread::spawn(move || acquirer_slot.try_reacquire(callback_finishes));

            reader.join().expect("reader owner");
            callback.join().expect("callback owner");
            let raced_reacquisition = acquirer.join().expect("racing acquirer");
            if !raced_reacquisition {
                assert!(
                    slot.try_reacquire(callback_finishes),
                    "slot must be reusable after both prior owners terminate"
                );
            }
        });
    }

    struct ModelFreeMaskPool {
        free_mask: loom::sync::atomic::AtomicU64,
        state: loom::sync::atomic::AtomicU8,
        users: loom::sync::atomic::AtomicU8,
    }

    impl ModelFreeMaskPool {
        fn acquired_single() -> Self {
            Self {
                // Slot 0 claimed (bit 0 = 0).
                free_mask: loom::sync::atomic::AtomicU64::new(0),
                state: loom::sync::atomic::AtomicU8::new(MAP_PENDING),
                users: loom::sync::atomic::AtomicU8::new(2),
            }
        }

        fn release(&self) {
            if self.users.fetch_sub(1, Ordering::AcqRel) == 1 {
                self.free_mask.fetch_or(1_u64, Ordering::Release);
            }
        }

        fn try_reacquire(&self, callback_finishes: bool) -> bool {
            let mut mask = self.free_mask.load(Ordering::Acquire);
            while mask != 0 {
                let index = mask.trailing_zeros() as usize;
                let bit = 1_u64 << index;
                match self.free_mask.compare_exchange_weak(
                    mask,
                    mask & !bit,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        assert_eq!(index, 0);
                        assert_eq!(
                            self.users.load(Ordering::Acquire),
                            0,
                            "free_mask slot cannot be reacquired while either prior owner remains"
                        );
                        if callback_finishes {
                            assert_eq!(
                                self.state.load(Ordering::Acquire),
                                MAP_SUCCEEDED,
                                "callback completion must be published before free_mask releases slot"
                            );
                        }
                        self.state.store(MAP_PENDING, Ordering::Relaxed);
                        self.users.store(2, Ordering::Relaxed);
                        return true;
                    }
                    Err(actual) => mask = actual,
                }
            }
            false
        }
    }

    fn model_free_mask_two_owner_reclamation(callback_finishes: bool) {
        loom::model(move || {
            let pool = loom::sync::Arc::new(ModelFreeMaskPool::acquired_single());

            assert!(
                !pool.try_reacquire(callback_finishes),
                "claimed free_mask slot must not be reacquired while both owners remain"
            );

            let reader_pool = loom::sync::Arc::clone(&pool);
            let reader = loom::thread::spawn(move || reader_pool.release());

            let callback_pool = loom::sync::Arc::clone(&pool);
            let callback = loom::thread::spawn(move || {
                if callback_finishes {
                    callback_pool.state.store(MAP_SUCCEEDED, Ordering::Release);
                }
                callback_pool.release();
            });

            let acquirer_pool = loom::sync::Arc::clone(&pool);
            let acquirer =
                loom::thread::spawn(move || acquirer_pool.try_reacquire(callback_finishes));

            reader.join().expect("reader owner");
            callback.join().expect("callback owner");
            let raced_reacquisition = acquirer.join().expect("racing acquirer");
            if !raced_reacquisition {
                assert!(
                    pool.try_reacquire(callback_finishes),
                    "free_mask slot must be reusable after both prior owners terminate"
                );
            }
        });
    }

    #[test]
    fn two_owner_reclamation_is_generation_safe_under_all_interleavings() {
        model_two_owner_reclamation(true);
        model_two_owner_reclamation(false);
        model_free_mask_two_owner_reclamation(true);
        model_free_mask_two_owner_reclamation(false);
    }

    #[test]
    fn held_capacity_uses_preallocated_slots_then_overflows() {
        let pool = Arc::new(MapCompletionPool::new(2));
        let (first_reader, first_callback) = pool.acquire();
        let (second_reader, second_callback) = pool.acquire();

        assert_eq!(pool.retained_in_flight_count(), 2);
        assert_eq!(pool.overflow_allocation_count(), 0);

        let (overflow_reader, overflow_callback) = pool.acquire();
        assert_eq!(pool.retained_in_flight_count(), 2);
        assert_eq!(pool.overflow_allocation_count(), 1);

        first_callback.finish(MAP_SUCCEEDED);
        second_callback.finish(MAP_FAILED);
        overflow_callback.finish(MAP_SUCCEEDED);
        match first_reader.wait(Instant::now(), Duration::ZERO, "first") {
            Ok(()) => {}
            Err(error) => panic!("successful completion reported {error:?}"),
        }
        assert!(matches!(
            second_reader.wait(Instant::now(), Duration::ZERO, "second"),
            Err(HephaestusError::TransferFailed { message })
                if message == "buffer mapping failed"
        ));
        match overflow_reader.wait(Instant::now(), Duration::ZERO, "overflow") {
            Ok(()) => {}
            Err(error) => panic!("successful overflow completion reported {error:?}"),
        }

        assert_eq!(pool.retained_in_flight_count(), 2);
        drop(first_reader);
        assert_eq!(pool.retained_in_flight_count(), 1);
        drop(second_reader);
        assert_eq!(pool.retained_in_flight_count(), 0);
    }

    #[test]
    fn pending_callback_quarantines_slot_until_callback_termination() {
        let pool = Arc::new(MapCompletionPool::new(1));
        let (reader, callback) = pool.acquire();
        assert_eq!(pool.retained_in_flight_count(), 1);
        assert!(matches!(
            reader.wait(Instant::now(), Duration::ZERO, "pending"),
            Err(HephaestusError::DeviceWaitTimeout { deadline, message })
                if deadline == Duration::ZERO && message == "pending: map_async callback delivery"
        ));

        drop(reader);
        assert_eq!(pool.retained_in_flight_count(), 1);

        let (overflow_reader, overflow_callback) = pool.acquire();
        assert_eq!(pool.overflow_allocation_count(), 1);
        drop(overflow_reader);
        drop(overflow_callback);

        callback.finish(MAP_SUCCEEDED);
        assert_eq!(pool.retained_in_flight_count(), 0);

        let (reused_reader, reused_callback) = pool.acquire();
        assert_eq!(pool.overflow_allocation_count(), 1);
        reused_callback.finish(MAP_SUCCEEDED);
        match reused_reader.wait(Instant::now(), Duration::ZERO, "reused") {
            Ok(()) => {}
            Err(error) => panic!("reused completion reported {error:?}"),
        }
        drop(reused_reader);
        assert_eq!(pool.retained_in_flight_count(), 0);

        let (cancelled_reader, cancelled_callback) = pool.acquire();
        drop(cancelled_reader);
        assert_eq!(pool.retained_in_flight_count(), 1);
        drop(cancelled_callback);
        assert_eq!(pool.retained_in_flight_count(), 0);
    }

    #[test]
    fn free_mask_handles_zero_and_beyond_64_retained_slots() {
        let empty = Arc::new(MapCompletionPool::new(0));
        assert_eq!(empty.free_mask.load(Ordering::Relaxed), 0);
        assert_eq!(empty.retained_in_flight_count(), 0);
        let (r0, c0) = empty.acquire();
        assert_eq!(empty.overflow_allocation_count(), 1);
        drop(r0);
        drop(c0);

        // Exact 64-slot boundary (full u64 mask, zero tail slots).
        let exact64 = Arc::new(MapCompletionPool::new(64));
        assert_eq!(exact64.free_mask.load(Ordering::Relaxed), u64::MAX);
        let held64: Vec<(MapCompletion, MapCompletion)> =
            (0..64).map(|_| exact64.acquire()).collect();
        assert_eq!(exact64.retained_in_flight_count(), 64);
        assert_eq!(exact64.overflow_allocation_count(), 0);
        let ov64 = exact64.acquire();
        assert_eq!(exact64.overflow_allocation_count(), 1);
        drop(ov64);
        drop(held64);
        assert_eq!(exact64.retained_in_flight_count(), 0);
        assert_eq!(exact64.free_mask.load(Ordering::Relaxed), u64::MAX);

        // Exact 65-slot boundary (full u64 mask + 1 tail slot).
        let exact65 = Arc::new(MapCompletionPool::new(65));
        assert_eq!(exact65.free_mask.load(Ordering::Relaxed), u64::MAX);
        let held65: Vec<(MapCompletion, MapCompletion)> =
            (0..65).map(|_| exact65.acquire()).collect();
        assert_eq!(exact65.retained_in_flight_count(), 65);
        assert_eq!(exact65.overflow_allocation_count(), 0);
        drop(held65);
        assert_eq!(exact65.retained_in_flight_count(), 0);
        assert_eq!(exact65.free_mask.load(Ordering::Relaxed), u64::MAX);

        let large = Arc::new(MapCompletionPool::new(66));
        assert_eq!(large.free_mask.load(Ordering::Relaxed), u64::MAX);
        let mut held: Vec<(MapCompletion, MapCompletion)> =
            (0..66).map(|_| large.acquire()).collect();
        assert_eq!(large.retained_in_flight_count(), 66);
        assert_eq!(large.overflow_allocation_count(), 0);
        assert_eq!(large.free_mask.load(Ordering::Relaxed), 0);

        // 67th concurrent acquisition overflows.
        let (ov_r, ov_c) = large.acquire();
        assert_eq!(large.overflow_allocation_count(), 1);
        drop(ov_r);
        drop(ov_c);

        // Release one slot in the 0..64 bitmask range and one slot in the >= 64 tail.
        drop(held.swap_remove(65));
        drop(held.swap_remove(3));
        assert_eq!(large.retained_in_flight_count(), 64);
        assert_eq!(large.free_mask.load(Ordering::Relaxed), 1_u64 << 3);

        // Re-acquiring 2 slots reuses both the bitmask slot and the tail slot with zero overflow.
        let reuse_a = large.acquire();
        let reuse_b = large.acquire();
        assert_eq!(large.retained_in_flight_count(), 66);
        assert_eq!(large.overflow_allocation_count(), 1);
        assert_eq!(large.free_mask.load(Ordering::Relaxed), 0);

        drop(reuse_a);
        drop(reuse_b);
        drop(held);
        assert_eq!(large.retained_in_flight_count(), 0);
        assert_eq!(large.free_mask.load(Ordering::Relaxed), u64::MAX);
    }
}
