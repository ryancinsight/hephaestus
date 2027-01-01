//! Test-only accounting at the synchronous WGPU buffer request boundary.
//! These are requested descriptor bytes, not the driver's physical allocation
//! bytes or process/device peak memory.
use std::cell::Cell;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct BufferRequests {
    pub(crate) count: u64,
    pub(crate) bytes: u64,
}

thread_local! {
    static ACTIVE: Cell<Option<BufferRequests>> = const { Cell::new(None) };
}

pub(super) fn record(size: u64) {
    ACTIVE.with(|active| {
        if let Some(mut counts) = active.get() {
            counts.count = counts.count.checked_add(1).expect("request count overflow");
            counts.bytes = counts
                .bytes
                .checked_add(size)
                .expect("request bytes overflow");
            active.set(Some(counts));
        }
    });
}

struct Reset;

impl Drop for Reset {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(None));
    }
}

/// Isolated on the invoking thread, including unwind cleanup. The QR code
/// invokes allocate_buffer synchronously, including its staging readback.
pub(crate) fn measure<T>(work: impl FnOnce() -> T) -> (T, BufferRequests) {
    ACTIVE.with(|active| {
        assert!(active.get().is_none(), "nested allocation qualification");
        active.set(Some(BufferRequests::default()));
    });
    let _reset = Reset;
    let output = work();
    let counts = ACTIVE.with(|active| active.get().expect("active qualification"));
    (output, counts)
}
