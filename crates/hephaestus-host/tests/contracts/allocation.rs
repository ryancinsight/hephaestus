//! Host allocations follow the device error contract.

use hephaestus_core::{ComputeDevice, DeviceBuffer, HephaestusError};
use hephaestus_host::HostDevice;

/// One `f32` past the largest length whose byte size a `Vec` can hold.
const IMPOSSIBLE_LEN: usize = isize::MAX as usize / size_of::<f32>() + 1;

#[test]
fn an_impossible_length_is_a_typed_allocation_failure() {
    let device = HostDevice::new();
    for len in [IMPOSSIBLE_LEN, usize::MAX] {
        for refused in [
            device.alloc_zeroed::<f32>(len),
            device.alloc_uninitialized::<f32>(len),
        ] {
            assert!(
                matches!(refused, Err(HephaestusError::AllocationFailed { .. })),
                "a length of {len} must be refused as an allocation failure"
            );
        }
    }
}

#[test]
fn ordinary_allocations_are_zeroed_and_uploads_keep_their_values() {
    let device = HostDevice::new();
    for len in [0, 1, 1000] {
        for buffer in [
            device.alloc_zeroed::<f32>(len).expect("zeroed"),
            device
                .alloc_uninitialized::<f32>(len)
                .expect("uninitialized"),
        ] {
            assert_eq!(buffer.len(), len);
            assert!(buffer.read().iter().all(|cell| cell.to_bits() == 0));
        }
    }
    let values = [1.5_f32, -0.0, f32::MAX];
    let uploaded = device.upload(&values).expect("upload");
    assert_eq!(
        uploaded
            .read()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        values.map(f32::to_bits)
    );
}

#[test]
fn a_refused_allocation_is_a_typed_failure() {
    // Representable as a `Vec`, but past any 64-bit user address space, so the
    // allocator itself says no.
    #[cfg(target_pointer_width = "64")]
    assert!(matches!(
        HostDevice::new().alloc_zeroed::<f32>(1 << 60),
        Err(HephaestusError::AllocationFailed { .. })
    ));
}
