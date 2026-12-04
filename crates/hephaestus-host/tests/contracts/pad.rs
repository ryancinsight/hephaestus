//! Host instantiation of the shared padding conformance clauses.
//!
//! `HostPadOps` delegates to `leto::pad` directly (ADR 0046 §5's CPU
//! reference pair), so this suite doubles as the oracle every accelerator's
//! differential test compares against.

use hephaestus_conformance::assert_pad_contract;
use hephaestus_core::{ComputeDevice, PadOps, StridedView};
use hephaestus_host::{HostDevice, HostPadOps};
use leto::Layout;

#[test]
fn host_satisfies_the_pad_contract() {
    assert_pad_contract::<_, _, i32>(&HostDevice::new(), &HostPadOps);
    assert_pad_contract::<_, _, f32>(&HostDevice::new(), &HostPadOps);
}

#[test]
fn aliased_pad_uses_the_original_input_values() {
    let device = HostDevice::new();
    let buffer = device.upload(&[10_i32, 20, 30, 40, 50]).expect("upload");
    let input = Layout::try_new([3], [1], 1).expect("offset input");
    let output = Layout::c_contiguous([5]).expect("output layout");
    HostPadOps
        .pad_into(
            &device,
            StridedView::new(&buffer, &input),
            [(2, 0)],
            -1,
            StridedView::new(&buffer, &output),
        )
        .expect("aliased pad");
    assert_eq!(
        device.download_owned(&buffer).expect("download"),
        [-1, -1, 20, 30, 40]
    );
}
