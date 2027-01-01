//! WGPU instantiation of the shared retained-reduction conformance clauses.
//!
//! The assertions live once in `hephaestus-conformance`, generic over
//! [`hephaestus_core::ComputeDevice`] and [`hephaestus_core::DenseVectorOps`];
//! this file only supplies the device and the backend's seam value per scalar.

use hephaestus_conformance::assert_retained_reduction_contract;
use hephaestus_wgpu::WgpuVectorOps;

use super::f64_capability::{F64Contract, run_f64_contract};

pub(super) fn wgpu_satisfies_the_retained_reduction_contract() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let ops = WgpuVectorOps::<f32>::new(&device).expect("vector kernels compile");
    assert_retained_reduction_contract(&device, &ops);
}

pub(super) fn wgpu_satisfies_the_retained_reduction_contract_f64() {
    run_f64_contract(F64Contract::RetainedReduction, |device| {
        let ops = WgpuVectorOps::<f64>::new(device).expect("vector kernels compile");
        assert_retained_reduction_contract(device, &ops);
    });
}
