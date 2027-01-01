//! WGPU instantiation of the shared inner-product conformance clauses.
//!
//! The assertions live once in `hephaestus-conformance`, generic over
//! [`hephaestus_core::ComputeDevice`] and [`hephaestus_core::DotOps`];
//! this file only supplies the device and the backend's seam value.

use hephaestus_conformance::{assert_dot_contract, assert_dot_special_float_values};
use hephaestus_wgpu::WgpuDotOps;

use super::f64_capability::{F64Contract, run_f64_contract};

pub(super) fn wgpu_satisfies_the_dot_contract() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    assert_dot_contract::<_, _, i32>(&device, &WgpuDotOps);
    assert_dot_contract::<_, _, f32>(&device, &WgpuDotOps);
    assert_dot_special_float_values(&device, &WgpuDotOps);
}

pub(super) fn wgpu_satisfies_the_dot_contract_f64() {
    run_f64_contract(F64Contract::Dot, |device| {
        assert_dot_contract::<_, _, f64>(device, &WgpuDotOps);
    });
}
