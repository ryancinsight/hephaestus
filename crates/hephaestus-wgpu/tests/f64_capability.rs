//! Test-only typed evidence for optional ShaderF64 conformance.
//! Preserve independent feature acquisition without hiding failed acquisition.

use hephaestus_core::{DeviceFeature, DevicePreference, HephaestusError};
use hephaestus_wgpu::WgpuDevice;

use super::contract_trace::contract_progress;

#[derive(Clone, Copy)]
pub(super) enum F64Contract {
    DenseVector,
    Dot,
    RetainedReduction,
}

impl F64Contract {
    fn name(self) -> &'static str {
        match self {
            Self::DenseVector => {
                "dense_vector_contracts::wgpu_satisfies_the_dense_vector_contract_f64"
            }
            Self::Dot => "dot_contracts::wgpu_satisfies_the_dot_contract_f64",
            Self::RetainedReduction => {
                "retained_reduction_contracts::wgpu_satisfies_the_retained_reduction_contract_f64"
            }
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::DenseVector | Self::RetainedReduction => "hephaestus-vector-f64",
            Self::Dot => "hephaestus-dot-f64",
        }
    }
}

fn required() -> bool {
    std::env::var_os("HEPHAESTUS_WGPU_REQUIRE_DEVICE").is_some()
        || std::env::var_os("HEPHAESTUS_METAL_REQUIRE_DEVICE").is_some()
}

/// Exactly one terminal observation per optional case; an acquisition error
/// is not a feature-unavailable result or evidence of numerical completion.
pub(super) fn run_f64_contract(case: F64Contract, assertions: impl FnOnce(&WgpuDevice)) {
    let name = case.name();
    let device = match WgpuDevice::try_with_device_preference_and_optional_device_features(
        case.label(),
        DevicePreference::HighPerformance,
        &[DeviceFeature::ShaderF64],
    ) {
        Ok(device) => device,
        Err(error) => {
            let kind = match &error {
                HephaestusError::AdapterUnavailable { .. } => "AdapterUnavailable",
                HephaestusError::DeviceUnavailable { .. } => "DeviceUnavailable",
                _ => "Other",
            };
            contract_progress(format_args!(
                "wgpu-contract f64 {name} acquisition_error kind={kind}"
            ));
            assert!(
                !required(),
                "F64 contract device acquisition failed: {error}"
            );
            return;
        }
    };
    let Some(adapter) = device.adapter_info() else {
        contract_progress(format_args!(
            "wgpu-contract f64 {name} acquisition_error kind=MissingIdentity"
        ));
        assert!(!required(), "F64 contract adapter identity unavailable");
        return;
    };
    let supported = device.supports_device_feature(DeviceFeature::ShaderF64);
    contract_progress(format_args!(
        "wgpu-contract f64 {name} acquired supported={supported} adapter={adapter:?}"
    ));
    if !supported {
        contract_progress(format_args!("wgpu-contract f64 {name} feature_unavailable"));
        return;
    }
    assertions(&device);
    // This marker is emitted strictly after the existing numerical assertions.
    contract_progress(format_args!("wgpu-contract f64 {name} numeric_complete"));
}
