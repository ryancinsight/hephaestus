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
    let (Some(adapter), Some(adapter_features)) =
        (device.adapter_info(), device.adapter_features())
    else {
        contract_progress(format_args!(
            "wgpu-contract f64 {name} acquisition_error kind=MissingIdentity"
        ));
        assert!(!required(), "F64 contract adapter identity unavailable");
        return;
    };
    let advertised = adapter_features.contains(hephaestus_wgpu::wgpu::Features::SHADER_F64);
    let enabled = device.supports_device_feature(DeviceFeature::ShaderF64);
    // The optional-feature constructor must enable an advertised feature.
    // A mismatch is a device contract defect, not a capability skip.
    if advertised != enabled {
        contract_progress(format_args!(
            "wgpu-contract f64 {name} acquisition_error kind=FeatureContractMismatch"
        ));
        panic!("F64 adapter advertisement and enabled device feature differ");
    }
    contract_progress(format_args!(
        "wgpu-contract f64 {name} acquired advertised={advertised} enabled={enabled} adapter={adapter:?}"
    ));
    if !enabled {
        contract_progress(format_args!("wgpu-contract f64 {name} feature_unavailable"));
        return;
    }
    assertions(&device);
    // This marker is emitted strictly after the existing numerical assertions.
    contract_progress(format_args!("wgpu-contract f64 {name} numeric_complete"));
}
