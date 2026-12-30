use hephaestus_core::{
    ComputeDeviceAcquisition, ComputeDeviceCapabilities, DeviceFeature, DeviceKind, DeviceLimits,
    DevicePreference, Result,
};

use super::device::RocmDevice;

fn preference_rank(device: &RocmDevice, preference: DevicePreference) -> (u8, u64) {
    let kind_rank = match (preference, device.device_info().kind) {
        (DevicePreference::HighPerformance, DeviceKind::DiscreteGpu)
        | (DevicePreference::LowPower, DeviceKind::IntegratedGpu) => 0,
        (DevicePreference::HighPerformance, DeviceKind::IntegratedGpu)
        | (DevicePreference::LowPower, DeviceKind::DiscreteGpu) => 1,
        _ => 2,
    };
    let weight = device
        .device_info()
        .relative_compute_weight(device.topology(), Some(&device.device_limits()));
    (kind_rank, u64::MAX - weight)
}

impl ComputeDeviceAcquisition for RocmDevice {
    fn try_acquire_device(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        let mut devices = Self::try_acquire_devices(
            label,
            1,
            device_preference,
            optional_features,
            required_limits,
        )?;
        devices
            .pop()
            .ok_or_else(|| hephaestus_core::HephaestusError::AdapterUnavailable {
                message: "no ROCm device satisfied the requested limits".to_owned(),
            })
    }

    fn try_acquire_devices(
        _label_prefix: &str,
        max_devices: usize,
        device_preference: DevicePreference,
        _optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        if max_devices == 0 {
            return Ok(Vec::new());
        }
        let count = Self::device_count()?;
        let mut devices = Vec::with_capacity(count);
        for ordinal in 0..count {
            let Ok(device) = Self::try_with_ordinal(ordinal) else {
                continue;
            };
            if Self::require_limits(device.device_limits(), required_limits).is_ok() {
                devices.push(device);
            }
        }
        devices.sort_by_key(|d| preference_rank(d, device_preference));
        devices.truncate(max_devices);
        Ok(devices)
    }
}
