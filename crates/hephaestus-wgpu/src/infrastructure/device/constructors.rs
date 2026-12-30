//! Fallible device-acquisition constructors.

use super::WgpuDevice;
use hephaestus_core::{DeviceFeature, DeviceLimits, DevicePreference, HephaestusError, Result};
use std::sync::Arc;

impl WgpuDevice {
    /// Acquire a default high-performance adapter and device.
    ///
    /// `label` becomes the wgpu device label. Uses
    /// [`wgpu::Limits::downlevel_defaults`]; for custom limits use
    /// [`try_default_with_limits`](Self::try_default_with_limits).
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    #[inline]
    pub fn try_default(label: &str) -> Result<Self> {
        Self::try_default_with_limits(label, wgpu::Limits::downlevel_defaults())
    }

    /// Acquire a default adapter and device with custom limits.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    #[inline]
    pub fn try_default_with_limits(label: &str, required_limits: wgpu::Limits) -> Result<Self> {
        Self::try_default_with_features_and_limits(label, wgpu::Features::empty(), required_limits)
    }

    /// Acquire a default adapter and device with custom features and limits.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_default_with_features_and_limits(
        label: &str,
        required_features: wgpu::Features,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        Self::try_default_with_adapter_features_and_limits(
            label,
            required_limits,
            wgpu::PowerPreference::HighPerformance,
            |_| required_features,
        )
    }

    /// Acquire a default adapter and device, enabling optional features only
    /// when the selected adapter reports support for them.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_default_with_optional_features_and_limits(
        label: &str,
        optional_features: wgpu::Features,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        Self::try_default_with_adapter_features_and_limits(
            label,
            required_limits,
            wgpu::PowerPreference::HighPerformance,
            |adapter| adapter.features() & optional_features,
        )
    }

    /// Acquire an adapter matching `device_preference`, enabling optional
    /// features only when the selected adapter reports support for them.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_with_device_preference_and_optional_features_and_limits(
        label: &str,
        device_preference: DevicePreference,
        optional_features: wgpu::Features,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        Self::try_with_power_preference_and_optional_features_and_limits(
            label,
            Self::wgpu_power_preference(device_preference),
            optional_features,
            required_limits,
        )
    }

    /// Acquire an adapter matching `device_preference`, enabling optional
    /// Hephaestus features only when the selected adapter reports support for
    /// them. Uses the backend's default WGPU limits.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_with_device_preference_and_optional_device_features(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
    ) -> Result<Self> {
        Self::try_with_device_preference_and_optional_features_and_limits(
            label,
            device_preference,
            Self::wgpu_features(optional_features),
            wgpu::Limits::default(),
        )
    }

    /// Acquire an adapter matching `device_preference` and require every
    /// requested Hephaestus device feature.
    ///
    /// Uses the backend's downlevel-default WGPU limits. Adapter selection
    /// returns a device failure when the selected adapter cannot create a device
    /// with the complete requested feature set; required features never drop.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter can be acquired.
    /// [`HephaestusError::DeviceUnavailable`] when the selected adapter cannot
    /// create a device with every requested feature.
    pub fn try_with_device_preference_and_required_device_features(
        label: &str,
        device_preference: DevicePreference,
        required_features: &[DeviceFeature],
    ) -> Result<Self> {
        Self::try_default_with_adapter_features_and_limits(
            label,
            wgpu::Limits::downlevel_defaults(),
            Self::wgpu_power_preference(device_preference),
            |_| Self::wgpu_features(required_features),
        )
    }

    /// Acquire an adapter matching `device_preference`, enabling optional
    /// Hephaestus features when supported and applying backend-neutral required
    /// compute limits.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_with_device_preference_and_optional_device_features_and_limits(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        Self::try_with_device_preference_and_optional_features_and_limits(
            label,
            device_preference,
            Self::wgpu_features(optional_features),
            Self::wgpu_limits_from_device_limits(required_limits),
        )
    }

    /// Acquire an adapter matching `power_preference`, enabling optional
    /// features only when the selected adapter reports support for them.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_with_power_preference_and_optional_features_and_limits(
        label: &str,
        power_preference: wgpu::PowerPreference,
        optional_features: wgpu::Features,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        Self::try_default_with_adapter_features_and_limits(
            label,
            required_limits,
            power_preference,
            |adapter| adapter.features() & optional_features,
        )
    }

    /// Acquire an adapter matching `device_preference`, deriving both required
    /// features and required limits from the selected adapter.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_with_device_preference_and_adapter_config(
        label: &str,
        device_preference: DevicePreference,
        select_features: impl Fn(&wgpu::Adapter) -> wgpu::Features,
        select_limits: impl Fn(&wgpu::Adapter) -> wgpu::Limits,
    ) -> Result<Self> {
        Self::try_with_power_preference_and_adapter_config(
            label,
            Self::wgpu_power_preference(device_preference),
            select_features,
            select_limits,
        )
    }

    /// Acquire an adapter matching `power_preference`, deriving both required
    /// features and required limits from the selected adapter.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no adapter exists on this
    /// host; [`HephaestusError::DeviceUnavailable`] when device creation fails.
    pub fn try_with_power_preference_and_adapter_config(
        label: &str,
        power_preference: wgpu::PowerPreference,
        select_features: impl Fn(&wgpu::Adapter) -> wgpu::Features,
        select_limits: impl Fn(&wgpu::Adapter) -> wgpu::Limits,
    ) -> Result<Self> {
        Self::try_default_with_adapter_config(
            label,
            power_preference,
            select_features,
            select_limits,
        )
    }

    /// Enumerate adapters and create devices for those accepted by
    /// `accept_adapter`, deriving each device descriptor from the selected
    /// adapter.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::DeviceUnavailable`] when logical-device creation
    /// fails for any accepted adapter.
    pub fn try_enumerate_with_adapter_config(
        label_prefix: &str,
        max_devices: usize,
        accept_adapter: impl Fn(&wgpu::AdapterInfo) -> bool,
        select_features: impl Fn(&wgpu::Adapter) -> wgpu::Features,
        select_limits: impl Fn(&wgpu::Adapter) -> wgpu::Limits,
    ) -> Result<Vec<Self>> {
        Self::try_enumerate_with_adapter_config_and_rank(
            label_prefix,
            max_devices,
            accept_adapter,
            select_features,
            select_limits,
            |_| 0,
        )
    }

    pub(super) fn wgpu_backends_from_env() -> wgpu::Backends {
        wgpu::Backends::from_env().unwrap_or_else(wgpu::Instance::enabled_backend_features)
    }

    fn backend_priority_rank(backend: wgpu::Backend) -> u8 {
        match backend {
            wgpu::Backend::Metal => 0,
            wgpu::Backend::Vulkan => 1,
            wgpu::Backend::Dx12 => 2,
            wgpu::Backend::Gl => 3,
            wgpu::Backend::BrowserWebGpu => 4,
            wgpu::Backend::Noop => 5,
        }
    }

    pub(super) fn adapters_refer_to_same_device(
        a: &wgpu::AdapterInfo,
        b: &wgpu::AdapterInfo,
    ) -> bool {
        let a_pci = a.device_pci_bus_id.trim();
        let b_pci = b.device_pci_bus_id.trim();
        if !a_pci.is_empty() && !b_pci.is_empty() {
            return a_pci.eq_ignore_ascii_case(b_pci);
        }
        // Two adapters on the same graphics API without matching PCI bus IDs
        // represent distinct physical GPUs (e.g. dual Intel Arc or dual RTX on Vulkan).
        if a.backend == b.backend {
            return false;
        }
        a.vendor == b.vendor
            && a.device == b.device
            && a.device_type == b.device_type
            && a.name.trim().eq_ignore_ascii_case(b.name.trim())
    }

    pub(super) fn deduplicate_wgpu_adapters(adapters: Vec<wgpu::Adapter>) -> Vec<wgpu::Adapter> {
        let mut selected: Vec<wgpu::Adapter> = Vec::with_capacity(adapters.len());
        for adapter in adapters {
            let info = adapter.get_info();
            let existing = selected
                .iter()
                .position(|other| Self::adapters_refer_to_same_device(&other.get_info(), &info));
            match existing {
                Some(idx) => {
                    if Self::backend_priority_rank(info.backend)
                        < Self::backend_priority_rank(selected[idx].get_info().backend)
                    {
                        selected[idx] = adapter;
                    }
                }
                None => selected.push(adapter),
            }
        }
        selected
    }

    /// Enumerate backend-neutral identity metadata for every deduplicated WGPU
    /// adapter visible on this host without creating logical devices.
    #[must_use]
    pub fn enumerate_adapter_infos() -> Vec<hephaestus_core::DeviceInfo> {
        let backends = Self::wgpu_backends_from_env();
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let adapters = Self::deduplicate_wgpu_adapters(moirai_executor::block_on(
            instance.enumerate_adapters(backends),
        ));
        adapters
            .iter()
            .filter(|a| !matches!(a.get_info().backend, wgpu::Backend::BrowserWebGpu))
            .enumerate()
            .map(|(ordinal, adapter)| {
                Self::device_info_from_adapter_info(&adapter.get_info(), ordinal)
            })
            .collect()
    }

    /// Enumerate architecture-neutral [`hephaestus_core::DeviceProfile`]
    /// snapshots (identity, Themis GPU topology, memory domain, dispatch
    /// profile, and reported limits) for every deduplicated WGPU adapter
    /// visible on this host without creating logical devices.
    #[must_use]
    pub fn enumerate_device_profiles() -> Vec<hephaestus_core::DeviceProfile> {
        let backends = Self::wgpu_backends_from_env();
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let adapters = Self::deduplicate_wgpu_adapters(moirai_executor::block_on(
            instance.enumerate_adapters(backends),
        ));
        adapters
            .iter()
            .filter(|a| !matches!(a.get_info().backend, wgpu::Backend::BrowserWebGpu))
            .enumerate()
            .map(|(ordinal, adapter)| {
                let info = Self::device_info_from_adapter_info(&adapter.get_info(), ordinal);
                let topology = Some(hephaestus_core::AcceleratorTopology::Gpu(
                    Self::topology_from_adapter(adapter),
                ));
                let memory =
                    hephaestus_core::MemoryProfile::from_device_info(&info, topology.as_ref());
                let dispatch =
                    hephaestus_core::DispatchProfile::from_device_info(&info, topology.as_ref());
                let limits = Some(Self::device_limits_from_wgpu(&adapter.limits()));
                hephaestus_core::DeviceProfile {
                    info,
                    topology,
                    memory,
                    dispatch,
                    limits,
                }
            })
            .collect()
    }

    /// Acquire one WGPU adapter from the requested hardware vendor (e.g.
    /// [`hephaestus_core::DeviceVendor::Intel`] for Arc or UHD/Iris GPUs,
    /// [`hephaestus_core::DeviceVendor::Amd`] for Radeon GPUs, or
    /// [`hephaestus_core::DeviceVendor::Nvidia`] for GeForce/RTX GPUs).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::AdapterUnavailable`] when no matching adapter
    /// satisfies the vendor, preference, and limit constraints.
    pub fn try_with_vendor(
        label: &str,
        vendor: hephaestus_core::DeviceVendor,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        let config = hephaestus_core::SystemDiscoveryConfig::gpus_only()
            .with_label_prefix(label)
            .with_preference(device_preference)
            .with_optional_features(optional_features.to_vec())
            .with_required_limits(required_limits)
            .with_vendors(vec![vendor])
            .with_max_devices_per_backend(1);
        let (mut devices, _, notes) = Self::try_enumerate_system_devices(&config, None);
        devices
            .pop()
            .ok_or_else(|| HephaestusError::AdapterUnavailable {
                message: if notes.is_empty() {
                    format!("no WGPU adapter found for vendor {vendor}")
                } else {
                    format!(
                        "no WGPU adapter found for vendor {vendor}: {}",
                        notes.join("; ")
                    )
                },
            })
    }

    /// Acquire one WGPU adapter matching both a hardware vendor and execution
    /// class (for example `Intel` + `DiscreteGpu` for Intel Arc, or `Intel` +
    /// `IntegratedGpu` for an Intel iGPU alongside a discrete NVIDIA GPU).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::AdapterUnavailable`] when no matching adapter
    /// satisfies the vendor, kind, and limit constraints.
    pub fn try_with_vendor_and_kind(
        label: &str,
        vendor: hephaestus_core::DeviceVendor,
        kind: hephaestus_core::DeviceKind,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        let config = hephaestus_core::SystemDiscoveryConfig::gpus_only()
            .with_label_prefix(label)
            .with_optional_features(optional_features.to_vec())
            .with_required_limits(required_limits)
            .with_vendors(vec![vendor])
            .with_kinds(vec![kind])
            .with_software_gpus(kind == hephaestus_core::DeviceKind::SoftwareGpu)
            .with_max_devices_per_backend(1);
        let (mut devices, _, notes) = Self::try_enumerate_system_devices(&config, None);
        devices
            .pop()
            .ok_or_else(|| HephaestusError::AdapterUnavailable {
                message: if notes.is_empty() {
                    format!("no WGPU {kind} adapter found for vendor {vendor}")
                } else {
                    format!(
                        "no WGPU {kind} adapter found for vendor {vendor}: {}",
                        notes.join("; ")
                    )
                },
            })
    }

    /// Enumerate and acquire deduplicated WGPU devices matching `config`.
    ///
    /// When `native_claims` is provided, portable adapters corresponding to
    /// already-acquired native CUDA or ROCm devices are skipped and counted in
    /// the returned deduplication count. Per-adapter limit or creation failures
    /// are recorded in the returned diagnostics list so healthy GPUs remain
    /// usable.
    #[must_use]
    pub fn try_enumerate_system_devices(
        config: &hephaestus_core::SystemDiscoveryConfig,
        mut native_claims: Option<&mut hephaestus_core::NativeDeviceClaims>,
    ) -> (Vec<Self>, usize, Vec<String>) {
        let cap = config.max_devices_per_backend.unwrap_or(usize::MAX);
        if cap == 0 {
            return (Vec::new(), 0, Vec::new());
        }

        let backends = Self::wgpu_backends_from_env();
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let mut adapters = Self::deduplicate_wgpu_adapters(moirai_executor::block_on(
            instance.enumerate_adapters(backends),
        ));
        adapters
            .retain(|adapter| !matches!(adapter.get_info().backend, wgpu::Backend::BrowserWebGpu));
        adapters.sort_by_key(|adapter| {
            Self::adapter_preference_rank(adapter.get_info().device_type, config.device_preference)
        });

        let mut devices = Vec::new();
        let mut deduplicated = 0_usize;
        let mut notes = Vec::new();
        let requested_features = Self::wgpu_features(&config.optional_features);
        let required_limits = config
            .required_limits
            .map(Self::wgpu_limits_from_device_limits);

        for (ordinal, adapter) in adapters.into_iter().enumerate() {
            let info = adapter.get_info();
            let device_info = Self::device_info_from_adapter_info(&info, ordinal);
            if !config.accepts(&device_info) {
                continue;
            }
            if let Some(claims) = native_claims.as_deref_mut()
                && claims.claim_matching_portable(&device_info)
            {
                deduplicated += 1;
                notes.push(format!(
                    "deduplicated WGPU adapter {:?} (already claimed by native backend)",
                    info.name
                ));
                continue;
            }
            let adapter_limits = adapter.limits();
            let limits = required_limits
                .clone()
                .unwrap_or_else(wgpu::Limits::downlevel_defaults);
            if !limits.check_limits(&adapter_limits) {
                notes.push(format!(
                    "skipped WGPU adapter {:?}: does not meet required limits",
                    info.name
                ));
                continue;
            }
            let label = format!("{}: {}", config.label_prefix, info.name);
            let features = adapter.features() & requested_features;
            match Self::try_from_adapter_with_features_and_limits(
                &label, &adapter, features, limits,
            ) {
                Ok(device) => {
                    devices.push(device.with_backend_ordinal(ordinal));
                    if devices.len() >= cap {
                        break;
                    }
                }
                Err(error) => {
                    notes.push(format!(
                        "skipped WGPU adapter {:?}: device creation failed ({error})",
                        info.name
                    ));
                }
            }
        }

        (devices, deduplicated, notes)
    }

    pub(super) fn try_enumerate_with_adapter_config_and_rank(
        label_prefix: &str,
        max_devices: usize,
        accept_adapter: impl Fn(&wgpu::AdapterInfo) -> bool,
        select_features: impl Fn(&wgpu::Adapter) -> wgpu::Features,
        select_limits: impl Fn(&wgpu::Adapter) -> wgpu::Limits,
        rank_adapter: impl Fn(&wgpu::AdapterInfo) -> u8,
    ) -> Result<Vec<Self>> {
        if max_devices == 0 {
            return Ok(Vec::new());
        }

        let backends = Self::wgpu_backends_from_env();
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends;
        let instance = wgpu::Instance::new(desc);
        let mut devices = Vec::new();
        let mut adapters = Self::deduplicate_wgpu_adapters(moirai_executor::block_on(
            instance.enumerate_adapters(backends),
        ));
        adapters.retain(|adapter| accept_adapter(&adapter.get_info()));
        adapters.sort_by_key(|adapter| rank_adapter(&adapter.get_info()));

        for (ordinal, adapter) in adapters.into_iter().enumerate() {
            let info = adapter.get_info();
            let label = format!("{label_prefix}: {}", info.name);
            let required_features = select_features(&adapter);
            let required_limits = select_limits(&adapter);
            if !required_limits.check_limits(&adapter.limits()) {
                continue;
            }
            devices.push(
                Self::try_from_adapter_with_features_and_limits(
                    &label,
                    &adapter,
                    required_features,
                    required_limits,
                )?
                .with_backend_ordinal(ordinal),
            );

            if devices.len() >= max_devices {
                break;
            }
        }

        Ok(devices)
    }

    /// Acquire one Metal-backed adapter matching `device_preference`, enabling
    /// optional features only when supported and enforcing backend-neutral
    /// compute limits.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no Metal adapter can satisfy
    /// the request; [`HephaestusError::DeviceUnavailable`] when logical-device
    /// creation fails.
    pub fn try_metal_with_device_preference_and_optional_device_features_and_limits(
        label: &str,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Self> {
        Self::try_enumerate_metal_with_optional_device_features_and_limits(
            label,
            1,
            device_preference,
            optional_features,
            required_limits,
        )
        .and_then(|mut devices| {
            devices
                .pop()
                .ok_or_else(|| HephaestusError::AdapterUnavailable {
                    message: "No compatible Metal GPU adapter or device could be acquired."
                        .to_string(),
                })
        })
    }

    /// Acquire up to `max_devices` Metal-backed devices with optional features
    /// and backend-neutral required limits.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::DeviceUnavailable`] when logical-device creation
    /// fails for an enumerated Metal adapter.
    pub fn try_enumerate_metal_with_optional_device_features_and_limits(
        label_prefix: &str,
        max_devices: usize,
        device_preference: DevicePreference,
        optional_features: &[DeviceFeature],
        required_limits: DeviceLimits,
    ) -> Result<Vec<Self>> {
        Self::try_enumerate_with_adapter_config_and_rank(
            label_prefix,
            max_devices,
            |info| matches!(info.backend, wgpu::Backend::Metal),
            |adapter| adapter.features() & Self::wgpu_features(optional_features),
            |_| Self::wgpu_limits_from_device_limits(required_limits),
            |info| Self::adapter_preference_rank(info.device_type, device_preference),
        )
    }

    /// Create a device from a caller-selected adapter, enabling optional
    /// features only when that adapter reports support for them.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::DeviceUnavailable`] when logical-device creation
    /// fails for the supplied adapter.
    pub fn try_from_adapter_with_optional_features_and_limits(
        label: &str,
        adapter: &wgpu::Adapter,
        optional_features: wgpu::Features,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        let required_features = adapter.features() & optional_features;
        Self::try_from_adapter_with_features_and_limits(
            label,
            adapter,
            required_features,
            required_limits,
        )
    }

    /// Create a device from a caller-selected adapter with exact required
    /// features.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::DeviceUnavailable`] when logical-device creation
    /// fails for the supplied adapter.
    pub fn try_from_adapter_with_features_and_limits(
        label: &str,
        adapter: &wgpu::Adapter,
        required_features: wgpu::Features,
        required_limits: wgpu::Limits,
    ) -> Result<Self> {
        let (device, queue) =
            moirai_executor::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some(label),
                required_features,
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            }))
            .map_err(|error| HephaestusError::DeviceUnavailable {
                message: error.to_string(),
            })?;
        Ok(Self::new(Arc::new(device), Arc::new(queue)).with_adapter_metadata(adapter))
    }

    fn try_default_with_adapter_features_and_limits(
        label: &str,
        required_limits: wgpu::Limits,
        power_preference: wgpu::PowerPreference,
        select_features: impl Fn(&wgpu::Adapter) -> wgpu::Features,
    ) -> Result<Self> {
        Self::try_default_with_adapter_config(label, power_preference, select_features, move |_| {
            required_limits.clone()
        })
    }

    /// Acquire a default adapter and device, specifically targeting the Metal backend.
    ///
    /// # Errors
    ///
    /// [`HephaestusError::AdapterUnavailable`] when no Metal adapter can be acquired.
    pub fn try_metal(label: &str) -> Result<Self> {
        Self::try_metal_with_device_preference_and_optional_device_features_and_limits(
            label,
            DevicePreference::HighPerformance,
            &[],
            Self::downlevel_device_limits(),
        )
    }
}
