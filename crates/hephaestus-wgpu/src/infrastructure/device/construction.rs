//! Device construction and adapter metadata.

use super::batch::{ARENA_POOL_MAX_BUFFERS, BatchState, SCRATCH_POOL_MAX_BUFFERS};
use super::{
    STAGING_POOL_MAX_BUFFERS, STAGING_POOL_MAX_BYTES, StagingPoolAccounting,
    UNIFORM_POOL_MAX_BUFFERS, UNIFORM_POOL_MAX_BYTES, WgpuDevice,
};
use crate::infrastructure::bind_group_cache::BindGroupCache;
use crate::infrastructure::pool::MapCompletionPool;
use crate::infrastructure::storage_pool::StorageSlabPool;
use hephaestus_core::{HephaestusError, Result};
use moirai_sync::ShardedResourcePool;
use std::sync::{Arc, Mutex};

impl WgpuDevice {
    /// Wrap an existing device and queue.
    ///
    /// No adapter is available on this path, so no topology snapshot is
    /// reported ([`topology`](Self::topology) returns `None`); the
    /// `try_default*` acquisition paths capture one from the adapter.
    ///
    /// Construction is infallible because the caller already owns a valid
    /// WGPU device and queue pair.
    #[must_use]
    #[inline]
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let limits = device.limits();
        let enabled_features = device.features();
        let backend = device.adapter_info().backend;
        let min_align = usize::try_from(limits.min_uniform_buffer_offset_alignment).unwrap_or(16);
        let copy_align = usize::try_from(wgpu::COPY_BUFFER_ALIGNMENT).unwrap_or(4);
        let uniform_offset_alignment = min_align
            .max(16)
            .checked_next_multiple_of(copy_align)
            .unwrap_or(256);
        Self {
            device,
            queue,
            adapter_info: None,
            adapter_features: None,
            adapter_limits: None,
            enabled_limits: Arc::new(limits),
            enabled_features,
            backend,
            uniform_offset_alignment,
            topology: None,
            device_info: None,
            pipeline_cache: Arc::new(moirai_sync::sync::ConcurrentHashMap::new()),
            fusion_pipeline_cache: Arc::new(super::BoundedFusionPipelineCache::new()),
            ir_pipeline_cache: Arc::new(crate::application::ir_dispatch::WgpuIrPipelineCache::new()),
            bind_group_cache: Arc::new(BindGroupCache::new()),
            staging_pool: Arc::new(ShardedResourcePool::new(
                STAGING_POOL_MAX_BUFFERS,
                STAGING_POOL_MAX_BYTES,
            )),
            staging_accounting: Arc::new(StagingPoolAccounting::new()),
            uniform_pool: Arc::new(ShardedResourcePool::new(
                UNIFORM_POOL_MAX_BUFFERS,
                UNIFORM_POOL_MAX_BYTES,
            )),
            uniform_arena_pool: Arc::new(Mutex::new(Vec::with_capacity(ARENA_POOL_MAX_BUFFERS))),
            scratch_pool: Arc::new(Mutex::new(Vec::with_capacity(SCRATCH_POOL_MAX_BUFFERS))),
            storage_pool: Arc::new(StorageSlabPool::new()),
            // One completion slot per retained staging buffer: retaining more
            // callback state cannot improve the staging pool's warm capacity.
            map_completion_pool: Arc::new(MapCompletionPool::new(STAGING_POOL_MAX_BUFFERS)),
            batch_state: Arc::new(BatchState::default()),
        }
    }

    /// Build a themis topology snapshot from the adapter (atlas ADR 0002:
    /// hephaestus is the provider; themis stays stateless law).
    ///
    /// wgpu deliberately abstracts hardware topology, so only what the API
    /// reports is filled: subgroup (warp/wavefront) width from adapter
    /// limits, and the memory tier inferred from the device type
    /// (integrated GPUs share host DRAM; discrete devices report the
    /// technology-unspecified `Device` tier because wgpu does not expose
    /// HBM-vs-GDDR). Every other capacity is zero per the themis
    /// "unreported fields are zero, never fabricated" contract — the CUDA
    /// backend fills the full set from device attributes.
    pub(super) fn topology_from_adapter(adapter: &wgpu::Adapter) -> themis::GpuTopology {
        let info = adapter.get_info();
        let memory_tier = match info.device_type {
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu => themis::MemoryTier::Dram,
            _ => themis::MemoryTier::Device,
        };
        // WebGPU exposes no SM/register/memory introspection: those
        // capacities are unreported (`None` by type), never fabricated.
        themis::GpuTopology::from_provider(themis::GpuDeviceProperties {
            compute_units: None,
            warp_width: core::num::NonZeroU32::new(info.subgroup_min_size),
            max_threads_per_unit: None,
            registers_per_unit: None,
            shared_mem_per_unit_bytes: None,
            l2_bytes: None,
            memory_tier,
            memory_bytes: None,
        })
    }

    pub(super) fn device_tier(hint: themis::PlacementHint) -> Result<themis::MemoryTier> {
        let tier = match hint {
            themis::PlacementHint::Tier(tier) => tier,
            _ => themis::MemoryTier::Device,
        };
        if tier == themis::MemoryTier::Device {
            Ok(tier)
        } else {
            Err(HephaestusError::AllocationFailed {
                message: format!(
                    "WGPU cannot guarantee requested memory tier {tier:?}; use Device placement"
                ),
            })
        }
    }

    pub(crate) fn device_info_from_adapter_info(
        info: &wgpu::AdapterInfo,
        backend_ordinal: usize,
    ) -> hephaestus_core::DeviceInfo {
        let vendor = hephaestus_core::DeviceVendor::classify(info.vendor, &info.name);
        let kind = if matches!(info.device_type, wgpu::DeviceType::Cpu)
            || hephaestus_core::is_software_adapter_name(&info.name, vendor)
        {
            hephaestus_core::DeviceKind::SoftwareGpu
        } else {
            match info.device_type {
                wgpu::DeviceType::DiscreteGpu => hephaestus_core::DeviceKind::DiscreteGpu,
                wgpu::DeviceType::IntegratedGpu => hephaestus_core::DeviceKind::IntegratedGpu,
                wgpu::DeviceType::VirtualGpu => hephaestus_core::DeviceKind::VirtualGpu,
                wgpu::DeviceType::Other | wgpu::DeviceType::Cpu => {
                    hephaestus_core::DeviceKind::Other
                }
            }
        };
        let driver = {
            let backend_name = format!("{:?}", info.backend);
            if info.driver.is_empty() {
                backend_name
            } else if info.driver_info.is_empty() {
                format!("{backend_name} ({})", info.driver)
            } else {
                format!("{backend_name} ({} {})", info.driver, info.driver_info)
            }
        };
        hephaestus_core::DeviceInfo {
            backend: "wgpu",
            name: info.name.clone(),
            vendor,
            vendor_id: (info.vendor != 0).then_some(info.vendor),
            device_id: (info.device != 0).then_some(info.device),
            kind,
            pci_bus_id: hephaestus_core::PciBusId::parse(&info.device_pci_bus_id),
            backend_ordinal,
            driver: Some(driver),
        }
    }

    pub(super) fn with_adapter_metadata(mut self, adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        self.backend = info.backend;
        self.topology = Some(Arc::new(Self::topology_from_adapter(adapter)));
        self.device_info = Some(Arc::new(Self::device_info_from_adapter_info(&info, 0)));
        self.adapter_info = Some(info);
        self.adapter_features = Some(adapter.features());
        self.adapter_limits = Some(adapter.limits());
        self
    }

    pub(super) fn with_backend_ordinal(mut self, backend_ordinal: usize) -> Self {
        if let Some(info) = &self.adapter_info {
            self.device_info = Some(Arc::new(Self::device_info_from_adapter_info(
                info,
                backend_ordinal,
            )));
        }
        self
    }

    /// Backend-neutral hardware identity metadata for this WGPU device.
    #[must_use]
    pub fn device_info(&self) -> hephaestus_core::DeviceInfo {
        self.device_info
            .as_deref()
            .cloned()
            .unwrap_or_else(|| hephaestus_core::DeviceInfo::minimal("wgpu"))
    }

    /// The adapter metadata captured at acquisition, when available.
    ///
    /// `None` when the device was wrapped via [`new`](Self::new) (no adapter
    /// to report from).
    #[must_use]
    #[inline]
    pub fn adapter_info(&self) -> Option<&wgpu::AdapterInfo> {
        self.adapter_info.as_ref()
    }

    /// The adapter features captured at acquisition, when available.
    ///
    /// `None` when the device was wrapped via [`new`](Self::new) (no adapter
    /// to report from).
    #[must_use]
    #[inline]
    pub const fn adapter_features(&self) -> Option<wgpu::Features> {
        self.adapter_features
    }

    /// The adapter limits captured at acquisition, when available.
    ///
    /// `None` when the device was wrapped via [`new`](Self::new) (no adapter
    /// to report from).
    #[must_use]
    #[inline]
    pub fn adapter_limits(&self) -> Option<&wgpu::Limits> {
        self.adapter_limits.as_ref()
    }

    /// The device topology snapshot captured at acquisition, when available.
    ///
    /// `None` when the device was wrapped via [`new`](Self::new) (no adapter
    /// to report from).
    #[must_use]
    #[inline]
    pub fn topology(&self) -> Option<&themis::GpuTopology> {
        self.topology.as_deref()
    }
}
