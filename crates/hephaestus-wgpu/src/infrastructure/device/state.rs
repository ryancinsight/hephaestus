//! Acquired device state with shared caches and provider-owned transient pools.

use super::batch::BatchState;
use super::cache::{FusionPipelineCache, PipelineCache};
use super::retention::StagingPoolAccounting;
use crate::infrastructure::bind_group_cache::BindGroupCache;
use crate::infrastructure::pool::{MapCompletionPool, PoolBuffer};
use crate::infrastructure::storage_pool::StorageSlabPool;
use moirai_sync::ShardedResourcePool;
use std::sync::{Arc, Mutex};

/// An acquired wgpu device + queue pair.
///
/// Clones share the device, caches and transient pools. This is the authoritative
/// adapter/device acquisition for Atlas wgpu consumers; apollo's
/// `apollo-wgpu-helpers` delegates here instead of carrying its own copy.
#[derive(Clone, Debug)]
pub struct WgpuDevice {
    pub(super) device: Arc<wgpu::Device>,
    pub(super) queue: Arc<wgpu::Queue>,
    pub(super) adapter_info: Option<wgpu::AdapterInfo>,
    pub(super) adapter_features: Option<wgpu::Features>,
    pub(super) adapter_limits: Option<wgpu::Limits>,
    pub(super) enabled_limits: Arc<wgpu::Limits>,
    pub(super) enabled_features: wgpu::Features,
    pub(super) backend: wgpu::Backend,
    pub(super) uniform_offset_alignment: usize,
    pub(super) topology: Option<Arc<themis::GpuTopology>>,
    pub(super) device_info: Option<Arc<hephaestus_core::DeviceInfo>>,
    pub(crate) pipeline_cache: PipelineCache,
    pub(crate) fusion_pipeline_cache: FusionPipelineCache,
    pub(crate) ir_pipeline_cache: Arc<crate::application::ir_dispatch::WgpuIrPipelineCache>,
    pub(crate) bind_group_cache: Arc<BindGroupCache>,
    pub(super) staging_pool: Arc<ShardedResourcePool<PoolBuffer>>,
    pub(super) uniform_pool: Arc<ShardedResourcePool<PoolBuffer>>,
    pub(super) uniform_arena_pool: Arc<Mutex<Vec<wgpu::Buffer>>>,
    pub(super) scratch_pool: Arc<Mutex<Vec<wgpu::Buffer>>>,
    pub(super) storage_pool: Arc<StorageSlabPool>,
    pub(super) map_completion_pool: Arc<MapCompletionPool>,
    pub(super) staging_accounting: Arc<StagingPoolAccounting>,
    pub(super) batch_state: Arc<BatchState>,
}
