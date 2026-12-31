//! Heterogeneous multi-accelerator pipeline routing across CPUs, discrete
//! and integrated GPUs, virtual/software GPUs, NPUs, TPUs, FPGAs, DSPs, and
//! custom AI ASICs.
//!
//! Composes directly with Hephaestus's existing substrate seams without
//! duplicating state:
//! - **Themis** topology and locality metadata via [`DeviceProfile`](crate::DeviceProfile) and
//!   [`TransferPlan`](crate::TransferPlan) (including explicit NVLink/xGMI/ICI/CXL peer links and
//!   same-vendor TPU/ASIC meshes).
//! - **Mnemosyne** domain-scoped pressure via [`MemoryRegulator`](crate::MemoryRegulator), ensuring
//!   unified-memory pools (`HOST_UNIFIED`) shed load atomically across CPU,
//!   iGPU, NPU, and DSP devices.
//! - **Moirai** telemetry adaptation and failure cooldown via
//!   [`AdaptiveDispatchRegulator`](crate::AdaptiveDispatchRegulator).
//!
//! Routing policies ([`ThroughputPolicy`](crate::ThroughputPolicy),
//! [`LowLatencyPolicy`](crate::LowLatencyPolicy),
//! [`LowPowerPolicy`](crate::LowPowerPolicy),
//! [`LocalityFirstPolicy`](crate::LocalityFirstPolicy)) are zero-sized types (ZSTs)
//! monomorphized through [`RoutingPolicy`](crate::RoutingPolicy) for zero dynamic-dispatch overhead.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::domain::accelerator_profile::{
    DeviceProfile, ExecutionModel, InterconnectKind, LaunchOverhead, PrecisionSet, TransferPlan,
    WorkloadKind,
};
use crate::domain::regulation::{
    AdaptiveDispatchRegulator, DispatchRegulator, DispatchTelemetry, MemoryPressure,
    MemoryRegulator, SystemMemoryRegulator, WorkloadSpec,
};
use crate::domain::system::{DeviceKind, DeviceWorkSlice};

/// Default bounded capacity for [`RouteDecisionCache`].
pub const DEFAULT_ROUTE_CACHE_CAPACITY: usize = 256;

/// Bitflag set covering every [`DeviceKind`] variant, including TPUs, NPUs,
/// FPGAs, DSPs, and custom AI ASICs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DeviceKindSet(u16);

impl DeviceKindSet {
    /// Empty device-kind set.
    pub const NONE: Self = Self(0);
    /// [`DeviceKind::DiscreteGpu`].
    pub const DISCRETE_GPU: Self = Self(1 << 0);
    /// [`DeviceKind::IntegratedGpu`].
    pub const INTEGRATED_GPU: Self = Self(1 << 1);
    /// [`DeviceKind::VirtualGpu`].
    pub const VIRTUAL_GPU: Self = Self(1 << 2);
    /// [`DeviceKind::SoftwareGpu`].
    pub const SOFTWARE_GPU: Self = Self(1 << 3);
    /// [`DeviceKind::Npu`].
    pub const NPU: Self = Self(1 << 4);
    /// [`DeviceKind::Tpu`].
    pub const TPU: Self = Self(1 << 5);
    /// [`DeviceKind::Fpga`].
    pub const FPGA: Self = Self(1 << 6);
    /// [`DeviceKind::Dsp`].
    pub const DSP: Self = Self(1 << 7);
    /// [`DeviceKind::Asic`].
    pub const ASIC: Self = Self(1 << 8);
    /// [`DeviceKind::Cpu`].
    pub const CPU: Self = Self(1 << 9);
    /// [`DeviceKind::Other`].
    pub const OTHER: Self = Self(1 << 10);

    const ALL_MASK: u16 = (1 << 11) - 1;

    /// Every device kind.
    pub const ALL: Self = Self(Self::ALL_MASK);

    /// Hardware GPUs (discrete, integrated, virtual).
    pub const ALL_GPUS: Self =
        Self(Self::DISCRETE_GPU.0 | Self::INTEGRATED_GPU.0 | Self::VIRTUAL_GPU.0);

    /// Dedicated matrix/tensor accelerators (NPU, TPU, ASIC).
    pub const ALL_MATRIX: Self = Self(Self::NPU.0 | Self::TPU.0 | Self::ASIC.0);

    /// Spatial/reconfigurable dataflow accelerators (FPGA, DSP).
    pub const ALL_DATAFLOW: Self = Self(Self::FPGA.0 | Self::DSP.0);

    /// Energy-efficient accelerators (integrated GPU, NPU, DSP).
    pub const LOW_POWER: Self = Self(Self::INTEGRATED_GPU.0 | Self::NPU.0 | Self::DSP.0);

    /// All non-software hardware accelerators (GPUs, NPU, TPU, FPGA, DSP, ASIC).
    pub const ALL_HARDWARE: Self =
        Self(Self::ALL_GPUS.0 | Self::ALL_MATRIX.0 | Self::ALL_DATAFLOW.0);

    /// Return the singleton set for `kind`.
    #[must_use]
    pub const fn from_kind(kind: DeviceKind) -> Self {
        match kind {
            DeviceKind::DiscreteGpu => Self::DISCRETE_GPU,
            DeviceKind::IntegratedGpu => Self::INTEGRATED_GPU,
            DeviceKind::VirtualGpu => Self::VIRTUAL_GPU,
            DeviceKind::SoftwareGpu => Self::SOFTWARE_GPU,
            DeviceKind::Npu => Self::NPU,
            DeviceKind::Tpu => Self::TPU,
            DeviceKind::Fpga => Self::FPGA,
            DeviceKind::Dsp => Self::DSP,
            DeviceKind::Asic => Self::ASIC,
            DeviceKind::Cpu => Self::CPU,
            _ => Self::OTHER,
        }
    }

    /// Return the raw bit mask.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Construct a set discarding unknown high bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u16) -> Self {
        Self(bits & Self::ALL_MASK)
    }

    /// Return the union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return the intersection of `self` and `other`.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Remove bits in `other` from `self`.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Return `true` when `self` contains all bits in `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Return `true` when no kinds are enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Bitflag set covering every [`ExecutionModel`] variant.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ExecutionModelSet(u8);

impl ExecutionModelSet {
    /// Empty execution-model set.
    pub const NONE: Self = Self(0);
    /// [`ExecutionModel::Simt`].
    pub const SIMT: Self = Self(1 << 0);
    /// [`ExecutionModel::SimdMimd`].
    pub const SIMD_MIMD: Self = Self(1 << 1);
    /// [`ExecutionModel::SystolicArray`].
    pub const SYSTOLIC_ARRAY: Self = Self(1 << 2);
    /// [`ExecutionModel::NeuralEngine`].
    pub const NEURAL_ENGINE: Self = Self(1 << 3);
    /// [`ExecutionModel::Dataflow`].
    pub const DATAFLOW: Self = Self(1 << 4);
    /// [`ExecutionModel::GraphCompiled`].
    pub const GRAPH_COMPILED: Self = Self(1 << 5);

    const ALL_MASK: u8 = (1 << 6) - 1;

    /// Every execution model.
    pub const ALL: Self = Self(Self::ALL_MASK);

    /// Return the singleton set for `model`.
    #[must_use]
    pub const fn from_model(model: ExecutionModel) -> Self {
        match model {
            ExecutionModel::Simt => Self::SIMT,
            ExecutionModel::SimdMimd => Self::SIMD_MIMD,
            ExecutionModel::SystolicArray => Self::SYSTOLIC_ARRAY,
            ExecutionModel::NeuralEngine => Self::NEURAL_ENGINE,
            ExecutionModel::Dataflow => Self::DATAFLOW,
            ExecutionModel::GraphCompiled => Self::GRAPH_COMPILED,
        }
    }

    /// Return the raw bit mask.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Construct a set discarding unknown high bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL_MASK)
    }

    /// Return the union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return the intersection of `self` and `other`.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Remove bits in `other` from `self`.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Return `true` when `self` contains all bits in `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Return `true` when no execution models are enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Hard feasibility constraints for routing a pipeline stage onto a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RouteConstraints {
    /// Required numeric precisions (all must be supported).
    pub required_precision: PrecisionSet,
    /// Allowed hardware/software device kinds.
    pub allowed_kinds: DeviceKindSet,
    /// Allowed hardware execution models.
    pub allowed_execution_models: ExecutionModelSet,
    /// Optional minimum memory capacity requirement in bytes.
    pub required_min_memory_bytes: Option<u64>,
    /// Whether the stage requires dynamic runtime tensor shapes.
    pub requires_dynamic_shapes: bool,
    /// Whether devices in [`MemoryPressure::Critical`] may still be selected.
    pub allow_critical_pressure: bool,
    /// Whether software-emulated GPUs (llvmpipe, Lavapipe, WARP) are eligible.
    pub allow_software_gpu: bool,
}

impl Default for RouteConstraints {
    fn default() -> Self {
        Self::new()
    }
}

impl RouteConstraints {
    /// Construct permissive default constraints excluding software GPUs and
    /// critical memory-pressure domains.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            required_precision: PrecisionSet::NONE,
            allowed_kinds: DeviceKindSet::ALL,
            allowed_execution_models: ExecutionModelSet::ALL,
            required_min_memory_bytes: None,
            requires_dynamic_shapes: false,
            allow_critical_pressure: false,
            allow_software_gpu: false,
        }
    }

    /// Require all precision flags in `precision`.
    #[must_use]
    pub const fn with_required_precision(mut self, precision: PrecisionSet) -> Self {
        self.required_precision = precision;
        self
    }

    /// Restrict placement to `kinds`.
    #[must_use]
    pub const fn with_allowed_kinds(mut self, kinds: DeviceKindSet) -> Self {
        self.allowed_kinds = kinds;
        self
    }

    /// Restrict placement to `models`.
    #[must_use]
    pub const fn with_allowed_execution_models(mut self, models: ExecutionModelSet) -> Self {
        self.allowed_execution_models = models;
        self
    }

    /// Require at least `bytes` of reported available or total device memory.
    #[must_use]
    pub const fn with_min_memory_bytes(mut self, bytes: u64) -> Self {
        self.required_min_memory_bytes = Some(bytes);
        self
    }

    /// Require dynamic runtime tensor shape support.
    #[must_use]
    pub const fn with_dynamic_shapes(mut self, required: bool) -> Self {
        self.requires_dynamic_shapes = required;
        self
    }

    /// Allow scheduling onto domains currently at [`MemoryPressure::Critical`].
    #[must_use]
    pub const fn with_allow_critical_pressure(mut self, allow: bool) -> Self {
        self.allow_critical_pressure = allow;
        self
    }

    /// Allow scheduling onto CPU-emulated software GPU adapters.
    #[must_use]
    pub const fn with_allow_software_gpu(mut self, allow: bool) -> Self {
        self.allow_software_gpu = allow;
        self
    }

    /// Evaluate whether `profile` satisfies all hard constraints for
    /// `workload_kind` under live `memory` pressure.
    #[must_use]
    pub fn accepts(
        &self,
        profile: &DeviceProfile,
        workload_kind: WorkloadKind,
        memory: &dyn MemoryRegulator,
    ) -> bool {
        if !profile.dispatch.supported_workloads.contains(workload_kind) {
            return false;
        }
        if !profile
            .dispatch
            .supported_precisions
            .contains_all(self.required_precision)
        {
            return false;
        }
        if !self
            .allowed_kinds
            .contains(DeviceKindSet::from_kind(profile.info.kind))
        {
            return false;
        }
        if !self
            .allowed_execution_models
            .contains(ExecutionModelSet::from_model(
                profile.dispatch.execution_model,
            ))
        {
            return false;
        }
        if !self.allow_software_gpu && profile.info.kind == DeviceKind::SoftwareGpu {
            return false;
        }
        if self.requires_dynamic_shapes && !profile.dispatch.supports_dynamic_shapes {
            return false;
        }
        if let Some(min_bytes) = self.required_min_memory_bytes
            && let Some(reported) = profile
                .memory
                .available_bytes
                .or(profile.memory.total_bytes)
            && reported < min_bytes
        {
            return false;
        }
        if !self.allow_critical_pressure
            && memory.domain_pressure(profile.memory.locality.memory_domain)
                == MemoryPressure::Critical
        {
            return false;
        }
        true
    }
}

/// Description of one stage in a heterogeneous execution pipeline or DAG.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StageSpec {
    /// Caller-assigned stage identifier.
    pub stage_id: u32,
    /// Workload classification used for capability filtering and telemetry.
    pub workload: WorkloadKind,
    /// Logical work-item count (used for launch-overhead gating).
    pub work_items: usize,
    /// Estimated byte volume transferred into this stage from each predecessor.
    pub estimated_transfer_bytes: u64,
    /// Hard feasibility constraints.
    pub constraints: RouteConstraints,
    /// Indices of predecessor stages (must satisfy `pred < stage_index`).
    pub predecessors: Vec<usize>,
}

impl StageSpec {
    /// Construct a root stage specification with default constraints.
    #[must_use]
    pub const fn new(stage_id: u32, workload: WorkloadKind, work_items: usize) -> Self {
        Self {
            stage_id,
            workload,
            work_items,
            estimated_transfer_bytes: 0,
            constraints: RouteConstraints::new(),
            predecessors: Vec::new(),
        }
    }

    /// Set the estimated incoming transfer volume in bytes.
    #[must_use]
    pub const fn with_transfer_bytes(mut self, bytes: u64) -> Self {
        self.estimated_transfer_bytes = bytes;
        self
    }

    /// Replace hard placement constraints.
    #[must_use]
    pub const fn with_constraints(mut self, constraints: RouteConstraints) -> Self {
        self.constraints = constraints;
        self
    }

    /// Set predecessor stage indices (in topological order, each `< self`).
    #[must_use]
    pub fn with_predecessors(mut self, predecessors: Vec<usize>) -> Self {
        self.predecessors = predecessors;
        self
    }
}

/// Zero-sized monomorphized routing objective over device scores and
/// cross-device transfer penalties.
pub trait RoutingPolicy: Copy + Default + Send + Sync + 'static {
    /// Stable identifier baked into [`RouteCacheKey`].
    const POLICY_ID: u8;

    /// Score placing `stage` on `profile` (higher is better).
    fn score_device(
        profile: &DeviceProfile,
        base_weight: u64,
        telemetry_multiplier: f64,
        pressure: MemoryPressure,
        stage: &StageSpec,
    ) -> f64;

    /// Penalty incurred when transferring `transfer_bytes` over `plan`
    /// (non-negative; subtracted from the path score).
    fn transfer_penalty(plan: &TransferPlan, transfer_bytes: u64) -> f64;
}

const fn pressure_factor(pressure: MemoryPressure) -> f64 {
    match pressure {
        MemoryPressure::Normal => 1.0,
        MemoryPressure::Elevated => 0.85,
        MemoryPressure::High => 0.45,
        MemoryPressure::Critical => 0.05,
    }
}

const fn overhead_bonus(overhead: LaunchOverhead) -> f64 {
    match overhead {
        LaunchOverhead::DirectCpu => 4.0,
        LaunchOverhead::LowLatencyLocal => 3.0,
        LaunchOverhead::DriverQueued => 1.25,
        LaunchOverhead::GraphCompiled => 0.35,
    }
}

fn precision_bonus(profile: &DeviceProfile, stage: &StageSpec) -> f64 {
    if !stage.constraints.required_precision.is_empty()
        && profile
            .dispatch
            .preferred_precisions
            .contains_all(stage.constraints.required_precision)
    {
        1.25
    } else {
        1.0
    }
}

fn workload_affinity_bonus(profile: &DeviceProfile, workload: WorkloadKind) -> f64 {
    match (profile.dispatch.execution_model, workload) {
        (
            ExecutionModel::SystolicArray
            | ExecutionModel::NeuralEngine
            | ExecutionModel::GraphCompiled,
            WorkloadKind::TensorContraction
            | WorkloadKind::QuantizedInference
            | WorkloadKind::GraphExecutable,
        ) => 1.5,
        (
            ExecutionModel::Dataflow,
            WorkloadKind::StencilPde | WorkloadKind::SpectralFft | WorkloadKind::GraphExecutable,
        ) => 1.35,
        _ => 1.0,
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "routing penalties use approximate megabyte scaling"
)]
fn transfer_megabytes(transfer_bytes: u64) -> f64 {
    (transfer_bytes as f64) / (1024.0 * 1024.0)
}

fn sanitize_multiplier(multiplier: f64) -> f64 {
    if multiplier.is_finite() && multiplier > 0.0 {
        multiplier
    } else {
        1.0
    }
}

/// Maximize sustained pipeline throughput while honoring memory pressure and
/// cross-device transfer overhead.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ThroughputPolicy;

impl RoutingPolicy for ThroughputPolicy {
    const POLICY_ID: u8 = 0;

    #[expect(
        clippy::cast_precision_loss,
        reason = "routing scores are heuristic floating-point values"
    )]
    fn score_device(
        profile: &DeviceProfile,
        base_weight: u64,
        telemetry_multiplier: f64,
        pressure: MemoryPressure,
        stage: &StageSpec,
    ) -> f64 {
        let mut score = (base_weight.max(1) as f64)
            * sanitize_multiplier(telemetry_multiplier)
            * pressure_factor(pressure)
            * precision_bonus(profile, stage)
            * workload_affinity_bonus(profile, stage.workload);
        if stage.work_items < profile.dispatch.min_efficient_work_items {
            score *= 0.25;
        }
        score
    }

    fn transfer_penalty(plan: &TransferPlan, transfer_bytes: u64) -> f64 {
        let mb = transfer_megabytes(transfer_bytes);
        match plan.path {
            InterconnectKind::SameDevice => 0.0,
            InterconnectKind::UnifiedCoherent => 1.0 + mb * 0.5,
            InterconnectKind::DirectPeer => 5.0 + mb * 2.0,
            InterconnectKind::PcieHostStaged => 80.0 + mb * 32.0,
            InterconnectKind::NetworkFabric => 400.0 + mb * 160.0,
        }
    }
}

/// Minimize launch and transfer latency (prefers CPU/iGPU/NPU/DSP for small
/// stages and avoids high-overhead compiled graphs or host-staged hops).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LowLatencyPolicy;

impl RoutingPolicy for LowLatencyPolicy {
    const POLICY_ID: u8 = 1;

    #[expect(
        clippy::cast_precision_loss,
        reason = "routing scores are heuristic floating-point values"
    )]
    fn score_device(
        profile: &DeviceProfile,
        base_weight: u64,
        telemetry_multiplier: f64,
        pressure: MemoryPressure,
        stage: &StageSpec,
    ) -> f64 {
        let compute_term = (base_weight.max(1) as f64).sqrt();
        let mut score = 200.0
            * overhead_bonus(profile.dispatch.launch_overhead)
            * sanitize_multiplier(telemetry_multiplier)
            * pressure_factor(pressure)
            * precision_bonus(profile, stage)
            + compute_term;
        if stage.work_items < profile.dispatch.min_efficient_work_items {
            score *= 0.15;
        }
        score
    }

    fn transfer_penalty(plan: &TransferPlan, transfer_bytes: u64) -> f64 {
        let mb = transfer_megabytes(transfer_bytes);
        match plan.path {
            InterconnectKind::SameDevice => 0.0,
            InterconnectKind::UnifiedCoherent => 5.0 + mb * 2.0,
            InterconnectKind::DirectPeer => 40.0 + mb * 12.0,
            InterconnectKind::PcieHostStaged => 400.0 + mb * 120.0,
            InterconnectKind::NetworkFabric => 2_000.0 + mb * 500.0,
        }
    }
}

/// Prefer energy-efficient accelerators (integrated GPU, NPU, DSP) and
/// zero-copy coherent transfers over discrete high-TDP accelerators.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LowPowerPolicy;

impl RoutingPolicy for LowPowerPolicy {
    const POLICY_ID: u8 = 2;

    #[expect(
        clippy::cast_precision_loss,
        reason = "routing scores are heuristic floating-point values"
    )]
    fn score_device(
        profile: &DeviceProfile,
        base_weight: u64,
        telemetry_multiplier: f64,
        pressure: MemoryPressure,
        stage: &StageSpec,
    ) -> f64 {
        let efficiency = if profile.info.kind.is_low_power_accelerator() {
            3.0
        } else if profile.info.kind.is_cpu() {
            1.25
        } else if matches!(
            profile.info.kind,
            DeviceKind::DiscreteGpu | DeviceKind::Tpu | DeviceKind::Asic
        ) {
            0.35
        } else {
            0.75
        };
        let base_term = (base_weight.max(1) as f64).sqrt();
        500.0
            * efficiency
            * sanitize_multiplier(telemetry_multiplier)
            * pressure_factor(pressure)
            * precision_bonus(profile, stage)
            + base_term
    }

    fn transfer_penalty(plan: &TransferPlan, transfer_bytes: u64) -> f64 {
        let mb = transfer_megabytes(transfer_bytes);
        match plan.path {
            InterconnectKind::SameDevice => 0.0,
            InterconnectKind::UnifiedCoherent => 2.0 + mb * 1.0,
            InterconnectKind::DirectPeer => 35.0 + mb * 10.0,
            InterconnectKind::PcieHostStaged => 500.0 + mb * 150.0,
            InterconnectKind::NetworkFabric => 2_500.0 + mb * 600.0,
        }
    }
}

/// Maximize data residency on one device, unified domain, or direct-peer
/// fabric by penalizing host-staged PCIe and network transfers aggressively.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalityFirstPolicy;

impl RoutingPolicy for LocalityFirstPolicy {
    const POLICY_ID: u8 = 3;

    fn score_device(
        profile: &DeviceProfile,
        base_weight: u64,
        telemetry_multiplier: f64,
        pressure: MemoryPressure,
        stage: &StageSpec,
    ) -> f64 {
        ThroughputPolicy::score_device(profile, base_weight, telemetry_multiplier, pressure, stage)
    }

    fn transfer_penalty(plan: &TransferPlan, transfer_bytes: u64) -> f64 {
        let mb = transfer_megabytes(transfer_bytes);
        match plan.path {
            InterconnectKind::SameDevice => 0.0,
            InterconnectKind::UnifiedCoherent => 5.0 + mb * 2.0,
            InterconnectKind::DirectPeer => 20.0 + mb * 8.0,
            InterconnectKind::PcieHostStaged => 2_000.0 + mb * 800.0,
            InterconnectKind::NetworkFabric => 10_000.0 + mb * 3_000.0,
        }
    }
}

/// Chosen device assignment for one stage of a routed pipeline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageAssignment {
    /// Caller-supplied stage identifier.
    pub stage_id: u32,
    /// Selected device index within [`AcceleratorRouteRegistry`].
    pub device_index: usize,
    /// Intrinsic device score before transfer penalties.
    pub device_score: f64,
    /// Primary (highest-overhead) incoming transfer plan from predecessors.
    pub incoming_transfer: Option<TransferPlan>,
    /// Sum of incoming transfer penalties across all predecessors.
    pub total_transfer_penalty: f64,
    /// `true` when strict constraints or critical pressure left zero eligible
    /// devices and fallback selected the lowest-overhead capable device.
    pub fell_back: bool,
}

/// Complete placement plan returned by [`HeterogeneousRouter`].
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineRoutePlan {
    /// [`RoutingPolicy::POLICY_ID`] used to produce this plan.
    pub policy_id: u8,
    /// One assignment per input stage (in input order).
    pub assignments: Vec<StageAssignment>,
    /// Sum of intrinsic device scores minus transfer penalties.
    pub total_score: f64,
    /// Sum of all inter-stage transfer penalties.
    pub total_transfer_penalty: f64,
    /// `true` when served directly from [`RouteDecisionCache`].
    pub cache_hit: bool,
}

/// Registry of heterogeneous compute devices, relative compute weights, and
/// explicit direct-peer interconnect links (NVLink, xGMI, ICI, CXL).
#[derive(Debug, Clone, Default)]
pub struct AcceleratorRouteRegistry {
    profiles: Vec<DeviceProfile>,
    base_weights: Vec<u64>,
    peer_links: BTreeSet<(usize, usize)>,
    fingerprint: u64,
}

impl AcceleratorRouteRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a registry from pre-built device profiles.
    #[must_use]
    pub fn from_profiles(profiles: Vec<DeviceProfile>) -> Self {
        let mut registry = Self::new();
        for profile in profiles {
            registry.register(profile, None);
        }
        registry
    }

    /// Register a device profile with an optional explicit compute weight and
    /// return its assigned device index.
    pub fn register(&mut self, profile: DeviceProfile, weight_override: Option<u64>) -> usize {
        let index = self.profiles.len();
        let weight = weight_override
            .unwrap_or_else(|| profile.relative_compute_weight())
            .max(1);
        self.profiles.push(profile);
        self.base_weights.push(weight);
        self.recompute_fingerprint();
        index
    }

    /// Register a symmetric direct peer-to-peer link between devices `a` and
    /// `b` (e.g. NVLink, xGMI, ICI, or CXL).
    ///
    /// Returns `false` if either index is out of bounds or `a == b`.
    pub fn register_peer_link(&mut self, a: usize, b: usize) -> bool {
        if a == b || a >= self.profiles.len() || b >= self.profiles.len() {
            return false;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        let inserted = self.peer_links.insert(pair);
        if inserted {
            self.recompute_fingerprint();
        }
        true
    }

    /// Return `true` when an explicit symmetric peer link connects `a` and `b`.
    #[must_use]
    pub fn has_peer_link(&self, a: usize, b: usize) -> bool {
        if a == b {
            return false;
        }
        let pair = if a < b { (a, b) } else { (b, a) };
        self.peer_links.contains(&pair)
    }

    /// Registered device profiles.
    #[must_use]
    pub fn profiles(&self) -> &[DeviceProfile] {
        &self.profiles
    }

    /// Relative compute weights aligned with [`Self::profiles`].
    #[must_use]
    pub fn base_weights(&self) -> &[u64] {
        &self.base_weights
    }

    /// Number of registered devices.
    #[must_use]
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    /// Return `true` when no devices are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Deterministic 64-bit fingerprint updated on every registry mutation.
    #[must_use]
    pub const fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Compute the [`TransferPlan`] between devices `src` and `dst`, honoring
    /// any registered symmetric peer link.
    #[must_use]
    pub fn transfer_plan(&self, src: usize, dst: usize) -> TransferPlan {
        let direct_peer = self.has_peer_link(src, dst);
        TransferPlan::between_with_peer_link(&self.profiles[src], &self.profiles[dst], direct_peer)
    }

    fn recompute_fingerprint(&mut self) {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        fn_hash_u64(&mut h, self.profiles.len() as u64);
        for (idx, profile) in self.profiles.iter().enumerate() {
            fn_hash_u64(&mut h, idx as u64);
            fn_hash_bytes(&mut h, profile.info.backend.as_bytes());
            fn_hash_bytes(&mut h, profile.info.name.as_bytes());
            fn_hash_u64(&mut h, profile.info.backend_ordinal as u64);
            fn_hash_u64(&mut h, profile.memory.locality.memory_domain.raw());
            fn_hash_u64(
                &mut h,
                u64::from(DeviceKindSet::from_kind(profile.info.kind).bits()),
            );
            fn_hash_u64(
                &mut h,
                u64::from(ExecutionModelSet::from_model(profile.dispatch.execution_model).bits()),
            );
            fn_hash_u64(
                &mut h,
                u64::from(profile.dispatch.supported_precisions.bits()),
            );
            fn_hash_u64(&mut h, self.base_weights[idx]);
        }
        fn_hash_u64(&mut h, self.peer_links.len() as u64);
        for &(a, b) in &self.peer_links {
            fn_hash_u64(&mut h, a as u64);
            fn_hash_u64(&mut h, b as u64);
        }
        self.fingerprint = h;
    }
}

#[inline]
fn fn_hash_bytes(state: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *state ^= u64::from(b);
        *state = state.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
}

#[inline]
fn fn_hash_u64(state: &mut u64, value: u64) {
    fn_hash_bytes(state, &value.to_le_bytes());
}

/// 128-bit streaming content key for [`RouteDecisionCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RouteCacheKey([u64; 2]);

impl RouteCacheKey {
    /// Compute a cache key spanning registry fingerprint, telemetry epoch,
    /// policy ID, live memory-domain pressures, and every stage descriptor.
    #[must_use]
    pub fn compute(
        registry_fingerprint: u64,
        telemetry_epoch: u64,
        policy_id: u8,
        pressures: &[MemoryPressure],
        stages: &[StageSpec],
    ) -> Self {
        Self::compute_with_pressures(
            registry_fingerprint,
            telemetry_epoch,
            policy_id,
            pressures.iter().copied(),
            stages,
        )
    }

    /// Compute a cache key by streaming `pressures` without allocating an
    /// intermediate `Vec<MemoryPressure>`.
    #[must_use]
    pub fn compute_with_pressures(
        registry_fingerprint: u64,
        telemetry_epoch: u64,
        policy_id: u8,
        pressures: impl ExactSizeIterator<Item = MemoryPressure>,
        stages: &[StageSpec],
    ) -> Self {
        let mut h0 = 0xcbf2_9ce4_8422_2325_u64;
        let mut h1 = 0x9e37_79b9_7f4a_7c15_u64;

        let mix = |a: &mut u64, b: &mut u64, v: u64| {
            fn_hash_u64(a, v);
            *b ^= v.rotate_left(17);
            *b = b.wrapping_mul(0xbf58_476d_1ce4_e5b9_u64);
        };

        mix(&mut h0, &mut h1, registry_fingerprint);
        mix(&mut h0, &mut h1, telemetry_epoch);
        mix(&mut h0, &mut h1, u64::from(policy_id));
        mix(&mut h0, &mut h1, pressures.len() as u64);
        for p in pressures {
            let code = match p {
                MemoryPressure::Normal => 0,
                MemoryPressure::Elevated => 1,
                MemoryPressure::High => 2,
                MemoryPressure::Critical => 3,
            };
            mix(&mut h0, &mut h1, code);
        }
        mix(&mut h0, &mut h1, stages.len() as u64);
        for stage in stages {
            mix(&mut h0, &mut h1, u64::from(stage.stage_id));
            mix(&mut h0, &mut h1, u64::from(stage.workload.code()));
            mix(&mut h0, &mut h1, stage.work_items as u64);
            mix(&mut h0, &mut h1, stage.estimated_transfer_bytes);
            mix(
                &mut h0,
                &mut h1,
                u64::from(stage.constraints.required_precision.bits()),
            );
            mix(
                &mut h0,
                &mut h1,
                u64::from(stage.constraints.allowed_kinds.bits()),
            );
            mix(
                &mut h0,
                &mut h1,
                u64::from(stage.constraints.allowed_execution_models.bits()),
            );
            mix(
                &mut h0,
                &mut h1,
                stage
                    .constraints
                    .required_min_memory_bytes
                    .unwrap_or(u64::MAX),
            );
            let flags = u64::from(stage.constraints.requires_dynamic_shapes)
                | (u64::from(stage.constraints.allow_critical_pressure) << 1)
                | (u64::from(stage.constraints.allow_software_gpu) << 2)
                | (u64::from(stage.constraints.required_min_memory_bytes.is_some()) << 3);
            mix(&mut h0, &mut h1, flags);
            mix(&mut h0, &mut h1, stage.predecessors.len() as u64);
            for &pred in &stage.predecessors {
                mix(&mut h0, &mut h1, pred as u64);
            }
        }
        Self([h0, h1])
    }
}

/// Snapshot statistics for [`RouteDecisionCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteCacheStats {
    /// Current number of cached plans.
    pub entries: usize,
    /// Cumulative cache hits.
    pub hits: u64,
    /// Cumulative cache misses.
    pub misses: u64,
}

/// Bounded FIFO decision cache avoiding repeated DP planning across identical
/// pipeline topologies and telemetry epochs.
#[derive(Debug)]
pub struct RouteDecisionCache {
    capacity: usize,
    order: VecDeque<RouteCacheKey>,
    entries: BTreeMap<RouteCacheKey, PipelineRoutePlan>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Default for RouteDecisionCache {
    fn default() -> Self {
        Self::new(DEFAULT_ROUTE_CACHE_CAPACITY)
    }
}

impl RouteDecisionCache {
    /// Create a bounded cache storing up to `capacity` plans.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            order: VecDeque::new(),
            entries: BTreeMap::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Look up `key` under a shared reference, returning a cloned plan marked
    /// with `cache_hit = true` while updating atomic hit/miss counters.
    #[must_use]
    pub fn get_shared(&self, key: &RouteCacheKey) -> Option<PipelineRoutePlan> {
        if let Some(plan) = self.entries.get(key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            let mut cloned = plan.clone();
            cloned.cache_hit = true;
            Some(cloned)
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Look up `key`, returning a cloned plan marked with `cache_hit = true`.
    pub fn get(&mut self, key: &RouteCacheKey) -> Option<PipelineRoutePlan> {
        self.get_shared(key)
    }

    /// Insert `plan` under `key`, evicting the oldest entry if at capacity.
    pub fn insert(&mut self, key: RouteCacheKey, mut plan: PipelineRoutePlan) {
        if self.capacity == 0 {
            return;
        }
        plan.cache_hit = false;
        if let std::collections::btree_map::Entry::Occupied(mut entry) = self.entries.entry(key) {
            entry.insert(plan);
            return;
        }
        while self.entries.len() >= self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.entries.insert(key, plan);
    }

    /// Clear all cached entries while preserving cumulative hit/miss counters.
    pub fn clear(&mut self) {
        self.order.clear();
        self.entries.clear();
    }

    /// Return current entry count and cumulative hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> RouteCacheStats {
        RouteCacheStats {
            entries: self.entries.len(),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

/// Heterogeneous multi-accelerator router combining [`AcceleratorRouteRegistry`],
/// [`MemoryRegulator`] pressure awareness, [`AdaptiveDispatchRegulator`] EWMA
/// telemetry, ZST [`RoutingPolicy`] scoring, and bounded plan caching.
pub struct HeterogeneousRouter {
    registry: AcceleratorRouteRegistry,
    memory: Arc<dyn MemoryRegulator>,
    dispatch: Arc<AdaptiveDispatchRegulator>,
    telemetry_epoch: AtomicU64,
    cache: RwLock<RouteDecisionCache>,
}

impl std::fmt::Debug for HeterogeneousRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeterogeneousRouter")
            .field("device_count", &self.registry.len())
            .field("fingerprint", &self.registry.fingerprint())
            .field("telemetry_epoch", &self.telemetry_epoch())
            .field("cache_stats", &self.cache_stats())
            .finish_non_exhaustive()
    }
}

impl HeterogeneousRouter {
    /// Construct a router backed by default [`SystemMemoryRegulator`] and
    /// [`AdaptiveDispatchRegulator`] instances derived from `registry`.
    #[must_use]
    pub fn new(registry: AcceleratorRouteRegistry) -> Self {
        let memory: Arc<dyn MemoryRegulator> =
            Arc::new(SystemMemoryRegulator::from_profiles(registry.profiles()));
        let dispatch = Arc::new(AdaptiveDispatchRegulator::new());
        Self::with_regulators(registry, memory, dispatch)
    }

    /// Construct a router with a custom decision cache capacity.
    #[must_use]
    pub fn with_cache_capacity(registry: AcceleratorRouteRegistry, capacity: usize) -> Self {
        let mut router = Self::new(registry);
        router.cache = RwLock::new(RouteDecisionCache::new(capacity));
        router
    }

    /// Construct a router sharing caller-owned memory and dispatch regulators
    /// (e.g. Mnemosyne and Moirai singletons).
    #[must_use]
    pub fn with_regulators(
        registry: AcceleratorRouteRegistry,
        memory: Arc<dyn MemoryRegulator>,
        dispatch: Arc<AdaptiveDispatchRegulator>,
    ) -> Self {
        Self {
            registry,
            memory,
            dispatch,
            telemetry_epoch: AtomicU64::new(0),
            cache: RwLock::new(RouteDecisionCache::default()),
        }
    }

    /// Borrow the underlying device registry.
    #[must_use]
    pub const fn registry(&self) -> &AcceleratorRouteRegistry {
        &self.registry
    }

    /// Borrow the shared memory regulator.
    #[must_use]
    pub fn memory(&self) -> &dyn MemoryRegulator {
        self.memory.as_ref()
    }

    /// Borrow the shared adaptive dispatch regulator.
    #[must_use]
    pub fn dispatch(&self) -> &AdaptiveDispatchRegulator {
        self.dispatch.as_ref()
    }

    /// Current telemetry epoch incremented on every [`Self::record_telemetry`] call.
    #[must_use]
    pub fn telemetry_epoch(&self) -> u64 {
        self.telemetry_epoch.load(Ordering::Acquire)
    }

    /// Return snapshot statistics for the internal decision cache.
    #[must_use]
    pub fn cache_stats(&self) -> RouteCacheStats {
        self.cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats()
    }

    /// Clear all cached pipeline route plans.
    pub fn clear_cache(&self) {
        self.cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Record runtime execution feedback and invalidate stale cached routes.
    pub fn record_telemetry(&self, sample: DispatchTelemetry) {
        self.dispatch.record_telemetry(sample);
        self.telemetry_epoch.fetch_add(1, Ordering::Release);
    }

    /// Append eligible candidate indices for `stage` into `out`, returning whether fallback was required.
    fn push_eligible_candidates(&self, stage: &StageSpec, out: &mut Vec<usize>) -> bool {
        let profiles = self.registry.profiles();
        let start_len = out.len();
        for (i, profile) in profiles.iter().enumerate() {
            if stage
                .constraints
                .accepts(profile, stage.workload, self.memory.as_ref())
            {
                out.push(i);
            }
        }
        if out.len() > start_len {
            return false;
        }

        // Fallback: relax pressure/min-memory/software-gpu gates while still
        // requiring capability compatibility (workload, precision, dynamic shapes).
        let relaxed = RouteConstraints {
            required_precision: stage.constraints.required_precision,
            allowed_kinds: stage.constraints.allowed_kinds,
            allowed_execution_models: stage.constraints.allowed_execution_models,
            required_min_memory_bytes: None,
            requires_dynamic_shapes: stage.constraints.requires_dynamic_shapes,
            allow_critical_pressure: true,
            allow_software_gpu: true,
        };
        let fallback_idx = (0..profiles.len())
            .filter(|&i| relaxed.accepts(&profiles[i], stage.workload, self.memory.as_ref()))
            .min_by_key(|&i| profiles[i].dispatch.launch_overhead);
        if let Some(idx) = fallback_idx {
            out.push(idx);
            true
        } else {
            false
        }
    }

    fn device_score<P: RoutingPolicy>(&self, device_index: usize, stage: &StageSpec) -> f64 {
        let profile = &self.registry.profiles()[device_index];
        let base_weight = self.registry.base_weights()[device_index];
        let pressure = self
            .memory
            .domain_pressure(profile.memory.locality.memory_domain);
        let mult = self
            .dispatch
            .effective_weight_multiplier(device_index, stage.workload);
        P::score_device(profile, base_weight, mult, pressure, stage)
    }

    /// Route a single standalone stage using monomorphized policy `P`.
    #[must_use]
    pub fn route_stage<P: RoutingPolicy>(&self, stage: &StageSpec) -> Option<StageAssignment> {
        let profiles = self.registry.profiles();
        let mut best: Option<(usize, f64)> = None;
        for (idx, profile) in profiles.iter().enumerate() {
            if !stage
                .constraints
                .accepts(profile, stage.workload, self.memory.as_ref())
            {
                continue;
            }
            let score = self.device_score::<P>(idx, stage);
            if best.is_none_or(|(_, best_score)| score > best_score) {
                best = Some((idx, score));
            }
        }
        let mut fell_back = false;
        if best.is_none() {
            let relaxed = RouteConstraints {
                required_precision: stage.constraints.required_precision,
                allowed_kinds: stage.constraints.allowed_kinds,
                allowed_execution_models: stage.constraints.allowed_execution_models,
                required_min_memory_bytes: None,
                requires_dynamic_shapes: stage.constraints.requires_dynamic_shapes,
                allow_critical_pressure: true,
                allow_software_gpu: true,
            };
            if let Some(idx) = (0..profiles.len())
                .filter(|&i| relaxed.accepts(&profiles[i], stage.workload, self.memory.as_ref()))
                .min_by_key(|&i| profiles[i].dispatch.launch_overhead)
            {
                best = Some((idx, self.device_score::<P>(idx, stage)));
                fell_back = true;
            }
        }
        best.map(|(device_index, device_score)| StageAssignment {
            stage_id: stage.stage_id,
            device_index,
            device_score,
            incoming_transfer: None,
            total_transfer_penalty: 0.0,
            fell_back,
        })
    }

    /// Route a multi-stage linear chain or DAG (`predecessors[k] < stage_idx`).
    ///
    /// Uses exact Viterbi dynamic programming across `(stage, device)` for
    /// linear chains (globally avoiding PCIe ping-pong across multi-step
    /// pipelines), and exact predecessor-cost aggregation for general DAGs.
    #[must_use]
    pub fn route_pipeline<P: RoutingPolicy>(&self, stages: &[StageSpec]) -> PipelineRoutePlan {
        if stages.is_empty() || self.registry.is_empty() {
            return PipelineRoutePlan {
                policy_id: P::POLICY_ID,
                assignments: Vec::new(),
                total_score: 0.0,
                total_transfer_penalty: 0.0,
                cache_hit: false,
            };
        }

        let is_linear_chain = stages.iter().enumerate().all(|(idx, s)| {
            if idx == 0 {
                s.predecessors.is_empty()
            } else {
                s.predecessors.len() == 1 && s.predecessors[0] == idx - 1
            }
        });

        if is_linear_chain {
            self.route_linear_viterbi::<P>(stages)
        } else {
            self.route_dag::<P>(stages)
        }
    }

    fn route_linear_viterbi<P: RoutingPolicy>(&self, stages: &[StageSpec]) -> PipelineRoutePlan {
        let n_stages = stages.len();
        let n_devices = self.registry.len();

        let mut cand_offsets = Vec::with_capacity(n_stages + 1);
        let mut cand_flat = Vec::with_capacity(n_stages.saturating_mul(n_devices));
        let mut fallback_flags = Vec::with_capacity(n_stages);
        cand_offsets.push(0);
        for stage in stages {
            fallback_flags.push(self.push_eligible_candidates(stage, &mut cand_flat));
            cand_offsets.push(cand_flat.len());
        }

        // Flat 1-D DP tables indexed as `s * n_devices + d` avoid `4 * n_stages` heap allocations.
        let total_cells = n_stages.saturating_mul(n_devices);
        let mut dp = vec![f64::NEG_INFINITY; total_cells];
        let mut parent: Vec<Option<usize>> = vec![None; total_cells];
        let mut local_scores = vec![0.0_f64; total_cells];
        let mut step_penalty = vec![0.0_f64; total_cells];

        for (s, stage) in stages.iter().enumerate() {
            let row = s * n_devices;
            let cands = &cand_flat[cand_offsets[s]..cand_offsets[s + 1]];
            for &d in cands {
                let lscore = self.device_score::<P>(d, stage);
                local_scores[row + d] = lscore;
                if s == 0 {
                    dp[d] = lscore;
                    continue;
                }
                let prev_row = (s - 1) * n_devices;
                let prev_cands = &cand_flat[cand_offsets[s - 1]..cand_offsets[s]];
                let mut best_val = f64::NEG_INFINITY;
                let mut best_prev = None;
                let mut best_pen = 0.0_f64;
                for &prev in prev_cands {
                    let prev_dp = dp[prev_row + prev];
                    if !prev_dp.is_finite() {
                        continue;
                    }
                    let plan = self.registry.transfer_plan(prev, d);
                    let pen = P::transfer_penalty(&plan, stage.estimated_transfer_bytes);
                    let total = prev_dp + lscore - pen;
                    if total > best_val {
                        best_val = total;
                        best_prev = Some(prev);
                        best_pen = pen;
                    }
                }
                if let Some(prev) = best_prev {
                    dp[row + d] = best_val;
                    parent[row + d] = Some(prev);
                    step_penalty[row + d] = best_pen;
                } else {
                    // Previous stage had zero eligible devices; restart chain cleanly.
                    dp[row + d] = lscore;
                    parent[row + d] = None;
                    step_penalty[row + d] = 0.0;
                }
            }
        }

        // Backtrack across every connected segment, restarting whenever a stage is unroutable
        // so valid prefix/interior segments are never silently dropped.
        let mut chosen = vec![None; n_stages];
        let mut cur: Option<usize> = None;
        for s in (0..n_stages).rev() {
            let row = s * n_devices;
            if cur.is_none() {
                let cands = &cand_flat[cand_offsets[s]..cand_offsets[s + 1]];
                let mut seg_best: Option<(usize, f64)> = None;
                for &d in cands {
                    let val = dp[row + d];
                    if val.is_finite() && seg_best.is_none_or(|(_, b)| val > b) {
                        seg_best = Some((d, val));
                    }
                }
                cur = seg_best.map(|(d, _)| d);
            }
            if let Some(d) = cur {
                chosen[s] = Some(d);
                cur = parent[row + d];
            }
        }

        let mut assignments = Vec::with_capacity(n_stages);
        let mut total_score = 0.0_f64;
        let mut total_transfer_penalty = 0.0_f64;
        for (s, stage) in stages.iter().enumerate() {
            let Some(d) = chosen[s] else {
                continue;
            };
            let row = s * n_devices;
            let incoming_transfer = if s > 0 {
                chosen[s - 1].map(|prev| self.registry.transfer_plan(prev, d))
            } else {
                None
            };
            let pen = step_penalty[row + d];
            let lscore = local_scores[row + d];
            total_score += lscore - pen;
            total_transfer_penalty += pen;
            assignments.push(StageAssignment {
                stage_id: stage.stage_id,
                device_index: d,
                device_score: lscore,
                incoming_transfer,
                total_transfer_penalty: pen,
                fell_back: fallback_flags[s],
            });
        }

        PipelineRoutePlan {
            policy_id: P::POLICY_ID,
            assignments,
            total_score,
            total_transfer_penalty,
            cache_hit: false,
        }
    }

    fn route_dag<P: RoutingPolicy>(&self, stages: &[StageSpec]) -> PipelineRoutePlan {
        let n_stages = stages.len();
        let mut chosen: Vec<Option<usize>> = vec![None; n_stages];
        let mut candidates = Vec::with_capacity(self.registry.len());
        let mut assignments = Vec::with_capacity(n_stages);
        let mut total_score = 0.0_f64;
        let mut total_transfer_penalty = 0.0_f64;

        for (s, stage) in stages.iter().enumerate() {
            candidates.clear();
            let fell_back = self.push_eligible_candidates(stage, &mut candidates);
            let mut best: Option<(usize, f64, f64, Option<TransferPlan>)> = None;

            for &d in &candidates {
                let lscore = self.device_score::<P>(d, stage);
                let mut pen_sum = 0.0_f64;
                let mut worst_plan: Option<TransferPlan> = None;
                for &pred in &stage.predecessors {
                    if pred >= s {
                        continue;
                    }
                    let Some(prev_dev) = chosen[pred] else {
                        continue;
                    };
                    let plan = self.registry.transfer_plan(prev_dev, d);
                    pen_sum += P::transfer_penalty(&plan, stage.estimated_transfer_bytes);
                    if worst_plan
                        .is_none_or(|w| plan.estimated_overhead_tier > w.estimated_overhead_tier)
                    {
                        worst_plan = Some(plan);
                    }
                }
                let net = lscore - pen_sum;
                let replace = match best {
                    None => true,
                    Some((_, best_lscore, best_pen, _)) => net > (best_lscore - best_pen),
                };
                if replace {
                    best = Some((d, lscore, pen_sum, worst_plan));
                }
            }

            if let Some((d, lscore, pen_sum, incoming_transfer)) = best {
                chosen[s] = Some(d);
                total_score += lscore - pen_sum;
                total_transfer_penalty += pen_sum;
                assignments.push(StageAssignment {
                    stage_id: stage.stage_id,
                    device_index: d,
                    device_score: lscore,
                    incoming_transfer,
                    total_transfer_penalty: pen_sum,
                    fell_back,
                });
            }
        }

        PipelineRoutePlan {
            policy_id: P::POLICY_ID,
            assignments,
            total_score,
            total_transfer_penalty,
            cache_hit: false,
        }
    }

    /// Route `stages` through the bounded [`RouteDecisionCache`], keying on
    /// registry fingerprint, live telemetry epoch, policy ID, memory pressures,
    /// and stage specifications.
    #[must_use]
    pub fn route_pipeline_cached<P: RoutingPolicy>(
        &self,
        stages: &[StageSpec],
    ) -> PipelineRoutePlan {
        let pressures = self
            .registry
            .profiles()
            .iter()
            .map(|p| self.memory.domain_pressure(p.memory.locality.memory_domain));
        let key = RouteCacheKey::compute_with_pressures(
            self.registry.fingerprint(),
            self.telemetry_epoch(),
            P::POLICY_ID,
            pressures,
            stages,
        );
        if let Some(hit) = self
            .cache
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_shared(&key)
        {
            return hit;
        }
        let plan = self.route_pipeline::<P>(stages);
        self.cache
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, plan.clone());
        plan
    }

    /// Partition a single data-parallel workload across eligible devices using
    /// the shared [`AdaptiveDispatchRegulator`] and [`MemoryRegulator`].
    #[must_use]
    pub fn plan_partitioned<P: RoutingPolicy>(&self, spec: &WorkloadSpec) -> Vec<DeviceWorkSlice> {
        let _ = P::POLICY_ID;
        self.dispatch.plan_dispatch(
            self.registry.profiles(),
            self.registry.base_weights(),
            self.memory.as_ref(),
            spec,
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;
    use crate::domain::accelerator_profile::{
        AcceleratorTopology, CustomAcceleratorProperties, CustomAcceleratorTopology,
        DispatchProfile, MemoryDomainId, MemoryProfile, NpuDeviceProperties, NpuTopology,
    };
    use crate::domain::regulation::MemoryDomainPolicy;
    use crate::domain::system::{DeviceInfo, DeviceVendor, PciBusId};
    use core::num::{NonZeroU32, NonZeroU64};

    fn make_profile(
        backend: &'static str,
        name: &str,
        vendor: DeviceVendor,
        kind: DeviceKind,
        pci: Option<&str>,
        ordinal: usize,
        total_bytes: Option<u64>,
    ) -> DeviceProfile {
        let info = DeviceInfo {
            backend,
            name: name.to_owned(),
            vendor,
            vendor_id: None,
            device_id: None,
            kind,
            pci_bus_id: pci.and_then(PciBusId::parse),
            backend_ordinal: ordinal,
            driver: None,
        };
        let topology = match kind {
            DeviceKind::Tpu => Some(AcceleratorTopology::Tpu(
                themis::TpuTopology::from_provider(themis::TpuDeviceProperties {
                    core_count: 8,
                    hbm_bytes_per_core: 32 * 1024 * 1024 * 1024,
                }),
            )),
            DeviceKind::Npu => Some(AcceleratorTopology::Npu(NpuTopology::from_provider(
                NpuDeviceProperties {
                    compute_cores: NonZeroU32::new(16),
                    matrix_tile_width: NonZeroU32::new(64),
                    on_chip_sram_bytes: NonZeroU64::new(32 * 1024 * 1024),
                    memory_tier: themis::MemoryTier::Dram,
                    memory_bytes: total_bytes.and_then(NonZeroU64::new),
                },
            ))),
            DeviceKind::Fpga | DeviceKind::Dsp | DeviceKind::Asic => {
                Some(AcceleratorTopology::Custom(
                    CustomAcceleratorTopology::from_provider(CustomAcceleratorProperties {
                        compute_units: NonZeroU32::new(8),
                        on_chip_sram_bytes: NonZeroU64::new(64 * 1024 * 1024),
                        memory_tier: if kind == DeviceKind::Dsp {
                            themis::MemoryTier::Dram
                        } else {
                            themis::MemoryTier::Hbm
                        },
                        memory_bytes: total_bytes.and_then(NonZeroU64::new),
                    }),
                ))
            }
            DeviceKind::Cpu => Some(AcceleratorTopology::Cpu(themis::CpuTopology::single_node(
                16,
            ))),
            _ => None,
        };
        let mut memory = MemoryProfile::from_device_info(&info, topology.as_ref());
        if let Some(bytes) = total_bytes {
            memory.total_bytes = Some(bytes);
        }
        let dispatch = DispatchProfile::from_device_info(&info, topology.as_ref());
        DeviceProfile {
            info,
            topology,
            memory,
            dispatch,
            limits: None,
        }
    }

    fn full_heterogeneous_registry() -> AcceleratorRouteRegistry {
        let mut reg = AcceleratorRouteRegistry::new();
        // 0: discrete CUDA GPU
        reg.register(
            make_profile(
                "cuda",
                "RTX 5090",
                DeviceVendor::Nvidia,
                DeviceKind::DiscreteGpu,
                Some("0000:01:00.0"),
                0,
                Some(32 * 1024 * 1024 * 1024),
            ),
            Some(4_000),
        );
        // 1: integrated DX12 GPU (unified host DRAM)
        reg.register(
            make_profile(
                "wgpu-dx12",
                "Intel Arc iGPU",
                DeviceVendor::Intel,
                DeviceKind::IntegratedGpu,
                None,
                0,
                Some(16 * 1024 * 1024 * 1024),
            ),
            Some(800),
        );
        // 2: virtual GPU
        reg.register(
            make_profile(
                "wgpu",
                "VirtIO GPU",
                DeviceVendor::Other(0x1AF4),
                DeviceKind::VirtualGpu,
                Some("0000:05:00.0"),
                0,
                Some(4 * 1024 * 1024 * 1024),
            ),
            Some(300),
        );
        // 3: software GPU
        reg.register(
            make_profile(
                "wgpu",
                "Lavapipe",
                DeviceVendor::Other(0),
                DeviceKind::SoftwareGpu,
                None,
                1,
                None,
            ),
            Some(50),
        );
        // 4: NPU (unified host DRAM)
        reg.register(
            make_profile(
                "npu",
                "Intel AI Boost",
                DeviceVendor::Intel,
                DeviceKind::Npu,
                None,
                0,
                Some(16 * 1024 * 1024 * 1024),
            ),
            Some(1_200),
        );
        // 5: TPU
        reg.register(
            make_profile(
                "pjrt",
                "TPU v5e",
                DeviceVendor::Google,
                DeviceKind::Tpu,
                None,
                0,
                Some(256 * 1024 * 1024 * 1024),
            ),
            Some(8_000),
        );
        // 6: FPGA
        reg.register(
            make_profile(
                "xrt",
                "Alveo U250",
                DeviceVendor::Xilinx,
                DeviceKind::Fpga,
                Some("0000:06:00.0"),
                0,
                Some(64 * 1024 * 1024 * 1024),
            ),
            Some(1_600),
        );
        // 7: DSP (unified host DRAM)
        reg.register(
            make_profile(
                "hexagon",
                "Hexagon DSP",
                DeviceVendor::Qualcomm,
                DeviceKind::Dsp,
                None,
                0,
                Some(16 * 1024 * 1024 * 1024),
            ),
            Some(400),
        );
        // 8: AI ASIC
        reg.register(
            make_profile(
                "neuron",
                "Trainium 2",
                DeviceVendor::Amazon,
                DeviceKind::Asic,
                None,
                0,
                Some(96 * 1024 * 1024 * 1024),
            ),
            Some(6_000),
        );
        // 9: Host CPU (unified host DRAM)
        reg.register(
            make_profile(
                "host",
                "Host CPU",
                DeviceVendor::HostCpu,
                DeviceKind::Cpu,
                None,
                0,
                Some(64 * 1024 * 1024 * 1024),
            ),
            Some(300),
        );
        // 10: Other
        reg.register(
            make_profile(
                "custom",
                "Unknown Co-Proc",
                DeviceVendor::Other(0xDEAD),
                DeviceKind::Other,
                None,
                0,
                None,
            ),
            Some(100),
        );
        reg
    }

    #[test]
    fn device_kind_and_execution_model_sets_cover_all_variants() {
        let all_kinds = [
            DeviceKind::DiscreteGpu,
            DeviceKind::IntegratedGpu,
            DeviceKind::VirtualGpu,
            DeviceKind::SoftwareGpu,
            DeviceKind::Npu,
            DeviceKind::Tpu,
            DeviceKind::Fpga,
            DeviceKind::Dsp,
            DeviceKind::Asic,
            DeviceKind::Cpu,
            DeviceKind::Other,
        ];
        for k in all_kinds {
            assert!(DeviceKindSet::ALL.contains(DeviceKindSet::from_kind(k)));
        }
        assert!(DeviceKindSet::ALL_MATRIX.contains(DeviceKindSet::NPU));
        assert!(DeviceKindSet::ALL_MATRIX.contains(DeviceKindSet::TPU));
        assert!(DeviceKindSet::ALL_MATRIX.contains(DeviceKindSet::ASIC));
        assert!(DeviceKindSet::ALL_DATAFLOW.contains(DeviceKindSet::FPGA));
        assert!(DeviceKindSet::ALL_DATAFLOW.contains(DeviceKindSet::DSP));
        assert!(!DeviceKindSet::ALL_HARDWARE.contains(DeviceKindSet::SOFTWARE_GPU));
        assert!(!DeviceKindSet::ALL_HARDWARE.contains(DeviceKindSet::CPU));

        let all_models = [
            ExecutionModel::Simt,
            ExecutionModel::SimdMimd,
            ExecutionModel::SystolicArray,
            ExecutionModel::NeuralEngine,
            ExecutionModel::Dataflow,
            ExecutionModel::GraphCompiled,
        ];
        for m in all_models {
            assert!(ExecutionModelSet::ALL.contains(ExecutionModelSet::from_model(m)));
        }
    }

    #[test]
    fn routes_across_all_eleven_device_kinds_and_all_four_policies() {
        let router = HeterogeneousRouter::new(full_heterogeneous_registry());

        // Throughput favors TPU (idx 5) for large BF16 tensor contraction.
        let tpu_stage = StageSpec::new(1, WorkloadKind::TensorContraction, 65_536)
            .with_constraints(RouteConstraints::new().with_required_precision(PrecisionSet::BF16));
        assert_eq!(
            router
                .route_stage::<ThroughputPolicy>(&tpu_stage)
                .unwrap()
                .device_index,
            5
        );

        // Low-latency favors CPU (idx 9) for tiny dynamic stage.
        let tiny = StageSpec::new(2, WorkloadKind::GeneralCompute, 32)
            .with_constraints(RouteConstraints::new().with_dynamic_shapes(true));
        assert_eq!(
            router
                .route_stage::<LowLatencyPolicy>(&tiny)
                .unwrap()
                .device_index,
            9
        );

        // Low-power favors NPU (idx 4) for quantized inference.
        let quant = StageSpec::new(3, WorkloadKind::QuantizedInference, 8_192)
            .with_constraints(RouteConstraints::new().with_required_precision(PrecisionSet::I8));
        assert_eq!(
            router
                .route_stage::<LowPowerPolicy>(&quant)
                .unwrap()
                .device_index,
            4
        );

        // Explicit FPGA dataflow stencil routing.
        let fpga_stage = StageSpec::new(4, WorkloadKind::StencilPde, 32_768).with_constraints(
            RouteConstraints::new()
                .with_allowed_execution_models(ExecutionModelSet::DATAFLOW)
                .with_allowed_kinds(DeviceKindSet::FPGA),
        );
        assert_eq!(
            router
                .route_stage::<ThroughputPolicy>(&fpga_stage)
                .unwrap()
                .device_index,
            6
        );

        // Explicit ASIC routing.
        let asic_stage = StageSpec::new(5, WorkloadKind::GraphExecutable, 32_768)
            .with_constraints(RouteConstraints::new().with_allowed_kinds(DeviceKindSet::ASIC));
        assert_eq!(
            router
                .route_stage::<ThroughputPolicy>(&asic_stage)
                .unwrap()
                .device_index,
            8
        );

        // F64 precision rejects NPU/TPU/FPGA/DSP/ASIC and picks DiscreteGpu (idx 0).
        let f64_stage = StageSpec::new(6, WorkloadKind::DenseLinearAlgebra, 16_384)
            .with_constraints(RouteConstraints::new().with_required_precision(PrecisionSet::F64));
        assert_eq!(
            router
                .route_stage::<ThroughputPolicy>(&f64_stage)
                .unwrap()
                .device_index,
            0
        );

        // Software GPU rejected by default, accepted when explicitly allowed.
        let sw_only = StageSpec::new(7, WorkloadKind::GeneralCompute, 512).with_constraints(
            RouteConstraints::new().with_allowed_kinds(DeviceKindSet::SOFTWARE_GPU),
        );
        assert!(
            router
                .route_stage::<ThroughputPolicy>(&sw_only)
                .unwrap()
                .fell_back
        );
        let sw_ok = StageSpec::new(7, WorkloadKind::GeneralCompute, 512).with_constraints(
            RouteConstraints::new()
                .with_allowed_kinds(DeviceKindSet::SOFTWARE_GPU)
                .with_allow_software_gpu(true),
        );
        let assigned = router.route_stage::<ThroughputPolicy>(&sw_ok).unwrap();
        assert_eq!(assigned.device_index, 3);
        assert!(!assigned.fell_back);
    }

    #[test]
    fn viterbi_avoids_pcie_ping_pong_and_honors_direct_peer_links() {
        let mut reg = AcceleratorRouteRegistry::new();
        let gpu0 = reg.register(
            make_profile(
                "cuda",
                "RTX 5090 #0",
                DeviceVendor::Nvidia,
                DeviceKind::DiscreteGpu,
                Some("0000:01:00.0"),
                0,
                Some(32 * 1024 * 1024 * 1024),
            ),
            Some(1_000),
        );
        let gpu1 = reg.register(
            make_profile(
                "cuda",
                "RTX 5090 #1",
                DeviceVendor::Nvidia,
                DeviceKind::DiscreteGpu,
                Some("0000:02:00.0"),
                1,
                Some(32 * 1024 * 1024 * 1024),
            ),
            Some(1_150),
        );
        let tpu0 = reg.register(
            make_profile(
                "pjrt",
                "TPU #0",
                DeviceVendor::Google,
                DeviceKind::Tpu,
                None,
                0,
                Some(128 * 1024 * 1024 * 1024),
            ),
            Some(2_000),
        );
        let tpu1 = reg.register(
            make_profile(
                "pjrt",
                "TPU #1",
                DeviceVendor::Google,
                DeviceKind::Tpu,
                None,
                1,
                Some(128 * 1024 * 1024 * 1024),
            ),
            Some(2_200),
        );

        let stages = vec![
            StageSpec::new(0, WorkloadKind::GeneralCompute, 16_384).with_constraints(
                RouteConstraints::new().with_allowed_kinds(DeviceKindSet::DISCRETE_GPU),
            ),
            StageSpec::new(1, WorkloadKind::DenseLinearAlgebra, 16_384)
                .with_transfer_bytes(64 * 1024 * 1024)
                .with_predecessors(vec![0])
                .with_constraints(
                    RouteConstraints::new().with_allowed_kinds(DeviceKindSet::DISCRETE_GPU),
                ),
            StageSpec::new(2, WorkloadKind::GeneralCompute, 16_384)
                .with_transfer_bytes(64 * 1024 * 1024)
                .with_predecessors(vec![1])
                .with_constraints(
                    RouteConstraints::new().with_allowed_kinds(DeviceKindSet::DISCRETE_GPU),
                ),
        ];

        // Without peer links, LocalityFirst keeps all 3 stages on gpu1 (zero PCIe hops).
        let router = HeterogeneousRouter::new(reg.clone());
        let plan = router.route_pipeline::<LocalityFirstPolicy>(&stages);
        assert_eq!(plan.assignments[0].device_index, gpu1);
        assert_eq!(plan.assignments[1].device_index, gpu1);
        assert_eq!(plan.assignments[2].device_index, gpu1);
        assert_eq!(plan.total_transfer_penalty, 0.0);

        // Register explicit NVLink between gpu0 and gpu1.
        assert!(reg.register_peer_link(gpu0, gpu1));
        assert_eq!(
            reg.transfer_plan(gpu0, gpu1).path,
            InterconnectKind::DirectPeer
        );
        // Same-vendor TPU pair uses DirectPeer automatically (ICI mesh).
        assert_eq!(
            reg.transfer_plan(tpu0, tpu1).path,
            InterconnectKind::DirectPeer
        );
    }

    #[test]
    fn critical_pressure_sheds_shared_unified_domain_and_invalidates_cache() {
        let reg = full_heterogeneous_registry();
        let memory = Arc::new(SystemMemoryRegulator::new());
        memory.register_domain(
            MemoryDomainId::HOST_UNIFIED,
            MemoryDomainPolicy {
                soft_limit_bytes: 512,
                hard_limit_bytes: 1_024,
            },
        );
        let dispatch = Arc::new(AdaptiveDispatchRegulator::new());
        let router = HeterogeneousRouter::with_regulators(reg, memory.clone(), dispatch);

        let stages = vec![StageSpec::new(0, WorkloadKind::GeneralCompute, 16_384)];
        let first = router.route_pipeline_cached::<LowPowerPolicy>(&stages);
        assert!(!first.cache_hit);
        assert!(
            router.registry().profiles()[first.assignments[0].device_index]
                .memory
                .locality
                .unified_with_host
        );

        let second = router.route_pipeline_cached::<LowPowerPolicy>(&stages);
        assert!(second.cache_hit);
        assert_eq!(router.cache_stats().hits, 1);

        // Drive HOST_UNIFIED into Critical pressure -> CPU/iGPU/NPU/DSP shed together!
        let _hold = memory
            .admit_allocation(
                MemoryDomainId::HOST_UNIFIED,
                themis::MemoryTier::Dram,
                1_024,
            )
            .unwrap();
        let after_pressure = router.route_pipeline_cached::<LowPowerPolicy>(&stages);
        assert!(!after_pressure.cache_hit);
        let chosen = &router.registry().profiles()[after_pressure.assignments[0].device_index];
        assert!(!chosen.memory.locality.unified_with_host);

        // Telemetry update bumps epoch and invalidates cached route.
        let prev_epoch = router.telemetry_epoch();
        router.record_telemetry(DispatchTelemetry {
            device_index: after_pressure.assignments[0].device_index,
            kind: WorkloadKind::GeneralCompute,
            items_processed: 0,
            elapsed_nanos: 0,
            failed: true,
        });
        assert_eq!(router.telemetry_epoch(), prev_epoch + 1);
        let after_telem = router.route_pipeline_cached::<LowPowerPolicy>(&stages);
        assert!(!after_telem.cache_hit);
    }

    #[test]
    fn dag_routing_handles_fan_in_without_panic() {
        let router = HeterogeneousRouter::new(full_heterogeneous_registry());
        let stages = vec![
            StageSpec::new(0, WorkloadKind::TensorContraction, 32_768),
            StageSpec::new(1, WorkloadKind::QuantizedInference, 8_192),
            StageSpec::new(2, WorkloadKind::DenseLinearAlgebra, 16_384)
                .with_transfer_bytes(16 * 1024 * 1024)
                .with_predecessors(vec![0, 1])
                .with_constraints(
                    RouteConstraints::new().with_required_precision(PrecisionSet::F64),
                ),
        ];
        let plan = router.route_pipeline::<ThroughputPolicy>(&stages);
        assert_eq!(plan.assignments.len(), 3);
        assert_eq!(plan.assignments[2].device_index, 0);
        assert!(plan.assignments[2].incoming_transfer.is_some());
    }

    #[test]
    fn viterbi_preserves_valid_prefix_when_tail_or_middle_stage_is_unroutable() {
        let router = HeterogeneousRouter::new(full_heterogeneous_registry());
        let unroutable = RouteConstraints::new().with_allowed_kinds(DeviceKindSet::NONE);
        let stages = vec![
            StageSpec::new(10, WorkloadKind::TensorContraction, 16_384),
            StageSpec::new(11, WorkloadKind::GeneralCompute, 8_192)
                .with_predecessors(vec![0])
                .with_constraints(unroutable),
            StageSpec::new(12, WorkloadKind::DenseLinearAlgebra, 16_384).with_predecessors(vec![1]),
            StageSpec::new(13, WorkloadKind::GeneralCompute, 4_096)
                .with_predecessors(vec![2])
                .with_constraints(unroutable),
        ];
        let plan = router.route_pipeline::<ThroughputPolicy>(&stages);
        let ids: Vec<u32> = plan.assignments.iter().map(|a| a.stage_id).collect();
        assert_eq!(ids, vec![10, 12]);
    }

    #[test]
    fn route_decision_cache_concurrent_read_hits_and_zero_alloc_key_parity() {
        let router = HeterogeneousRouter::new(full_heterogeneous_registry());
        let stages = vec![StageSpec::new(0, WorkloadKind::TensorContraction, 8_192)];
        let pressures: Vec<MemoryPressure> = router
            .registry()
            .profiles()
            .iter()
            .map(|p| {
                router
                    .memory()
                    .domain_pressure(p.memory.locality.memory_domain)
            })
            .collect();
        let k_slice = RouteCacheKey::compute(
            router.registry().fingerprint(),
            router.telemetry_epoch(),
            ThroughputPolicy::POLICY_ID,
            &pressures,
            &stages,
        );
        let k_iter = RouteCacheKey::compute_with_pressures(
            router.registry().fingerprint(),
            router.telemetry_epoch(),
            ThroughputPolicy::POLICY_ID,
            pressures.iter().copied(),
            &stages,
        );
        assert_eq!(k_slice, k_iter);

        let mut cache = RouteDecisionCache::new(4);
        assert!(cache.get_shared(&k_iter).is_none());
        let plan = router.route_pipeline::<ThroughputPolicy>(&stages);
        cache.insert(k_iter, plan.clone());
        let shared_ref: &RouteDecisionCache = &cache;
        let hit = shared_ref.get_shared(&k_iter).unwrap();
        assert!(hit.cache_hit);
        assert_eq!(hit.assignments, plan.assignments);
        assert_eq!(shared_ref.stats().hits, 1);
        assert_eq!(shared_ref.stats().misses, 1);
        assert!(cache.get(&k_iter).unwrap().cache_hit);
        assert_eq!(cache.stats().hits, 2);
    }
}
