//! Architecture-neutral device profiles, memory domains, topology snapshots,
//! and transfer plans connecting Hephaestus to **Themis** (locality & topology),
//! **Moirai** (dispatch regulation), and **Mnemosyne** (memory regulation).
//!
//! These contracts generalize beyond GPUs to cover CPUs, discrete and
//! integrated GPUs, NPUs, TPUs, FPGAs, DSPs, and custom AI ASICs while
//! remaining compatible with published `themis-topology 0.11.6`.

use core::num::{NonZeroU32, NonZeroU64};

use crate::domain::device::DeviceLimits;
use crate::domain::system::{DeviceInfo, DeviceKind, PciBusId};

/// Physical memory-domain identifier used for shared budget and pressure
/// regulation (e.g. by Mnemosyne).
///
/// Unified-memory devices (host CPU, integrated GPUs, on-die NPUs, Apple
/// Silicon) share [`MemoryDomainId::HOST_UNIFIED`], ensuring aggregate memory
/// pressure across them is tracked as one pool rather than over-subscribed per
/// device. Discrete PCIe accelerators receive distinct domain IDs derived from
/// their PCI bus address (or `(backend, ordinal)` when PCI info is absent).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemoryDomainId(u64);

impl MemoryDomainId {
    /// Unified host DRAM domain shared by CPU, iGPUs, and on-die NPUs.
    pub const HOST_UNIFIED: Self = Self(0);

    /// Return `true` when this domain is [`Self::HOST_UNIFIED`].
    #[must_use]
    #[inline]
    pub const fn is_host_unified(self) -> bool {
        self.0 == 0
    }

    /// Return the underlying raw domain key.
    #[must_use]
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Construct a discrete memory-domain ID from a canonical PCI bus address.
    ///
    /// Bit 63 is set so PCI-derived IDs are disjoint from [`Self::HOST_UNIFIED`]
    /// and from [`Self::from_backend_ordinal`] IDs.
    #[must_use]
    pub const fn from_pci_bus_id(bus: PciBusId) -> Self {
        let domain_bits = (bus.domain as u64) & 0x007F_FFFF_FFFF;
        let packed = (1_u64 << 63)
            | (domain_bits << 24)
            | ((bus.bus as u64) << 16)
            | ((bus.device as u64) << 8)
            | (bus.function as u64);
        Self(packed)
    }

    /// Construct a deterministic discrete memory-domain ID from a backend name
    /// and backend-local ordinal when no PCI bus address is available.
    ///
    /// Bit 62 is set and bit 63 is cleared so these IDs are always non-zero and
    /// disjoint from [`Self::from_pci_bus_id`].
    #[must_use]
    pub const fn from_backend_ordinal(backend: &str, ordinal: usize) -> Self {
        let bytes = backend.as_bytes();
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut i = 0;
        while i < bytes.len() {
            hash ^= bytes[i] as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3_u64);
            i += 1;
        }
        let ord_bytes = (ordinal as u64).to_le_bytes();
        let mut j = 0;
        while j < ord_bytes.len() {
            hash ^= ord_bytes[j] as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3_u64);
            j += 1;
        }
        Self((hash | (1_u64 << 62)) & !(1_u64 << 63))
    }
}

/// Provider-supplied properties for Neural Processing Units (NPUs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NpuDeviceProperties {
    /// Neural/AI engine core count (`None` when unreported).
    pub compute_cores: Option<NonZeroU32>,
    /// Native matrix tile width in elements (`None` when unreported).
    pub matrix_tile_width: Option<NonZeroU32>,
    /// On-chip SRAM/scratchpad capacity in bytes (`None` when unreported).
    pub on_chip_sram_bytes: Option<NonZeroU64>,
    /// Primary memory tier visible to the NPU.
    pub memory_tier: themis::MemoryTier,
    /// Primary memory capacity in bytes (`None` when unreported).
    pub memory_bytes: Option<NonZeroU64>,
}

/// NPU topology snapshot complementing `themis::GpuTopology` and
/// `themis::TpuTopology` until promoted upstream into Themis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NpuTopology {
    properties: NpuDeviceProperties,
}

impl NpuTopology {
    /// Construct an NPU topology snapshot from provider-reported properties.
    #[must_use]
    pub const fn from_provider(properties: NpuDeviceProperties) -> Self {
        Self { properties }
    }

    /// Neural/AI engine core count, when reported.
    #[must_use]
    pub const fn compute_cores(&self) -> Option<NonZeroU32> {
        self.properties.compute_cores
    }

    /// Native matrix tile width in elements, when reported.
    #[must_use]
    pub const fn matrix_tile_width(&self) -> Option<NonZeroU32> {
        self.properties.matrix_tile_width
    }

    /// On-chip SRAM/scratchpad capacity in bytes, when reported.
    #[must_use]
    pub const fn on_chip_sram_bytes(&self) -> Option<NonZeroU64> {
        self.properties.on_chip_sram_bytes
    }

    /// Primary memory tier visible to the NPU.
    #[must_use]
    pub const fn memory_tier(&self) -> themis::MemoryTier {
        self.properties.memory_tier
    }

    /// Primary memory capacity in bytes, when reported.
    #[must_use]
    pub const fn memory_bytes(&self) -> Option<NonZeroU64> {
        self.properties.memory_bytes
    }
}

/// Provider-supplied properties for FPGAs, DSPs, and custom AI ASICs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CustomAcceleratorProperties {
    /// Coarse compute-unit or processing-tile count (`None` when unreported).
    pub compute_units: Option<NonZeroU32>,
    /// On-chip SRAM/BRAM capacity in bytes (`None` when unreported).
    pub on_chip_sram_bytes: Option<NonZeroU64>,
    /// Primary memory tier attached to the accelerator.
    pub memory_tier: themis::MemoryTier,
    /// Primary memory capacity in bytes (`None` when unreported).
    pub memory_bytes: Option<NonZeroU64>,
}

/// Topology snapshot for FPGAs, DSPs, and custom AI ASICs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomAcceleratorTopology {
    properties: CustomAcceleratorProperties,
}

impl CustomAcceleratorTopology {
    /// Construct a custom accelerator topology snapshot from provider properties.
    #[must_use]
    pub const fn from_provider(properties: CustomAcceleratorProperties) -> Self {
        Self { properties }
    }

    /// Compute-unit count, when reported.
    #[must_use]
    pub const fn compute_units(&self) -> Option<NonZeroU32> {
        self.properties.compute_units
    }

    /// On-chip SRAM/BRAM capacity in bytes, when reported.
    #[must_use]
    pub const fn on_chip_sram_bytes(&self) -> Option<NonZeroU64> {
        self.properties.on_chip_sram_bytes
    }

    /// Primary memory tier attached to the accelerator.
    #[must_use]
    pub const fn memory_tier(&self) -> themis::MemoryTier {
        self.properties.memory_tier
    }

    /// Primary memory capacity in bytes, when reported.
    #[must_use]
    pub const fn memory_bytes(&self) -> Option<NonZeroU64> {
        self.properties.memory_bytes
    }
}

/// Architecture-neutral topology snapshot across CPUs, GPUs, TPUs, NPUs, and
/// custom accelerators.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcceleratorTopology {
    /// GPU topology snapshot from Themis.
    Gpu(themis::GpuTopology),
    /// TPU topology snapshot from Themis.
    Tpu(themis::TpuTopology),
    /// CPU NUMA/cache/core topology snapshot from Themis.
    Cpu(themis::CpuTopology),
    /// NPU topology snapshot.
    Npu(NpuTopology),
    /// Custom accelerator (FPGA, DSP, ASIC) topology snapshot.
    Custom(CustomAcceleratorTopology),
}

impl AcceleratorTopology {
    /// Return the primary memory tier represented by this topology.
    #[must_use]
    pub const fn memory_tier(&self) -> themis::MemoryTier {
        match self {
            Self::Gpu(topo) => topo.memory_tier(),
            Self::Tpu(_) => themis::MemoryTier::Hbm,
            Self::Cpu(_) => themis::MemoryTier::Dram,
            Self::Npu(topo) => topo.memory_tier(),
            Self::Custom(topo) => topo.memory_tier(),
        }
    }

    /// Return primary memory capacity in bytes, when reported.
    #[must_use]
    pub const fn memory_bytes(&self) -> Option<u64> {
        match self {
            Self::Gpu(topo) => match topo.memory_bytes() {
                Some(bytes) => Some(bytes.get()),
                None => None,
            },
            Self::Tpu(topo) => {
                let total = topo.total_hbm_bytes();
                if total > 0 { Some(total) } else { None }
            }
            Self::Cpu(_) => None,
            Self::Npu(topo) => match topo.memory_bytes() {
                Some(bytes) => Some(bytes.get()),
                None => None,
            },
            Self::Custom(topo) => match topo.memory_bytes() {
                Some(bytes) => Some(bytes.get()),
                None => None,
            },
        }
    }

    /// Return on-chip SRAM/scratchpad capacity in bytes, when reported.
    #[must_use]
    pub const fn on_chip_sram_bytes(&self) -> Option<u64> {
        match self {
            Self::Gpu(_) | Self::Tpu(_) | Self::Cpu(_) => None,
            Self::Npu(topo) => match topo.on_chip_sram_bytes() {
                Some(bytes) => Some(bytes.get()),
                None => None,
            },
            Self::Custom(topo) => match topo.on_chip_sram_bytes() {
                Some(bytes) => Some(bytes.get()),
                None => None,
            },
        }
    }

    /// Borrow as a GPU topology when this variant is [`Self::Gpu`].
    #[must_use]
    pub const fn as_gpu(&self) -> Option<&themis::GpuTopology> {
        match self {
            Self::Gpu(topo) => Some(topo),
            _ => None,
        }
    }

    /// Borrow as a TPU topology when this variant is [`Self::Tpu`].
    #[must_use]
    pub const fn as_tpu(&self) -> Option<&themis::TpuTopology> {
        match self {
            Self::Tpu(topo) => Some(topo),
            _ => None,
        }
    }

    /// Borrow as a CPU topology when this variant is [`Self::Cpu`].
    #[must_use]
    pub const fn as_cpu(&self) -> Option<&themis::CpuTopology> {
        match self {
            Self::Cpu(topo) => Some(topo),
            _ => None,
        }
    }

    /// Borrow as an NPU topology when this variant is [`Self::Npu`].
    #[must_use]
    pub const fn as_npu(&self) -> Option<&NpuTopology> {
        match self {
            Self::Npu(topo) => Some(topo),
            _ => None,
        }
    }

    /// Borrow as a custom accelerator topology when this variant is [`Self::Custom`].
    #[must_use]
    pub const fn as_custom(&self) -> Option<&CustomAcceleratorTopology> {
        match self {
            Self::Custom(topo) => Some(topo),
            _ => None,
        }
    }
}

/// Physical locality binding of a device in the Themis hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLocality {
    /// Nearest host NUMA node, when reported by the OS or driver.
    pub numa_node: Option<themis::NumaNodeId>,
    /// Coarse locality domain ID, when reported.
    pub locality_domain: Option<themis::LocalityDomainId>,
    /// Memory domain used for shared budget and pressure tracking.
    pub memory_domain: MemoryDomainId,
    /// Whether this device directly shares coherent memory with the host CPU.
    pub unified_with_host: bool,
}

impl DeviceLocality {
    /// Compute the preferred `themis::PlacementHint` for allocating memory on
    /// or staging memory for this device.
    #[must_use]
    pub const fn preferred_placement_hint(
        &self,
        primary_tier: themis::MemoryTier,
    ) -> themis::PlacementHint {
        if (self.unified_with_host || matches!(primary_tier, themis::MemoryTier::Dram))
            && let Some(node) = self.numa_node
        {
            return themis::PlacementHint::Numa(node);
        }
        themis::PlacementHint::Tier(primary_tier)
    }
}

/// Memory characteristics exposed to Mnemosyne for pool budgeting and staging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryProfile {
    /// Primary memory tier of the device.
    pub primary_tier: themis::MemoryTier,
    /// Host/device locality and shared memory-domain identity.
    pub locality: DeviceLocality,
    /// Total reported memory capacity in bytes, when known.
    pub total_bytes: Option<u64>,
    /// Currently available (free) memory in bytes, when reported dynamically.
    pub available_bytes: Option<u64>,
    /// On-chip SRAM/scratchpad capacity in bytes, when known.
    pub on_chip_sram_bytes: Option<u64>,
    /// Whether the backend can benefit from `MemoryTier::HostPinned` DMA staging.
    pub supports_host_pinned_staging: bool,
    /// Whether the device supports zero-copy coherent access to host memory.
    pub supports_unified_zero_copy: bool,
}

impl MemoryProfile {
    /// Derive a conservative default [`MemoryProfile`] from device identity
    /// and an optional topology snapshot.
    #[must_use]
    pub fn from_device_info(info: &DeviceInfo, topology: Option<&AcceleratorTopology>) -> Self {
        let unified_with_host = info.kind.is_unified_memory_default();
        let primary_tier = topology.map_or_else(
            || {
                if unified_with_host {
                    themis::MemoryTier::Dram
                } else if matches!(info.kind, DeviceKind::Tpu | DeviceKind::Asic) {
                    themis::MemoryTier::Hbm
                } else {
                    themis::MemoryTier::Device
                }
            },
            AcceleratorTopology::memory_tier,
        );
        let memory_domain = if unified_with_host {
            MemoryDomainId::HOST_UNIFIED
        } else if let Some(bus) = info.pci_bus_id {
            MemoryDomainId::from_pci_bus_id(bus)
        } else {
            MemoryDomainId::from_backend_ordinal(info.backend, info.backend_ordinal)
        };
        let numa_node = if info.kind.is_cpu() {
            themis::try_current_numa_node()
        } else {
            info.pci_bus_id.and_then(PciBusId::detect_numa_node)
        };
        Self {
            primary_tier,
            locality: DeviceLocality {
                numa_node,
                locality_domain: None,
                memory_domain,
                unified_with_host,
            },
            total_bytes: topology.and_then(AcceleratorTopology::memory_bytes),
            available_bytes: None,
            on_chip_sram_bytes: topology.and_then(AcceleratorTopology::on_chip_sram_bytes),
            supports_host_pinned_staging: !unified_with_host
                && !matches!(info.kind, DeviceKind::SoftwareGpu),
            supports_unified_zero_copy: unified_with_host,
        }
    }
}

/// Hardware execution model guiding kernel vs. graph dispatch selection.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionModel {
    /// Single-Instruction Multiple-Threads (CUDA, ROCm, WGPU/Vulkan, Metal GPUs).
    Simt,
    /// Host CPU SIMD lanes + MIMD threads.
    SimdMimd,
    /// Systolic matrix array (Google TPU, matrix ASICs).
    SystolicArray,
    /// Dedicated neural-inference engine (NPUs).
    NeuralEngine,
    /// Spatial/reconfigurable dataflow fabric (FPGAs, dataflow ASICs).
    Dataflow,
    /// Ahead-of-time compiled static-graph accelerator.
    GraphCompiled,
}

/// Bitflag set of numeric precisions supported or preferred by a device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PrecisionSet(u32);

impl PrecisionSet {
    /// Empty precision set.
    pub const NONE: Self = Self(0);
    /// IEEE-754 64-bit floating point.
    pub const F64: Self = Self(1 << 0);
    /// IEEE-754 32-bit floating point.
    pub const F32: Self = Self(1 << 1);
    /// TensorFloat-32.
    pub const TF32: Self = Self(1 << 2);
    /// IEEE-754 16-bit floating point.
    pub const F16: Self = Self(1 << 3);
    /// Brain floating point (`bfloat16`).
    pub const BF16: Self = Self(1 << 4);
    /// 8-bit floating point (E4M3).
    pub const FP8_E4M3: Self = Self(1 << 5);
    /// 8-bit floating point (E5M2).
    pub const FP8_E5M2: Self = Self(1 << 6);
    /// Signed 32-bit integer.
    pub const I32: Self = Self(1 << 7);
    /// Unsigned 32-bit integer.
    pub const U32: Self = Self(1 << 8);
    /// Signed 16-bit integer.
    pub const I16: Self = Self(1 << 9);
    /// Signed 8-bit integer.
    pub const I8: Self = Self(1 << 10);
    /// 4-bit quantized integer.
    pub const I4: Self = Self(1 << 11);

    const ALL_MASK: u32 = (1 << 12) - 1;

    /// Return the raw bit representation.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Construct a precision set, discarding unknown high bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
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

    /// Return `true` when `self` contains every precision in `required`.
    #[must_use]
    pub const fn contains_all(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Return `true` when `self` shares at least one precision with `other`.
    #[must_use]
    pub const fn contains_any(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Return `true` when no precision flags are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// High-level computational workload class for Moirai dispatch routing.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WorkloadKind {
    /// General-purpose data-parallel compute.
    GeneralCompute = 0,
    /// Dense linear algebra (BLAS, Cholesky/LU/QR/SVD).
    DenseLinearAlgebra = 1,
    /// Matrix multiplication and tensor contractions.
    TensorContraction = 2,
    /// Low-bit quantized neural inference (INT8/INT4/FP8).
    QuantizedInference = 3,
    /// Sparse matrix and graph operations.
    SparseLinearAlgebra = 4,
    /// Multidimensional spectral transforms (FFT/DCT).
    SpectralFft = 5,
    /// Stencil, finite-difference, and PDE solvers.
    StencilPde = 6,
    /// Ahead-of-time compiled static graph programs.
    GraphExecutable = 7,
}

impl WorkloadKind {
    /// Return a compact discriminant suitable for telemetry map keys.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::GeneralCompute => 0,
            Self::DenseLinearAlgebra => 1,
            Self::TensorContraction => 2,
            Self::QuantizedInference => 3,
            Self::SparseLinearAlgebra => 4,
            Self::SpectralFft => 5,
            Self::StencilPde => 6,
            Self::GraphExecutable => 7,
        }
    }
}

/// Bitflag set of supported [`WorkloadKind`] values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WorkloadKindSet(u32);

impl WorkloadKindSet {
    /// Empty workload set.
    pub const NONE: Self = Self(0);
    /// [`WorkloadKind::GeneralCompute`].
    pub const GENERAL_COMPUTE: Self = Self(1 << 0);
    /// [`WorkloadKind::DenseLinearAlgebra`].
    pub const DENSE_LINEAR_ALGEBRA: Self = Self(1 << 1);
    /// [`WorkloadKind::TensorContraction`].
    pub const TENSOR_CONTRACTION: Self = Self(1 << 2);
    /// [`WorkloadKind::QuantizedInference`].
    pub const QUANTIZED_INFERENCE: Self = Self(1 << 3);
    /// [`WorkloadKind::SparseLinearAlgebra`].
    pub const SPARSE_LINEAR_ALGEBRA: Self = Self(1 << 4);
    /// [`WorkloadKind::SpectralFft`].
    pub const SPECTRAL_FFT: Self = Self(1 << 5);
    /// [`WorkloadKind::StencilPde`].
    pub const STENCIL_PDE: Self = Self(1 << 6);
    /// [`WorkloadKind::GraphExecutable`].
    pub const GRAPH_EXECUTABLE: Self = Self(1 << 7);

    /// Default workload set supported by SIMT GPUs.
    pub const ALL_SIMT: Self = Self(
        Self::GENERAL_COMPUTE.0
            | Self::DENSE_LINEAR_ALGEBRA.0
            | Self::TENSOR_CONTRACTION.0
            | Self::QUANTIZED_INFERENCE.0
            | Self::SPARSE_LINEAR_ALGEBRA.0
            | Self::SPECTRAL_FFT.0
            | Self::STENCIL_PDE.0,
    );

    /// Default workload set supported by the host CPU.
    pub const ALL_CPU: Self = Self(Self::ALL_SIMT.0 | Self::GRAPH_EXECUTABLE.0);

    /// Default workload set supported by matrix accelerators (NPU/TPU/ASIC).
    pub const ALL_MATRIX: Self =
        Self(Self::TENSOR_CONTRACTION.0 | Self::QUANTIZED_INFERENCE.0 | Self::GRAPH_EXECUTABLE.0);

    /// Construct a singleton set for `kind`.
    #[must_use]
    pub const fn from_kind(kind: WorkloadKind) -> Self {
        Self(1_u32 << kind.code())
    }

    /// Return the union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return `true` when `self` includes `kind`.
    #[must_use]
    pub const fn contains(self, kind: WorkloadKind) -> bool {
        (self.0 & (1_u32 << kind.code())) != 0
    }

    /// Return `true` when no workloads are enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Relative launch-latency tier ordered from lowest to highest dispatch cost.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LaunchOverhead {
    /// Direct in-process CPU execution.
    DirectCpu = 0,
    /// Low-latency unified/local accelerator submission.
    LowLatencyLocal = 1,
    /// Discrete driver-queued kernel launch.
    DriverQueued = 2,
    /// Compiled graph/runtime submission with highest setup overhead.
    GraphCompiled = 3,
}

/// Dispatch-capability metadata exposed to Moirai's scheduler and regulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchProfile {
    /// Primary execution model.
    pub execution_model: ExecutionModel,
    /// All numeric precisions supported by the device.
    pub supported_precisions: PrecisionSet,
    /// Native/fast-path precisions preferred by the device.
    pub preferred_precisions: PrecisionSet,
    /// Supported workload classes.
    pub supported_workloads: WorkloadKindSet,
    /// Relative launch overhead tier.
    pub launch_overhead: LaunchOverhead,
    /// Preferred work-item alignment when partitioning across devices.
    pub preferred_alignment: usize,
    /// Recommended maximum concurrent command queues / streams.
    pub max_concurrent_queues: u32,
    /// Whether the device supports dynamic runtime tensor shapes.
    pub supports_dynamic_shapes: bool,
    /// Whether host work can overlap asynchronously with device execution.
    pub supports_async_overlap: bool,
    /// Minimum item count below which launch overhead typically dominates.
    pub min_efficient_work_items: usize,
}

impl DispatchProfile {
    /// Construct architecture-appropriate defaults from `info` and an optional
    /// topology snapshot.
    #[must_use]
    pub fn from_device_info(info: &DeviceInfo, _topology: Option<&AcceleratorTopology>) -> Self {
        match info.kind {
            DeviceKind::DiscreteGpu => Self {
                execution_model: ExecutionModel::Simt,
                supported_precisions: PrecisionSet::F32
                    .union(PrecisionSet::I32)
                    .union(PrecisionSet::U32)
                    .union(PrecisionSet::F16)
                    .union(PrecisionSet::BF16)
                    .union(PrecisionSet::F64),
                preferred_precisions: PrecisionSet::F32
                    .union(PrecisionSet::F16)
                    .union(PrecisionSet::BF16),
                supported_workloads: WorkloadKindSet::ALL_SIMT,
                launch_overhead: LaunchOverhead::DriverQueued,
                preferred_alignment: 256,
                max_concurrent_queues: 4,
                supports_dynamic_shapes: true,
                supports_async_overlap: true,
                min_efficient_work_items: 4096,
            },
            DeviceKind::IntegratedGpu => Self {
                execution_model: ExecutionModel::Simt,
                supported_precisions: PrecisionSet::F32
                    .union(PrecisionSet::I32)
                    .union(PrecisionSet::U32)
                    .union(PrecisionSet::F16),
                preferred_precisions: PrecisionSet::F32.union(PrecisionSet::F16),
                supported_workloads: WorkloadKindSet::ALL_SIMT,
                launch_overhead: LaunchOverhead::LowLatencyLocal,
                preferred_alignment: 128,
                max_concurrent_queues: 2,
                supports_dynamic_shapes: true,
                supports_async_overlap: true,
                min_efficient_work_items: 1024,
            },
            DeviceKind::Cpu => Self {
                execution_model: ExecutionModel::SimdMimd,
                supported_precisions: PrecisionSet::F64
                    .union(PrecisionSet::F32)
                    .union(PrecisionSet::F16)
                    .union(PrecisionSet::BF16)
                    .union(PrecisionSet::I32)
                    .union(PrecisionSet::U32)
                    .union(PrecisionSet::I16)
                    .union(PrecisionSet::I8),
                preferred_precisions: PrecisionSet::F64.union(PrecisionSet::F32),
                supported_workloads: WorkloadKindSet::ALL_CPU,
                launch_overhead: LaunchOverhead::DirectCpu,
                preferred_alignment: 64,
                max_concurrent_queues: 1,
                supports_dynamic_shapes: true,
                supports_async_overlap: false,
                min_efficient_work_items: 1,
            },
            DeviceKind::Npu => Self {
                execution_model: ExecutionModel::NeuralEngine,
                supported_precisions: PrecisionSet::F16
                    .union(PrecisionSet::BF16)
                    .union(PrecisionSet::I8)
                    .union(PrecisionSet::I4),
                preferred_precisions: PrecisionSet::I8.union(PrecisionSet::F16),
                supported_workloads: WorkloadKindSet::ALL_MATRIX,
                launch_overhead: LaunchOverhead::LowLatencyLocal,
                preferred_alignment: 256,
                max_concurrent_queues: 2,
                supports_dynamic_shapes: false,
                supports_async_overlap: true,
                min_efficient_work_items: 1024,
            },
            DeviceKind::Tpu => Self {
                execution_model: ExecutionModel::SystolicArray,
                supported_precisions: PrecisionSet::BF16
                    .union(PrecisionSet::F32)
                    .union(PrecisionSet::FP8_E4M3)
                    .union(PrecisionSet::FP8_E5M2)
                    .union(PrecisionSet::I8),
                preferred_precisions: PrecisionSet::BF16.union(PrecisionSet::I8),
                supported_workloads: WorkloadKindSet::ALL_MATRIX.union(
                    WorkloadKindSet::DENSE_LINEAR_ALGEBRA.union(WorkloadKindSet::SPECTRAL_FFT),
                ),
                launch_overhead: LaunchOverhead::GraphCompiled,
                preferred_alignment: 1024,
                max_concurrent_queues: 4,
                supports_dynamic_shapes: false,
                supports_async_overlap: true,
                min_efficient_work_items: 16_384,
            },
            DeviceKind::Fpga => Self {
                execution_model: ExecutionModel::Dataflow,
                supported_precisions: PrecisionSet::F32
                    .union(PrecisionSet::F16)
                    .union(PrecisionSet::I16)
                    .union(PrecisionSet::I8),
                preferred_precisions: PrecisionSet::I16.union(PrecisionSet::I8),
                supported_workloads: WorkloadKindSet::GENERAL_COMPUTE
                    .union(WorkloadKindSet::STENCIL_PDE)
                    .union(WorkloadKindSet::GRAPH_EXECUTABLE),
                launch_overhead: LaunchOverhead::GraphCompiled,
                preferred_alignment: 512,
                max_concurrent_queues: 2,
                supports_dynamic_shapes: false,
                supports_async_overlap: true,
                min_efficient_work_items: 8192,
            },
            DeviceKind::Dsp => Self {
                execution_model: ExecutionModel::Dataflow,
                supported_precisions: PrecisionSet::F32
                    .union(PrecisionSet::F16)
                    .union(PrecisionSet::I16)
                    .union(PrecisionSet::I8),
                preferred_precisions: PrecisionSet::I8.union(PrecisionSet::I16),
                supported_workloads: WorkloadKindSet::QUANTIZED_INFERENCE
                    .union(WorkloadKindSet::SPECTRAL_FFT)
                    .union(WorkloadKindSet::GENERAL_COMPUTE),
                launch_overhead: LaunchOverhead::LowLatencyLocal,
                preferred_alignment: 128,
                max_concurrent_queues: 1,
                supports_dynamic_shapes: false,
                supports_async_overlap: true,
                min_efficient_work_items: 512,
            },
            DeviceKind::Asic => Self {
                execution_model: ExecutionModel::GraphCompiled,
                supported_precisions: PrecisionSet::BF16
                    .union(PrecisionSet::F16)
                    .union(PrecisionSet::FP8_E4M3)
                    .union(PrecisionSet::I8),
                preferred_precisions: PrecisionSet::BF16.union(PrecisionSet::FP8_E4M3),
                supported_workloads: WorkloadKindSet::ALL_MATRIX,
                launch_overhead: LaunchOverhead::GraphCompiled,
                preferred_alignment: 1024,
                max_concurrent_queues: 4,
                supports_dynamic_shapes: false,
                supports_async_overlap: true,
                min_efficient_work_items: 16_384,
            },
            DeviceKind::VirtualGpu => Self {
                execution_model: ExecutionModel::Simt,
                supported_precisions: PrecisionSet::F32
                    .union(PrecisionSet::I32)
                    .union(PrecisionSet::U32),
                preferred_precisions: PrecisionSet::F32,
                supported_workloads: WorkloadKindSet::ALL_SIMT,
                launch_overhead: LaunchOverhead::DriverQueued,
                preferred_alignment: 128,
                max_concurrent_queues: 1,
                supports_dynamic_shapes: true,
                supports_async_overlap: true,
                min_efficient_work_items: 4096,
            },
            DeviceKind::SoftwareGpu | DeviceKind::Other => Self {
                execution_model: ExecutionModel::Simt,
                supported_precisions: PrecisionSet::F32
                    .union(PrecisionSet::I32)
                    .union(PrecisionSet::U32),
                preferred_precisions: PrecisionSet::F32,
                supported_workloads: WorkloadKindSet::GENERAL_COMPUTE
                    .union(WorkloadKindSet::DENSE_LINEAR_ALGEBRA),
                launch_overhead: LaunchOverhead::DriverQueued,
                preferred_alignment: 64,
                max_concurrent_queues: 1,
                supports_dynamic_shapes: true,
                supports_async_overlap: false,
                min_efficient_work_items: 256,
            },
        }
    }
}

/// Complete capability, topology, memory, and dispatch profile for a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProfile {
    /// Hardware identity metadata.
    pub info: DeviceInfo,
    /// Architecture-specific topology snapshot, when available.
    pub topology: Option<AcceleratorTopology>,
    /// Memory domain, locality, and capacity profile.
    pub memory: MemoryProfile,
    /// Execution model, precision, workload, and launch profile.
    pub dispatch: DispatchProfile,
    /// Backend-neutral resource limits, when reported.
    pub limits: Option<DeviceLimits>,
}

impl DeviceProfile {
    /// Return `true` when both profiles refer to the same physical device.
    #[must_use]
    pub fn same_physical_device(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (self.info.pci_bus_id, other.info.pci_bus_id) {
            return a == b;
        }
        self.info.backend == other.info.backend
            && self.info.backend_ordinal == other.info.backend_ordinal
    }

    /// Deterministic non-zero compute weight derived from topology and class.
    #[must_use]
    pub fn relative_compute_weight(&self) -> u64 {
        match self.topology.as_ref() {
            Some(AcceleratorTopology::Gpu(gpu)) => self
                .info
                .relative_compute_weight(Some(gpu), self.limits.as_ref()),
            Some(AcceleratorTopology::Tpu(tpu)) if tpu.core_count() > 0 => {
                u64::from(tpu.core_count()).saturating_mul(512).max(1)
            }
            Some(AcceleratorTopology::Npu(npu)) => npu.compute_cores().map_or_else(
                || {
                    self.info
                        .relative_compute_weight(None, self.limits.as_ref())
                },
                |cores| u64::from(cores.get()).saturating_mul(64).max(1),
            ),
            Some(AcceleratorTopology::Cpu(cpu)) => (cpu.logical_processors() as u64)
                .saturating_mul(25)
                .clamp(50, 400),
            Some(AcceleratorTopology::Custom(custom)) => custom.compute_units().map_or_else(
                || {
                    self.info
                        .relative_compute_weight(None, self.limits.as_ref())
                },
                |units| {
                    let scale = match self.info.kind {
                        DeviceKind::Asic => 256_u64,
                        DeviceKind::Fpga => 128_u64,
                        DeviceKind::Dsp => 32_u64,
                        _ => 64_u64,
                    };
                    u64::from(units.get()).saturating_mul(scale).max(1)
                },
            ),
            _ => self
                .info
                .relative_compute_weight(None, self.limits.as_ref()),
        }
    }
}

/// Physical interconnect path between two devices.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterconnectKind {
    /// Source and destination are the same physical device.
    SameDevice,
    /// Devices share coherent unified memory (e.g. CPU, iGPU, NPU, Apple Silicon).
    UnifiedCoherent,
    /// Direct peer-to-peer link (e.g. NVLink, xGMI, ICI).
    DirectPeer,
    /// Host-staged transfer across PCIe or equivalent I/O bus.
    PcieHostStaged,
    /// Multi-node network fabric (e.g. RDMA/RoCE/InfiniBand).
    NetworkFabric,
}

/// Recommended staging and placement plan for transferring data between two
/// devices (consumed by Mnemosyne and `SystemDevices`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferPlan {
    /// Interconnect classification between source and destination.
    pub path: InterconnectKind,
    /// Whether bytes must pass through host staging memory.
    pub requires_host_staging: bool,
    /// Preferred memory tier for any staging buffer.
    pub preferred_staging_tier: themis::MemoryTier,
    /// Preferred NUMA node for host staging allocation, when known.
    pub staging_numa_node: Option<themis::NumaNodeId>,
    /// Coarse relative overhead rank (0 = cheapest).
    pub estimated_overhead_tier: u8,
}

impl TransferPlan {
    /// Derive a [`TransferPlan`] between `src` and `dst`.
    #[must_use]
    pub fn between(src: &DeviceProfile, dst: &DeviceProfile) -> Self {
        if src.same_physical_device(dst) {
            return Self {
                path: InterconnectKind::SameDevice,
                requires_host_staging: false,
                preferred_staging_tier: src.memory.primary_tier,
                staging_numa_node: src.memory.locality.numa_node,
                estimated_overhead_tier: 0,
            };
        }

        if src.memory.locality.memory_domain == dst.memory.locality.memory_domain
            && src.memory.locality.unified_with_host
            && dst.memory.locality.unified_with_host
        {
            return Self {
                path: InterconnectKind::UnifiedCoherent,
                requires_host_staging: false,
                preferred_staging_tier: themis::MemoryTier::Dram,
                staging_numa_node: src
                    .memory
                    .locality
                    .numa_node
                    .or(dst.memory.locality.numa_node),
                estimated_overhead_tier: 1,
            };
        }

        // Same-vendor TPU pods and custom AI ASIC meshes typically expose
        // dedicated chip-to-chip fabrics (e.g. ICI, NeuronLink, wafer mesh).
        if src.info.vendor == dst.info.vendor
            && src.info.kind == dst.info.kind
            && matches!(src.info.kind, DeviceKind::Tpu | DeviceKind::Asic)
        {
            return Self {
                path: InterconnectKind::DirectPeer,
                requires_host_staging: false,
                preferred_staging_tier: src.memory.primary_tier,
                staging_numa_node: src
                    .memory
                    .locality
                    .numa_node
                    .or(dst.memory.locality.numa_node),
                estimated_overhead_tier: 1,
            };
        }

        let pinned =
            src.memory.supports_host_pinned_staging || dst.memory.supports_host_pinned_staging;
        let preferred_staging_tier = if pinned {
            themis::MemoryTier::HostPinned
        } else {
            themis::MemoryTier::Dram
        };
        let same_numa = src.memory.locality.numa_node.is_some()
            && src.memory.locality.numa_node == dst.memory.locality.numa_node;
        let estimated_overhead_tier = if same_numa || pinned { 3 } else { 4 };

        Self {
            path: InterconnectKind::PcieHostStaged,
            requires_host_staging: true,
            preferred_staging_tier,
            staging_numa_node: src
                .memory
                .locality
                .numa_node
                .or(dst.memory.locality.numa_node),
            estimated_overhead_tier,
        }
    }

    /// Derive a [`TransferPlan`] between `src` and `dst`, honoring an explicit
    /// topology-reported direct peer link (e.g. NVLink, xGMI, ICI, or CXL).
    #[must_use]
    pub fn between_with_peer_link(
        src: &DeviceProfile,
        dst: &DeviceProfile,
        direct_peer: bool,
    ) -> Self {
        if src.same_physical_device(dst) || !direct_peer {
            return Self::between(src, dst);
        }
        Self {
            path: InterconnectKind::DirectPeer,
            requires_host_staging: false,
            preferred_staging_tier: src.memory.primary_tier,
            staging_numa_node: src
                .memory
                .locality
                .numa_node
                .or(dst.memory.locality.numa_node),
            estimated_overhead_tier: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::system::DeviceVendor;

    fn device_info(
        backend: &'static str,
        name: &str,
        vendor: DeviceVendor,
        kind: DeviceKind,
        pci: Option<&str>,
        ordinal: usize,
    ) -> DeviceInfo {
        DeviceInfo {
            backend,
            name: name.to_owned(),
            vendor,
            vendor_id: None,
            device_id: None,
            kind,
            pci_bus_id: pci.and_then(PciBusId::parse),
            backend_ordinal: ordinal,
            driver: None,
        }
    }

    #[test]
    fn memory_domain_ids_are_disjoint_and_deterministic() {
        let unified = MemoryDomainId::HOST_UNIFIED;
        assert!(unified.is_host_unified());

        let pci_a =
            MemoryDomainId::from_pci_bus_id(PciBusId::parse("0000:01:00.0").expect("pci a"));
        let pci_b =
            MemoryDomainId::from_pci_bus_id(PciBusId::parse("0000:02:00.0").expect("pci b"));
        assert!(!pci_a.is_host_unified());
        assert_ne!(pci_a, pci_b);

        let ord_a = MemoryDomainId::from_backend_ordinal("pjrt", 0);
        let ord_b = MemoryDomainId::from_backend_ordinal("pjrt", 1);
        assert!(!ord_a.is_host_unified());
        assert_ne!(ord_a, ord_b);
        assert_ne!(ord_a, pci_a);
        assert_eq!(ord_a, MemoryDomainId::from_backend_ordinal("pjrt", 0));
    }

    #[test]
    fn accelerator_topology_wraps_tpu_cpu_npu_and_custom() {
        let tpu = AcceleratorTopology::Tpu(themis::TpuTopology::from_provider(
            themis::TpuDeviceProperties {
                core_count: 8,
                hbm_bytes_per_core: 32 * 1024 * 1024 * 1024,
            },
        ));
        assert_eq!(tpu.memory_tier(), themis::MemoryTier::Hbm);
        assert_eq!(tpu.memory_bytes(), Some(256 * 1024 * 1024 * 1024));
        assert!(tpu.as_tpu().is_some());

        let cpu = AcceleratorTopology::Cpu(themis::CpuTopology::single_node(16));
        assert_eq!(cpu.memory_tier(), themis::MemoryTier::Dram);
        assert_eq!(cpu.memory_bytes(), None);
        assert!(cpu.as_cpu().is_some());

        let npu = AcceleratorTopology::Npu(NpuTopology::from_provider(NpuDeviceProperties {
            compute_cores: NonZeroU32::new(16),
            matrix_tile_width: NonZeroU32::new(64),
            on_chip_sram_bytes: NonZeroU64::new(32 * 1024 * 1024),
            memory_tier: themis::MemoryTier::Dram,
            memory_bytes: None,
        }));
        assert_eq!(npu.on_chip_sram_bytes(), Some(32 * 1024 * 1024));
        assert!(npu.as_npu().is_some());
    }

    #[test]
    fn precision_and_workload_sets_compose_cleanly() {
        let prec = PrecisionSet::F16.union(PrecisionSet::BF16);
        assert!(prec.contains_all(PrecisionSet::F16));
        assert!(prec.contains_any(PrecisionSet::BF16));
        assert!(!prec.contains_all(PrecisionSet::F64));
        assert!(prec.intersection(PrecisionSet::F32).is_empty());

        let wl = WorkloadKindSet::ALL_MATRIX;
        assert!(wl.contains(WorkloadKind::TensorContraction));
        assert!(wl.contains(WorkloadKind::QuantizedInference));
        assert!(!wl.contains(WorkloadKind::StencilPde));
    }

    #[test]
    fn transfer_plan_distinguishes_same_unified_and_pcie_paths() {
        let cpu_info = device_info(
            "host",
            "Host CPU",
            DeviceVendor::HostCpu,
            DeviceKind::Cpu,
            None,
            0,
        );
        let igpu_info = device_info(
            "wgpu",
            "Apple M4 Max",
            DeviceVendor::Apple,
            DeviceKind::IntegratedGpu,
            None,
            0,
        );
        let npu_info = device_info(
            "ane",
            "Apple Neural Engine",
            DeviceVendor::Apple,
            DeviceKind::Npu,
            None,
            0,
        );
        let dgpu_info = device_info(
            "cuda",
            "RTX 5090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
            0,
        );

        let profile = |info: DeviceInfo, numa: Option<u32>, pinned: bool| {
            let mut memory = MemoryProfile::from_device_info(&info, None);
            memory.locality.numa_node = numa.map(themis::NumaNodeId::new);
            memory.supports_host_pinned_staging = pinned;
            let dispatch = DispatchProfile::from_device_info(&info, None);
            DeviceProfile {
                info,
                topology: None,
                memory,
                dispatch,
                limits: None,
            }
        };

        let cpu = profile(cpu_info, Some(0), false);
        let igpu = profile(igpu_info, Some(0), false);
        let npu = profile(npu_info, Some(0), false);
        let dgpu_n0 = profile(dgpu_info.clone(), Some(0), true);
        let dgpu_n1 = profile(
            device_info(
                "rocm",
                "RX 7900 XTX",
                DeviceVendor::Amd,
                DeviceKind::DiscreteGpu,
                Some("0000:09:00.0"),
                0,
            ),
            Some(1),
            false,
        );

        let same = TransferPlan::between(&dgpu_n0, &dgpu_n0);
        assert_eq!(same.path, InterconnectKind::SameDevice);
        assert!(!same.requires_host_staging);

        let unified = TransferPlan::between(&cpu, &igpu);
        assert_eq!(unified.path, InterconnectKind::UnifiedCoherent);
        assert!(!unified.requires_host_staging);
        assert_eq!(
            TransferPlan::between(&igpu, &npu).path,
            InterconnectKind::UnifiedCoherent
        );

        let pcie_pinned = TransferPlan::between(&dgpu_n0, &dgpu_n1);
        assert_eq!(pcie_pinned.path, InterconnectKind::PcieHostStaged);
        assert!(pcie_pinned.requires_host_staging);
        assert_eq!(
            pcie_pinned.preferred_staging_tier,
            themis::MemoryTier::HostPinned
        );
        assert_eq!(
            pcie_pinned.staging_numa_node,
            Some(themis::NumaNodeId::new(0))
        );
        assert_eq!(pcie_pinned.estimated_overhead_tier, 3);
    }

    #[test]
    fn custom_accelerator_compute_weight_scales_by_kind() {
        let make = |kind: DeviceKind, vendor: DeviceVendor, units: Option<u32>| {
            let info = device_info("custom", "Accel", vendor, kind, None, 0);
            let memory = MemoryProfile::from_device_info(&info, None);
            let dispatch = DispatchProfile::from_device_info(&info, None);
            let topology = Some(AcceleratorTopology::Custom(
                CustomAcceleratorTopology::from_provider(CustomAcceleratorProperties {
                    compute_units: units.and_then(NonZeroU32::new),
                    on_chip_sram_bytes: NonZeroU64::new(64 * 1024 * 1024),
                    memory_tier: themis::MemoryTier::Hbm,
                    memory_bytes: None,
                }),
            ));
            DeviceProfile {
                info,
                topology,
                memory,
                dispatch,
                limits: None,
            }
        };

        let asic = make(DeviceKind::Asic, DeviceVendor::Groq, Some(4));
        let fpga = make(DeviceKind::Fpga, DeviceVendor::Xilinx, Some(4));
        let dsp = make(DeviceKind::Dsp, DeviceVendor::Qualcomm, Some(4));
        let unknown = make(DeviceKind::Asic, DeviceVendor::Groq, None);

        assert_eq!(asic.relative_compute_weight(), 4 * 256);
        assert_eq!(fpga.relative_compute_weight(), 4 * 128);
        assert_eq!(dsp.relative_compute_weight(), 4 * 32);
        assert_eq!(
            unknown.relative_compute_weight(),
            unknown.info.relative_compute_weight(None, None)
        );
    }

    #[test]
    fn transfer_plan_emits_direct_peer_for_mesh_and_explicit_links() {
        let make = |backend: &'static str,
                    vendor: DeviceVendor,
                    kind: DeviceKind,
                    pci: Option<&str>,
                    ordinal: usize| {
            let info = device_info(backend, "Accel", vendor, kind, pci, ordinal);
            let memory = MemoryProfile::from_device_info(&info, None);
            let dispatch = DispatchProfile::from_device_info(&info, None);
            DeviceProfile {
                info,
                topology: None,
                memory,
                dispatch,
                limits: None,
            }
        };

        let tpu0 = make("pjrt", DeviceVendor::Google, DeviceKind::Tpu, None, 0);
        let tpu1 = make("pjrt", DeviceVendor::Google, DeviceKind::Tpu, None, 1);
        let asic0 = make("neuron", DeviceVendor::Amazon, DeviceKind::Asic, None, 0);
        let asic1 = make("neuron", DeviceVendor::Amazon, DeviceKind::Asic, None, 1);
        let gpu0 = make(
            "cuda",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
            0,
        );
        let gpu1 = make(
            "cuda",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:02:00.0"),
            1,
        );

        let tpu_mesh = TransferPlan::between(&tpu0, &tpu1);
        assert_eq!(tpu_mesh.path, InterconnectKind::DirectPeer);
        assert!(!tpu_mesh.requires_host_staging);
        assert_eq!(tpu_mesh.estimated_overhead_tier, 1);

        let asic_mesh = TransferPlan::between(&asic0, &asic1);
        assert_eq!(asic_mesh.path, InterconnectKind::DirectPeer);
        assert!(!asic_mesh.requires_host_staging);

        // Cross-vendor TPU <-> ASIC must NOT assume direct mesh fabric.
        assert_eq!(
            TransferPlan::between(&tpu0, &asic0).path,
            InterconnectKind::PcieHostStaged
        );

        // Explicit NVLink/xGMI/CXL peer link promotes GPU<->GPU to DirectPeer.
        assert_eq!(
            TransferPlan::between_with_peer_link(&gpu0, &gpu1, false).path,
            InterconnectKind::PcieHostStaged
        );
        let nvlink = TransferPlan::between_with_peer_link(&gpu0, &gpu1, true);
        assert_eq!(nvlink.path, InterconnectKind::DirectPeer);
        assert!(!nvlink.requires_host_staging);
        assert_eq!(nvlink.estimated_overhead_tier, 1);
        // Same physical device always remains SameDevice even if direct_peer = true.
        assert_eq!(
            TransferPlan::between_with_peer_link(&gpu0, &gpu0, true).path,
            InterconnectKind::SameDevice
        );
    }
}
