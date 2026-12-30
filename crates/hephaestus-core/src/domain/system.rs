//! Hardware identity, multi-backend deduplication, heterogeneous work
//! partitioning, and cross-device transfer contracts.
//!
//! These contracts let consumers discover and utilize every available compute
//! device in a system simultaneously — NVIDIA (CUDA / Vulkan), AMD (ROCm /
//! Vulkan), Intel Arc discrete GPUs, Intel integrated GPUs, Apple Silicon
//! (Metal), and the host CPU — without double-counting physical GPUs exposed
//! through both a native vendor runtime and WGPU.

use core::fmt;
use core::ops::Range;

use eunomia::Pod;

use crate::domain::buffer::DeviceBuffer;
use crate::domain::device::{ComputeDevice, DeviceFeature, DeviceLimits, DevicePreference};
use crate::domain::error::{HephaestusError, Result};

/// Hardware vendor classification for a compute device.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceVendor {
    /// NVIDIA Corporation (PCI vendor `0x10DE`).
    Nvidia,
    /// Advanced Micro Devices (PCI vendor `0x1002` / `0x1022`).
    Amd,
    /// Intel Corporation (PCI vendor `0x8086`).
    Intel,
    /// Apple Inc. (PCI vendor `0x106B`).
    Apple,
    /// Arm Limited (PCI vendor `0x13B5`).
    Arm,
    /// Qualcomm Incorporated (PCI vendor `0x5143` / `0x17CB`).
    Qualcomm,
    /// Microsoft Corporation (PCI vendor `0x1414`, e.g. WARP software adapter).
    Microsoft,
    /// Google LLC (PCI vendor `0x1AE0`, e.g. Cloud TPU).
    Google,
    /// Amazon / Annapurna Labs (PCI vendor `0x1D0F`, e.g. Trainium / Inferentia).
    Amazon,
    /// Huawei Technologies (PCI vendor `0x19E5`, e.g. Ascend NPU).
    Huawei,
    /// Broadcom Inc. (PCI vendor `0x14E4`).
    Broadcom,
    /// Tenstorrent Inc. (PCI vendor `0x1E52`).
    Tenstorrent,
    /// Groq Inc. (PCI vendor `0x1DE0`, LPU).
    Groq,
    /// Cerebras Systems (wafer-scale AI accelerators).
    Cerebras,
    /// SambaNova Systems (dataflow AI accelerators).
    SambaNova,
    /// MediaTek Inc. (PCI vendor `0x14C3`, Dimensity / APU).
    MediaTek,
    /// Samsung Electronics (PCI vendor `0x144D`, Exynos / NPU).
    Samsung,
    /// AMD Xilinx (PCI vendor `0x10EE`, Alveo / Versal FPGA & ACAP).
    Xilinx,
    /// Imagination Technologies (PCI vendor `0x1010`, PowerVR).
    Imagination,
    /// The host CPU reference/execution device.
    HostCpu,
    /// Unrecognized vendor carrying its reported PCI vendor ID (or `0`).
    Other(u32),
}

impl DeviceVendor {
    /// Classify a vendor from its PCI vendor identifier.
    #[must_use]
    pub const fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            0x13B5 => Self::Arm,
            0x5143 | 0x17CB => Self::Qualcomm,
            0x1414 => Self::Microsoft,
            0x1AE0 => Self::Google,
            0x1D0F => Self::Amazon,
            0x19E5 => Self::Huawei,
            0x14E4 => Self::Broadcom,
            0x1E52 => Self::Tenstorrent,
            0x1DE0 => Self::Groq,
            0x14C3 => Self::MediaTek,
            0x144D => Self::Samsung,
            0x10EE => Self::Xilinx,
            0x1010 => Self::Imagination,
            other => Self::Other(other),
        }
    }

    /// Infer a vendor from a device/adapter name string when no known PCI ID
    /// is available.
    #[must_use]
    pub fn from_name_hint(name: &str) -> Option<Self> {
        let lower = name.to_ascii_lowercase();
        if contains_any(&lower, &["nvidia", "geforce", "quadro", "tesla"])
            || contains_any_word(&lower, &["rtx", "gtx"])
        {
            Some(Self::Nvidia)
        } else if contains_any(&lower, &["radeon", "instinct", "ryzen", "xdna"])
            || contains_word(&lower, "amd")
        {
            Some(Self::Amd)
        } else if contains_any(
            &lower,
            &["intel", "hd graphics", "gaudi", "habana", "movidius"],
        ) || contains_any_word(&lower, &["arc", "iris", "uhd"])
        {
            Some(Self::Intel)
        } else if contains_any(&lower, &["apple", "neural engine"]) || contains_word(&lower, "ane")
        {
            Some(Self::Apple)
        } else if contains_any(&lower, &["qualcomm", "adreno", "hexagon", "snapdragon"]) {
            Some(Self::Qualcomm)
        } else if contains_any(&lower, &["xilinx", "alveo", "versal"]) {
            Some(Self::Xilinx)
        } else if lower.contains("google") || contains_word(&lower, "tpu") {
            Some(Self::Google)
        } else if contains_any(&lower, &["amazon", "trainium", "inferentia", "annapurna"])
            || contains_word(&lower, "aws")
        {
            Some(Self::Amazon)
        } else if contains_any(&lower, &["huawei", "ascend"]) {
            Some(Self::Huawei)
        } else if lower.contains("tenstorrent") {
            Some(Self::Tenstorrent)
        } else if lower.contains("groq") {
            Some(Self::Groq)
        } else if lower.contains("cerebras") {
            Some(Self::Cerebras)
        } else if lower.contains("sambanova") {
            Some(Self::SambaNova)
        } else if contains_any(&lower, &["mediatek", "dimensity"]) {
            Some(Self::MediaTek)
        } else if contains_any(&lower, &["samsung", "exynos"]) {
            Some(Self::Samsung)
        } else if contains_any(&lower, &["imagination", "powervr"]) {
            Some(Self::Imagination)
        } else if lower.contains("broadcom") {
            Some(Self::Broadcom)
        } else if lower.contains("microsoft") || contains_word(&lower, "warp") {
            Some(Self::Microsoft)
        } else if contains_any_word(&lower, &["arm", "mali"]) {
            Some(Self::Arm)
        } else {
            None
        }
    }

    /// Classify a vendor from PCI vendor ID first, falling back to name hints
    /// when the PCI ID is zero or unrecognized.
    #[must_use]
    pub fn classify(vendor_id: u32, name: &str) -> Self {
        match Self::from_pci_vendor_id(vendor_id) {
            Self::Other(_) => Self::from_name_hint(name).unwrap_or(Self::Other(vendor_id)),
            known => known,
        }
    }
}

impl fmt::Display for DeviceVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => f.write_str("nvidia"),
            Self::Amd => f.write_str("amd"),
            Self::Intel => f.write_str("intel"),
            Self::Apple => f.write_str("apple"),
            Self::Arm => f.write_str("arm"),
            Self::Qualcomm => f.write_str("qualcomm"),
            Self::Microsoft => f.write_str("microsoft"),
            Self::Google => f.write_str("google"),
            Self::Amazon => f.write_str("amazon"),
            Self::Huawei => f.write_str("huawei"),
            Self::Broadcom => f.write_str("broadcom"),
            Self::Tenstorrent => f.write_str("tenstorrent"),
            Self::Groq => f.write_str("groq"),
            Self::Cerebras => f.write_str("cerebras"),
            Self::SambaNova => f.write_str("sambanova"),
            Self::MediaTek => f.write_str("mediatek"),
            Self::Samsung => f.write_str("samsung"),
            Self::Xilinx => f.write_str("xilinx"),
            Self::Imagination => f.write_str("imagination"),
            Self::HostCpu => f.write_str("cpu"),
            Self::Other(id) => write!(f, "vendor-0x{id:04x}"),
        }
    }
}

/// Physical execution class of a compute device.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Dedicated discrete GPU with its own local memory (e.g. RTX, Radeon RX,
    /// Instinct, Intel Arc A/B series).
    DiscreteGpu,
    /// Integrated GPU sharing host DRAM (e.g. Intel UHD/Iris/Arc iGPU, AMD
    /// Radeon APU, Apple Silicon).
    IntegratedGpu,
    /// Paravirtualized / virtual GPU adapter.
    VirtualGpu,
    /// Software rasterizer / CPU-emulated GPU adapter (e.g. llvmpipe,
    /// lavapipe, SwiftShader, Microsoft WARP / Basic Render Driver).
    SoftwareGpu,
    /// Neural Processing Unit (e.g. Intel AI Boost, AMD XDNA, Apple Neural
    /// Engine, Qualcomm Hexagon, Huawei Ascend).
    Npu,
    /// Tensor Processing Unit (e.g. Google Cloud TPU via PJRT).
    Tpu,
    /// Field-Programmable Gate Array or adaptive SoC (e.g. Alveo, Versal).
    Fpga,
    /// Digital Signal Processor accelerator.
    Dsp,
    /// Fixed-function or custom AI ASIC (e.g. Trainium, Inferentia, Groq LPU,
    /// Cerebras WSE, SambaNova, Tenstorrent).
    Asic,
    /// Host CPU execution device (`hephaestus-host`).
    Cpu,
    /// Device kind not reported by the underlying runtime.
    Other,
}

impl DeviceKind {
    /// Return `true` when the device is a hardware or virtualized GPU (i.e.
    /// not software-emulated and not the host CPU).
    #[must_use]
    pub const fn is_hardware_gpu(self) -> bool {
        matches!(
            self,
            Self::DiscreteGpu | Self::IntegratedGpu | Self::VirtualGpu
        )
    }

    /// Return `true` when the device exposes a GPU backend, including software
    /// GPU adapters.
    #[must_use]
    pub const fn is_gpu(self) -> bool {
        self.is_hardware_gpu() || matches!(self, Self::SoftwareGpu)
    }

    /// Return `true` when the device is any non-software hardware accelerator
    /// (GPU, NPU, TPU, FPGA, DSP, or ASIC).
    #[must_use]
    pub const fn is_accelerator(self) -> bool {
        matches!(
            self,
            Self::DiscreteGpu
                | Self::IntegratedGpu
                | Self::VirtualGpu
                | Self::Npu
                | Self::Tpu
                | Self::Fpga
                | Self::Dsp
                | Self::Asic
        )
    }

    /// Return `true` when the device is a dedicated matrix/tensor accelerator
    /// (NPU, TPU, or AI ASIC).
    #[must_use]
    pub const fn is_matrix_accelerator(self) -> bool {
        matches!(self, Self::Npu | Self::Tpu | Self::Asic)
    }

    /// Return `true` when the device class typically optimizes for low power
    /// and energy efficiency (integrated GPU, NPU, or DSP).
    #[must_use]
    pub const fn is_low_power_accelerator(self) -> bool {
        matches!(self, Self::IntegratedGpu | Self::Npu | Self::Dsp)
    }

    /// Return `true` when the device class shares unified host DRAM by default.
    #[must_use]
    pub const fn is_unified_memory_default(self) -> bool {
        matches!(
            self,
            Self::IntegratedGpu | Self::Npu | Self::Dsp | Self::Cpu
        )
    }

    /// Return `true` when the device is the host CPU.
    #[must_use]
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DiscreteGpu => f.write_str("discrete-gpu"),
            Self::IntegratedGpu => f.write_str("integrated-gpu"),
            Self::VirtualGpu => f.write_str("virtual-gpu"),
            Self::SoftwareGpu => f.write_str("software-gpu"),
            Self::Npu => f.write_str("npu"),
            Self::Tpu => f.write_str("tpu"),
            Self::Fpga => f.write_str("fpga"),
            Self::Dsp => f.write_str("dsp"),
            Self::Asic => f.write_str("asic"),
            Self::Cpu => f.write_str("cpu"),
            Self::Other => f.write_str("other"),
        }
    }
}

/// Return `true` when an adapter name/vendor identifies a CPU-emulated
/// software GPU adapter rather than physical GPU silicon.
#[must_use]
pub fn is_software_adapter_name(name: &str, vendor: DeviceVendor) -> bool {
    let lower = name.to_ascii_lowercase();
    contains_any(
        &lower,
        &[
            "llvmpipe",
            "lavapipe",
            "swiftshader",
            "softpipe",
            "microsoft basic render",
        ],
    ) || (vendor == DeviceVendor::Microsoft && lower.contains("warp"))
}

/// Canonical PCI bus address (`DDDD:BB:DD.F`) reported by CUDA/HIP drivers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PciBusId {
    /// PCI domain (usually `0x0000`).
    pub domain: u32,
    /// PCI bus number.
    pub bus: u8,
    /// PCI device/slot number.
    pub device: u8,
    /// PCI function number.
    pub function: u8,
}

impl PciBusId {
    /// Parse a PCI bus ID string in `DDDD:BB:DD.F` or `BB:DD.F` hexadecimal
    /// format as returned by `cuDeviceGetPCIBusId` and `hipDeviceGetPCIBusId`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let trimmed = text.trim();
        let (bus_part, func_str) = trimmed.rsplit_once('.')?;
        let function = u8::from_str_radix(func_str, 16).ok()?;
        let mut segments = bus_part.split(':');
        match (
            segments.next(),
            segments.next(),
            segments.next(),
            segments.next(),
        ) {
            (Some(domain_str), Some(bus_str), Some(dev_str), None) => Some(Self {
                domain: u32::from_str_radix(domain_str, 16).ok()?,
                bus: u8::from_str_radix(bus_str, 16).ok()?,
                device: u8::from_str_radix(dev_str, 16).ok()?,
                function,
            }),
            (Some(bus_str), Some(dev_str), None, None) => Some(Self {
                domain: 0,
                bus: u8::from_str_radix(bus_str, 16).ok()?,
                device: u8::from_str_radix(dev_str, 16).ok()?,
                function,
            }),
            _ => None,
        }
    }

    /// Query the OS-reported NUMA node for this PCIe device, when available.
    ///
    /// On Linux this reads `/sys/bus/pci/devices/<DDDD:BB:DD.F>/numa_node`
    /// without `unsafe`. Returns `None` on non-Linux targets, when sysfs is
    /// unavailable, or when the kernel reports `-1` (no specific node).
    #[must_use]
    pub fn detect_numa_node(self) -> Option<themis::NumaNodeId> {
        #[cfg(target_os = "linux")]
        {
            let path = format!("/sys/bus/pci/devices/{self}/numa_node");
            let text = std::fs::read_to_string(path).ok()?;
            let raw = text.trim().parse::<i32>().ok()?;
            u32::try_from(raw).ok().map(themis::NumaNodeId::new)
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }
}

impl fmt::Display for PciBusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

/// Backend-neutral hardware identity and metadata for a compute device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Backend implementation identifier (`"cuda"`, `"rocm"`, `"wgpu"`,
    /// `"metal"`, `"host"`).
    pub backend: &'static str,
    /// Human-readable device or adapter name.
    pub name: String,
    /// Classified hardware vendor.
    pub vendor: DeviceVendor,
    /// Raw PCI vendor ID when reported by the backend.
    pub vendor_id: Option<u32>,
    /// Raw PCI device ID when reported by the backend.
    pub device_id: Option<u32>,
    /// Physical execution class.
    pub kind: DeviceKind,
    /// Canonical PCI bus address when reported by the backend.
    pub pci_bus_id: Option<PciBusId>,
    /// Backend-local device ordinal.
    pub backend_ordinal: usize,
    /// Optional driver or runtime description.
    pub driver: Option<String>,
}

impl DeviceInfo {
    /// Construct minimal identity metadata for external [`ComputeDevice`]
    /// implementors that do not override [`ComputeDevice::device_info`].
    #[must_use]
    pub fn minimal(backend: &'static str) -> Self {
        Self {
            backend,
            name: backend.to_owned(),
            vendor: DeviceVendor::Other(0),
            vendor_id: None,
            device_id: None,
            kind: DeviceKind::Other,
            pci_bus_id: None,
            backend_ordinal: 0,
            driver: None,
        }
    }

    /// Return `true` when this device is owned by a native vendor runtime
    /// (such as CUDA, ROCm, PJRT/TPU, Level Zero, CoreML/ANE, XDNA, QNN,
    /// OpenVINO, DirectML, or Neuron).
    #[must_use]
    pub fn is_native_vendor_backend(&self) -> bool {
        matches!(
            self.backend,
            "cuda"
                | "rocm"
                | "pjrt"
                | "tpu"
                | "level-zero"
                | "coreml"
                | "ane"
                | "xdna"
                | "qnn"
                | "openvino"
                | "directml"
                | "neuron"
        )
    }

    /// Deterministic non-zero compute weight used for proportional work
    /// partitioning across heterogeneous devices.
    ///
    /// When the backend reports compute-unit counts in `topology`, the weight
    /// is proportional to `compute_units * warp_width`. Otherwise, a
    /// conservative class-based default is used (scaled by available host
    /// parallelism for [`DeviceKind::Cpu`]).
    #[must_use]
    pub fn relative_compute_weight(
        &self,
        topology: Option<&themis::GpuTopology>,
        _limits: Option<&DeviceLimits>,
    ) -> u64 {
        if let Some(cu) = topology.and_then(themis::GpuTopology::compute_units) {
            let warp = topology
                .and_then(themis::GpuTopology::warp_width)
                .map_or(32_u64, |w| u64::from(w.get()));
            return u64::from(cu.get()).saturating_mul(warp).max(1);
        }

        match self.kind {
            DeviceKind::Tpu => 1500,
            DeviceKind::Asic => 1400,
            DeviceKind::DiscreteGpu => 1000,
            DeviceKind::Fpga => 500,
            DeviceKind::Npu => 450,
            DeviceKind::IntegratedGpu => 350,
            DeviceKind::VirtualGpu => 250,
            DeviceKind::Dsp => 200,
            DeviceKind::Cpu => {
                let threads = std::thread::available_parallelism().map_or(1, usize::from);
                (threads as u64).saturating_mul(25).clamp(50, 400)
            }
            DeviceKind::Other => 100,
            DeviceKind::SoftwareGpu => 25,
        }
    }
}

#[derive(Debug, Clone)]
struct NativeClaim {
    pci_bus_id: Option<PciBusId>,
    vendor: DeviceVendor,
    kind: DeviceKind,
    normalized_name: String,
    model_tokens: Vec<String>,
    consumed: bool,
}

/// Multiset tracker of already-acquired native vendor GPUs (CUDA / ROCm) so
/// portable WGPU enumeration can skip duplicate handles to the same physical
/// silicon while preserving non-overlapping GPUs of the same or other vendors.
#[derive(Debug, Default, Clone)]
pub struct NativeDeviceClaims {
    claims: Vec<NativeClaim>,
}

impl NativeDeviceClaims {
    /// Record an acquired native GPU for subsequent portable deduplication.
    pub fn record(&mut self, info: &DeviceInfo) {
        let normalized_name = normalize_device_name(&info.name);
        let model_tokens = extract_model_tokens(&normalized_name);
        self.claims.push(NativeClaim {
            pci_bus_id: info.pci_bus_id,
            vendor: info.vendor,
            kind: info.kind,
            normalized_name,
            model_tokens,
            consumed: false,
        });
    }

    /// Return `true` and consume one matching native claim when `candidate`
    /// refers to the same physical GPU as a recorded native device.
    ///
    /// Matching order:
    /// 1. Exact [`PciBusId`] match when both sides report one.
    /// 2. Same `(vendor, compatible kind)` with exact normalized name match.
    /// 3. Same `(vendor, compatible kind)` where the shorter non-empty model
    ///    token set (excluding generic vendor words) is a subset of the longer
    ///    model token set.
    pub fn claim_matching_portable(&mut self, candidate: &DeviceInfo) -> bool {
        // 1. Exact PCI bus ID match.
        if let Some(bus_id) = candidate.pci_bus_id
            && let Some(claim) = self
                .claims
                .iter_mut()
                .find(|c| !c.consumed && c.pci_bus_id == Some(bus_id))
        {
            claim.consumed = true;
            return true;
        }

        let cand_norm = normalize_device_name(&candidate.name);
        let cand_tokens = extract_model_tokens(&cand_norm);

        // 2. Exact normalized name match with same vendor and compatible kind.
        // Skip when both sides report distinct PCI bus IDs (proving distinct devices).
        if !cand_norm.is_empty()
            && let Some(claim) = self.claims.iter_mut().find(|c| {
                !c.consumed
                    && (c.pci_bus_id.is_none() || candidate.pci_bus_id.is_none())
                    && c.vendor == candidate.vendor
                    && kinds_compatible(c.kind, candidate.kind)
                    && c.normalized_name == cand_norm
            })
        {
            claim.consumed = true;
            return true;
        }

        // 3. Model-token subset match with same vendor and compatible kind.
        // Skip when both sides report distinct PCI bus IDs (proving distinct devices).
        if !cand_tokens.is_empty()
            && let Some(claim) = self.claims.iter_mut().find(|c| {
                !c.consumed
                    && (c.pci_bus_id.is_none() || candidate.pci_bus_id.is_none())
                    && c.vendor == candidate.vendor
                    && kinds_compatible(c.kind, candidate.kind)
                    && !c.model_tokens.is_empty()
                    && (tokens_subset(&cand_tokens, &c.model_tokens)
                        || tokens_subset(&c.model_tokens, &cand_tokens))
            })
        {
            claim.consumed = true;
            return true;
        }

        false
    }
}

/// Configuration governing multi-backend complete-system discovery.
#[derive(Debug, Clone)]
pub struct SystemDiscoveryConfig {
    /// Label prefix passed to backends that label acquired devices.
    pub label_prefix: String,
    /// Ordering preference for ranking discovered devices.
    pub device_preference: DevicePreference,
    /// Optional backend-neutral features requested when supported.
    pub optional_features: Vec<DeviceFeature>,
    /// Minimum compute limits required for a device to be included.
    pub required_limits: Option<DeviceLimits>,
    /// Probe the native CUDA backend when compiled in.
    pub include_cuda: bool,
    /// Probe the native ROCm/HIP backend when compiled in.
    pub include_rocm: bool,
    /// Probe the portable WGPU backend (Vulkan/Metal) when compiled in.
    pub include_wgpu: bool,
    /// Probe the dedicated Metal backend (`hephaestus-metal`) when compiled in.
    pub include_metal: bool,
    /// Include the host CPU device (`hephaestus-host`) when compiled in.
    pub include_host: bool,
    /// Include CPU-emulated software GPU adapters (e.g. llvmpipe, WARP).
    pub include_software_gpus: bool,
    /// Deduplicate portable WGPU adapters that match already-acquired native
    /// CUDA or ROCm devices.
    pub deduplicate_native_gpus: bool,
    /// Optional allowlist of hardware vendors (empty means allow all).
    pub vendor_filter: Vec<DeviceVendor>,
    /// Optional allowlist of device kinds (empty means allow all).
    pub kind_filter: Vec<DeviceKind>,
    /// Optional cap on devices acquired per backend.
    pub max_devices_per_backend: Option<usize>,
}

impl Default for SystemDiscoveryConfig {
    fn default() -> Self {
        Self::complete_system()
    }
}

impl SystemDiscoveryConfig {
    /// Discover every hardware GPU across CUDA, ROCm, and WGPU (deduplicated)
    /// plus the host CPU for complete system utilization.
    #[must_use]
    pub fn complete_system() -> Self {
        Self {
            label_prefix: "hephaestus-system".to_owned(),
            device_preference: DevicePreference::HighPerformance,
            optional_features: Vec::new(),
            required_limits: None,
            include_cuda: true,
            include_rocm: true,
            include_wgpu: true,
            include_metal: true,
            include_host: true,
            include_software_gpus: false,
            deduplicate_native_gpus: true,
            vendor_filter: Vec::new(),
            kind_filter: Vec::new(),
            max_devices_per_backend: None,
        }
    }

    /// Discover every hardware GPU across CUDA, ROCm, WGPU, and Metal
    /// (deduplicated) without including the host CPU device.
    #[must_use]
    pub fn gpus_only() -> Self {
        Self::complete_system().with_host(false)
    }

    /// Discover every non-CPU hardware accelerator (GPUs, and future NPUs,
    /// TPUs, FPGAs, DSPs, ASICs) without including the host CPU device.
    #[must_use]
    pub fn accelerators_only() -> Self {
        Self::gpus_only()
    }

    /// Set the device label prefix.
    #[must_use]
    pub fn with_label_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.label_prefix = prefix.into();
        self
    }

    /// Set the device ranking preference.
    #[must_use]
    pub const fn with_preference(mut self, preference: DevicePreference) -> Self {
        self.device_preference = preference;
        self
    }

    /// Set optional device features requested when supported.
    #[must_use]
    pub fn with_optional_features(mut self, features: impl Into<Vec<DeviceFeature>>) -> Self {
        self.optional_features = features.into();
        self
    }

    /// Set minimum required device limits.
    #[must_use]
    pub const fn with_required_limits(mut self, limits: DeviceLimits) -> Self {
        self.required_limits = Some(limits);
        self
    }

    /// Enable or disable CUDA probing.
    #[must_use]
    pub const fn with_cuda(mut self, enabled: bool) -> Self {
        self.include_cuda = enabled;
        self
    }

    /// Enable or disable ROCm probing.
    #[must_use]
    pub const fn with_rocm(mut self, enabled: bool) -> Self {
        self.include_rocm = enabled;
        self
    }

    /// Enable or disable WGPU probing.
    #[must_use]
    pub const fn with_wgpu(mut self, enabled: bool) -> Self {
        self.include_wgpu = enabled;
        self
    }

    /// Enable or disable dedicated Metal backend probing.
    #[must_use]
    pub const fn with_metal(mut self, enabled: bool) -> Self {
        self.include_metal = enabled;
        self
    }

    /// Enable or disable including the host CPU device.
    #[must_use]
    pub const fn with_host(mut self, enabled: bool) -> Self {
        self.include_host = enabled;
        self
    }

    /// Enable or disable software-emulated GPU adapters.
    #[must_use]
    pub const fn with_software_gpus(mut self, enabled: bool) -> Self {
        self.include_software_gpus = enabled;
        self
    }

    /// Enable or disable deduplicating portable adapters against native
    /// CUDA/ROCm devices.
    #[must_use]
    pub const fn with_deduplicate_native_gpus(mut self, enabled: bool) -> Self {
        self.deduplicate_native_gpus = enabled;
        self
    }

    /// Restrict discovered devices to the given vendor allowlist.
    #[must_use]
    pub fn with_vendors(mut self, vendors: impl Into<Vec<DeviceVendor>>) -> Self {
        self.vendor_filter = vendors.into();
        self
    }

    /// Restrict discovered devices to the given kind allowlist.
    #[must_use]
    pub fn with_kinds(mut self, kinds: impl Into<Vec<DeviceKind>>) -> Self {
        self.kind_filter = kinds.into();
        self
    }

    /// Cap the number of devices acquired per backend.
    #[must_use]
    pub const fn with_max_devices_per_backend(mut self, max: usize) -> Self {
        self.max_devices_per_backend = Some(max);
        self
    }

    /// Return `true` when `info` satisfies this configuration's software-GPU,
    /// vendor, and kind filters.
    #[must_use]
    pub fn accepts(&self, info: &DeviceInfo) -> bool {
        if info.kind == DeviceKind::SoftwareGpu && !self.include_software_gpus {
            return false;
        }
        if !self.vendor_filter.is_empty() && !self.vendor_filter.contains(&info.vendor) {
            return false;
        }
        if !self.kind_filter.is_empty() && !self.kind_filter.contains(&info.kind) {
            return false;
        }
        true
    }
}

/// Outcome of probing a single backend during system discovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendProbeStatus {
    /// Backend was compiled in and yielded at least one usable device.
    CompiledAndAcquired,
    /// Backend was compiled in, probed, and returned no usable devices.
    Unavailable,
    /// Backend was explicitly disabled in [`SystemDiscoveryConfig`].
    SkippedByConfig,
    /// Backend feature was not compiled into this build.
    NotCompiled,
}

/// Diagnostic record describing one backend's probe result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendDiagnostic {
    /// Backend name (`"cuda"`, `"rocm"`, `"wgpu"`, `"host"`).
    pub backend: &'static str,
    /// Outcome status for this backend.
    pub status: BackendProbeStatus,
    /// Number of devices acquired from this backend.
    pub acquired_count: usize,
    /// Number of duplicate adapters skipped because a native backend already
    /// claimed the physical GPU.
    pub deduplicated_count: usize,
    /// Non-fatal diagnostic notes explaining skipped adapters or errors.
    pub notes: Vec<String>,
}

/// Aggregate report of every backend probed during complete-system discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SystemDiscoveryReport {
    /// Per-backend probe diagnostics in discovery order.
    pub backends: Vec<BackendDiagnostic>,
}

/// One device's assigned contiguous item range from [`partition_work`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceWorkSlice {
    /// Index into the caller's device/weight slice.
    pub device_index: usize,
    /// Half-open item range assigned to this device.
    pub range: Range<usize>,
}

/// Partition `0..total_items` across devices proportionally to `weights`.
///
/// Zero-weight devices are skipped. When `alignment > 1` and
/// `total_items < alignment`, all work is assigned to the highest-weighted
/// active device (breaking ties toward the earliest active device) so tiny
/// inputs are not split below alignment. When `alignment > 1` and
/// `total_items >= alignment`, intermediate boundaries are rounded to multiples
/// of `alignment`. The final participating device always receives the exact
/// remainder so the returned ranges are contiguous, non-overlapping, and cover
/// `0..total_items` completely.
///
/// Returns an empty `Vec` when `total_items == 0` or the total weight is zero.
#[must_use]
pub fn partition_work(
    total_items: usize,
    weights: &[u64],
    alignment: usize,
) -> Vec<DeviceWorkSlice> {
    if total_items == 0 || weights.is_empty() {
        return Vec::new();
    }
    let align = alignment.max(1);
    let active: Vec<(usize, u128)> = weights
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(idx, w)| (w > 0).then_some((idx, u128::from(w))))
        .collect();
    if active.is_empty() {
        return Vec::new();
    }
    let best_device = || {
        active
            .iter()
            .copied()
            .reduce(|best, cur| if cur.1 > best.1 { cur } else { best })
            .unwrap_or(active[0])
            .0
    };
    if align > 1 && total_items <= align {
        return vec![DeviceWorkSlice {
            device_index: best_device(),
            range: 0..total_items,
        }];
    }
    let total_weight: u128 = active.iter().map(|(_, w)| *w).sum();
    // Shift weights into <= 64 bits so `total * numer` cannot overflow `u128`.
    let shift = (128 - total_weight.leading_zeros()).saturating_sub(64);
    let denom = (total_weight >> shift).max(1);
    let total = total_items as u128;

    let mut slices = Vec::with_capacity(active.len());
    let mut cursor = 0_usize;
    let mut cumulative_weight = 0_u128;

    for (pos, &(device_index, weight)) in active.iter().enumerate() {
        let is_last = pos + 1 == active.len();
        cumulative_weight += weight;
        if is_last {
            if cursor < total_items {
                let target = if cursor == 0 {
                    best_device()
                } else {
                    device_index
                };
                slices.push(DeviceWorkSlice {
                    device_index: target,
                    range: cursor..total_items,
                });
            }
            break;
        }
        let numer = (cumulative_weight >> shift).min(denom);
        let raw = (total * numer) / denom;
        let raw_usize = usize::try_from(raw).unwrap_or(total_items);
        let aligned = if align > 1 && total_items >= align {
            (raw_usize / align) * align
        } else {
            raw_usize
        };
        let end = aligned.clamp(cursor, total_items);
        if end > cursor {
            slices.push(DeviceWorkSlice {
                device_index,
                range: cursor..end,
            });
            cursor = end;
        }
        if cursor >= total_items {
            break;
        }
    }

    slices
}

/// Transfer a buffer from `src_device` to a newly allocated buffer on
/// `dst_device` through host memory.
///
/// Zero-length buffers allocate an empty destination without host staging.
pub fn transfer_buffer<Src, Dst, T>(
    src_device: &Src,
    src: &Src::Buffer<T>,
    dst_device: &Dst,
) -> Result<Dst::Buffer<T>>
where
    Src: ComputeDevice,
    Dst: ComputeDevice,
    T: Pod,
{
    if src.len() == 0 {
        return dst_device.alloc_zeroed::<T>(0);
    }
    let host = src_device.download_owned(src)?;
    dst_device.upload(&host)
}

/// Transfer a buffer from `src_device` into an existing equal-length buffer on
/// `dst_device` through host memory.
///
/// Rejects length mismatches with [`HephaestusError::LengthMismatch`] before
/// transferring any bytes.
pub fn transfer_buffer_into<Src, Dst, T>(
    src_device: &Src,
    src: &Src::Buffer<T>,
    dst_device: &Dst,
    dst: &Dst::Buffer<T>,
) -> Result<()>
where
    Src: ComputeDevice,
    Dst: ComputeDevice,
    T: Pod,
{
    if src.len() != dst.len() {
        return Err(HephaestusError::LengthMismatch {
            host_len: src.len(),
            device_len: dst.len(),
        });
    }
    if src.len() == 0 {
        return Ok(());
    }
    let host = src_device.download_owned(src)?;
    dst_device.write_buffer(dst, &host)
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == word)
}

fn contains_any_word(haystack: &str, words: &[&str]) -> bool {
    words.iter().any(|word| contains_word(haystack, word))
}

fn kinds_compatible(a: DeviceKind, b: DeviceKind) -> bool {
    a == b || a == DeviceKind::Other || b == DeviceKind::Other
}

fn normalize_device_name(name: &str) -> String {
    let lower = name
        .to_ascii_lowercase()
        .replace("(r)", " ")
        .replace("(tm)", " ")
        .replace("(c)", " ");
    let mut cleaned = String::with_capacity(lower.len());
    let mut last_space = true;
    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() {
            cleaned.push(ch);
            last_space = false;
        } else if !last_space {
            cleaned.push(' ');
            last_space = true;
        }
    }
    let tokens: Vec<&str> = cleaned
        .split_whitespace()
        .filter(|tok| !matches!(*tok, "graphics" | "gpu" | "adapter" | "series"))
        .collect();
    tokens.join(" ")
}

fn extract_model_tokens(normalized: &str) -> Vec<String> {
    normalized
        .split_whitespace()
        .filter(|tok| {
            !matches!(
                *tok,
                "nvidia"
                    | "corporation"
                    | "amd"
                    | "advanced"
                    | "micro"
                    | "devices"
                    | "radeon"
                    | "intel"
                    | "corp"
                    | "apple"
            )
        })
        .map(str::to_owned)
        .collect()
}

fn tokens_subset(small: &[String], large: &[String]) -> bool {
    if small.is_empty() || small.len() > large.len() {
        return false;
    }
    small.iter().all(|tok| large.contains(tok))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(
        backend: &'static str,
        name: &str,
        vendor: DeviceVendor,
        kind: DeviceKind,
        pci: Option<&str>,
    ) -> DeviceInfo {
        DeviceInfo {
            backend,
            name: name.to_owned(),
            vendor,
            vendor_id: None,
            device_id: None,
            kind,
            pci_bus_id: pci.and_then(PciBusId::parse),
            backend_ordinal: 0,
            driver: None,
        }
    }

    #[test]
    fn vendor_classification_handles_pci_ids_and_name_hints() {
        assert_eq!(
            DeviceVendor::classify(0x10DE, "Unknown"),
            DeviceVendor::Nvidia
        );
        assert_eq!(DeviceVendor::classify(0x1002, "Unknown"), DeviceVendor::Amd);
        assert_eq!(DeviceVendor::classify(0x1022, "Unknown"), DeviceVendor::Amd);
        assert_eq!(
            DeviceVendor::classify(0x8086, "Unknown"),
            DeviceVendor::Intel
        );
        assert_eq!(
            DeviceVendor::classify(0x106B, "Unknown"),
            DeviceVendor::Apple
        );
        assert_eq!(
            DeviceVendor::classify(0x1414, "Microsoft Basic Render Driver"),
            DeviceVendor::Microsoft
        );
        assert_eq!(
            DeviceVendor::classify(0, "Intel(R) Arc(TM) A770 Graphics"),
            DeviceVendor::Intel
        );
        assert_eq!(
            DeviceVendor::classify(0, "AMD Radeon RX 7900 XTX"),
            DeviceVendor::Amd
        );
        assert_eq!(
            DeviceVendor::classify(0, "GeForce RTX 5080"),
            DeviceVendor::Nvidia
        );
        assert_eq!(
            DeviceVendor::classify(0, "Apple M4 Max"),
            DeviceVendor::Apple
        );
        assert_eq!(
            DeviceVendor::classify(0xBEEF, "Custom"),
            DeviceVendor::Other(0xBEEF)
        );
    }

    #[test]
    fn vendor_name_hint_avoids_substring_false_positives() {
        assert_eq!(DeviceVendor::from_name_hint("Swarm Compute"), None);
        assert_eq!(DeviceVendor::from_name_hint("Plane Accelerator"), None);
        assert_eq!(DeviceVendor::from_name_hint("SPARC Engine"), None);

        assert_eq!(
            DeviceVendor::from_name_hint("Intel(R) Arc(TM) B580"),
            Some(DeviceVendor::Intel)
        );
        assert_eq!(
            DeviceVendor::from_name_hint("Apple ANE"),
            Some(DeviceVendor::Apple)
        );
        assert_eq!(
            DeviceVendor::from_name_hint("AWS Trainium2"),
            Some(DeviceVendor::Amazon)
        );
        assert_eq!(
            DeviceVendor::from_name_hint("ARM Mali-G715"),
            Some(DeviceVendor::Arm)
        );
        assert_eq!(
            DeviceVendor::from_name_hint("WARP"),
            Some(DeviceVendor::Microsoft)
        );
    }

    #[test]
    fn future_accelerator_vendors_and_kinds_classify_cleanly() {
        assert_eq!(
            DeviceVendor::classify(0x1AE0, "Unknown"),
            DeviceVendor::Google
        );
        assert_eq!(
            DeviceVendor::classify(0x1D0F, "Unknown"),
            DeviceVendor::Amazon
        );
        assert_eq!(
            DeviceVendor::classify(0x19E5, "Unknown"),
            DeviceVendor::Huawei
        );
        assert_eq!(
            DeviceVendor::classify(0x10EE, "Unknown"),
            DeviceVendor::Xilinx
        );
        assert_eq!(
            DeviceVendor::classify(0x1E52, "Unknown"),
            DeviceVendor::Tenstorrent
        );
        assert_eq!(
            DeviceVendor::classify(0x1DE0, "Unknown"),
            DeviceVendor::Groq
        );
        assert_eq!(
            DeviceVendor::classify(0, "AMD Ryzen AI XDNA NPU"),
            DeviceVendor::Amd
        );
        assert_eq!(
            DeviceVendor::classify(0, "Intel Gaudi 3"),
            DeviceVendor::Intel
        );
        assert_eq!(
            DeviceVendor::classify(0, "Apple Neural Engine"),
            DeviceVendor::Apple
        );
        assert_eq!(
            DeviceVendor::classify(0, "Qualcomm Hexagon NPU"),
            DeviceVendor::Qualcomm
        );
        assert_eq!(
            DeviceVendor::classify(0, "Google Cloud TPU v5p"),
            DeviceVendor::Google
        );
        assert_eq!(
            DeviceVendor::classify(0, "AWS Trainium2"),
            DeviceVendor::Amazon
        );
        assert_eq!(
            DeviceVendor::classify(0, "Cerebras WSE-3"),
            DeviceVendor::Cerebras
        );
        assert_eq!(
            DeviceVendor::classify(0, "SambaNova SN40L"),
            DeviceVendor::SambaNova
        );

        assert!(DeviceKind::Npu.is_accelerator());
        assert!(DeviceKind::Tpu.is_matrix_accelerator());
        assert!(DeviceKind::Asic.is_matrix_accelerator());
        assert!(DeviceKind::Npu.is_low_power_accelerator());
        assert!(DeviceKind::Dsp.is_unified_memory_default());
        assert!(!DeviceKind::Npu.is_gpu());
        assert!(!DeviceKind::SoftwareGpu.is_accelerator());
        assert!(!DeviceKind::Cpu.is_accelerator());

        let tpu = info(
            "pjrt",
            "TPU v5p",
            DeviceVendor::Google,
            DeviceKind::Tpu,
            None,
        );
        let npu = info(
            "xdna",
            "AMD Ryzen AI NPU",
            DeviceVendor::Amd,
            DeviceKind::Npu,
            None,
        );
        assert!(tpu.is_native_vendor_backend());
        assert!(npu.is_native_vendor_backend());
        assert!(tpu.relative_compute_weight(None, None) > npu.relative_compute_weight(None, None));
    }

    #[test]
    fn software_adapter_detection_is_accurate() {
        assert!(is_software_adapter_name(
            "llvmpipe (LLVM 18)",
            DeviceVendor::Other(0x10005)
        ));
        assert!(is_software_adapter_name("lavapipe", DeviceVendor::Other(0)));
        assert!(is_software_adapter_name(
            "SwiftShader Device",
            DeviceVendor::Other(0)
        ));
        assert!(is_software_adapter_name(
            "Microsoft Basic Render Driver",
            DeviceVendor::Microsoft
        ));
        assert!(is_software_adapter_name("WARP", DeviceVendor::Microsoft));
        assert!(!is_software_adapter_name(
            "Intel(R) Arc(TM) B580 Graphics",
            DeviceVendor::Intel
        ));
        assert!(!is_software_adapter_name(
            "Intel(R) UHD Graphics 770",
            DeviceVendor::Intel
        ));
    }

    #[test]
    fn pci_bus_id_parses_and_formats_canonically() {
        let full = PciBusId::parse("0000:0a:1f.2").expect("full PCI bus id");
        assert_eq!(full.domain, 0);
        assert_eq!(full.bus, 0x0a);
        assert_eq!(full.device, 0x1f);
        assert_eq!(full.function, 2);
        assert_eq!(full.to_string(), "0000:0a:1f.2");

        let short = PciBusId::parse("03:00.0").expect("short PCI bus id");
        assert_eq!(short.to_string(), "0000:03:00.0");

        assert!(PciBusId::parse("not-a-pci-id").is_none());
    }

    #[test]
    fn dedup_amd_rocm_and_nvidia_cuda_keeps_distinct_gpus() {
        let mut claims = NativeDeviceClaims::default();
        claims.record(&info(
            "cuda",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
        ));
        claims.record(&info(
            "rocm",
            "AMD Radeon RX 7900 XTX",
            DeviceVendor::Amd,
            DeviceKind::DiscreteGpu,
            Some("0000:03:00.0"),
        ));

        // Matching WGPU Vulkan handles are deduplicated.
        assert!(claims.claim_matching_portable(&info(
            "wgpu",
            "GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            None,
        )));
        assert!(claims.claim_matching_portable(&info(
            "wgpu",
            "Radeon RX 7900 XTX",
            DeviceVendor::Amd,
            DeviceKind::DiscreteGpu,
            None,
        )));
        // A third distinct Intel GPU is retained.
        assert!(!claims.claim_matching_portable(&info(
            "wgpu",
            "Intel(R) Arc(TM) A770 Graphics",
            DeviceVendor::Intel,
            DeviceKind::DiscreteGpu,
            None,
        )));
    }

    #[test]
    fn dedup_amd_rocm_dgpu_does_not_drop_amd_igpu() {
        let mut claims = NativeDeviceClaims::default();
        claims.record(&info(
            "rocm",
            "AMD Radeon RX 7900 XTX",
            DeviceVendor::Amd,
            DeviceKind::DiscreteGpu,
            Some("0000:03:00.0"),
        ));
        claims.record(&info(
            "cuda",
            "NVIDIA GeForce RTX 4080",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
        ));

        assert!(!claims.claim_matching_portable(&info(
            "wgpu",
            "AMD Radeon(TM) Graphics",
            DeviceVendor::Amd,
            DeviceKind::IntegratedGpu,
            None,
        )));
        assert!(claims.claim_matching_portable(&info(
            "wgpu",
            "AMD Radeon RX 7900 XTX",
            DeviceVendor::Amd,
            DeviceKind::DiscreteGpu,
            None,
        )));
    }

    #[test]
    fn dedup_two_identical_nvidia_gpus_consumes_one_claim_each() {
        let mut claims = NativeDeviceClaims::default();
        claims.record(&info(
            "cuda",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
        ));
        claims.record(&info(
            "cuda",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:02:00.0"),
        ));

        assert!(claims.claim_matching_portable(&info(
            "wgpu",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            None,
        )));
        assert!(claims.claim_matching_portable(&info(
            "wgpu",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            None,
        )));
        // Claims exhausted: a third RTX 4090 would be kept.
        assert!(!claims.claim_matching_portable(&info(
            "wgpu",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            None,
        )));
        // Intel iGPU on the same host is always kept.
        assert!(!claims.claim_matching_portable(&info(
            "wgpu",
            "Intel(R) UHD Graphics 770",
            DeviceVendor::Intel,
            DeviceKind::IntegratedGpu,
            None,
        )));
    }

    #[test]
    fn dedup_matches_by_pci_bus_id_even_when_names_differ() {
        let mut claims = NativeDeviceClaims::default();
        claims.record(&info(
            "rocm",
            "gfx1100",
            DeviceVendor::Amd,
            DeviceKind::DiscreteGpu,
            Some("0000:0c:00.0"),
        ));

        assert!(claims.claim_matching_portable(&info(
            "wgpu",
            "Radeon RX 7900 XTX (RADV NAVI31)",
            DeviceVendor::Amd,
            DeviceKind::DiscreteGpu,
            Some("0000:0c:00.0"),
        )));
    }

    #[test]
    fn partition_work_covers_range_with_alignment_and_skips_zero_weights() {
        assert!(partition_work(0, &[100, 200], 1).is_empty());
        assert!(partition_work(100, &[0, 0], 1).is_empty());

        let slices = partition_work(1000, &[0, 700, 300], 64);
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].device_index, 1);
        assert_eq!(slices[1].device_index, 2);
        assert_eq!(slices[0].range.start, 0);
        assert_eq!(slices[0].range.end % 64, 0);
        assert_eq!(slices[0].range.end, slices[1].range.start);
        assert_eq!(slices[1].range.end, 1000);

        // Tiny item count below alignment still covers everything cleanly.
        let tiny = partition_work(3, &[100, 100, 100], 64);
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny[0].range, 0..3);

        // Large weights do not overflow.
        let large = partition_work(1024, &[u64::MAX / 2, u64::MAX / 2], 1);
        assert_eq!(large.len(), 2);
        assert_eq!(large[0].range.start, 0);
        assert_eq!(large[0].range.end, large[1].range.start);
        assert_eq!(large[1].range.end, 1024);
    }

    #[test]
    fn discovery_config_filters_vendors_kinds_and_software_adapters() {
        let sw = info(
            "wgpu",
            "llvmpipe",
            DeviceVendor::Other(0),
            DeviceKind::SoftwareGpu,
            None,
        );
        let arc = info(
            "wgpu",
            "Intel(R) Arc(TM) A770 Graphics",
            DeviceVendor::Intel,
            DeviceKind::DiscreteGpu,
            None,
        );
        let igpu = info(
            "wgpu",
            "Intel(R) UHD Graphics 770",
            DeviceVendor::Intel,
            DeviceKind::IntegratedGpu,
            None,
        );

        let default_cfg = SystemDiscoveryConfig::complete_system();
        assert!(!default_cfg.accepts(&sw));
        assert!(default_cfg.accepts(&arc));
        assert!(default_cfg.accepts(&igpu));

        let sw_cfg = default_cfg.clone().with_software_gpus(true);
        assert!(sw_cfg.accepts(&sw));

        let intel_igpu_cfg = SystemDiscoveryConfig::complete_system()
            .with_vendors(vec![DeviceVendor::Intel])
            .with_kinds(vec![DeviceKind::IntegratedGpu]);
        assert!(!intel_igpu_cfg.accepts(&arc));
        assert!(intel_igpu_cfg.accepts(&igpu));
    }

    #[test]
    fn native_device_claims_never_merge_distinct_pci_bus_ids() {
        let gpu_a = info(
            "cuda",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
        );
        let wgpu_b = info(
            "wgpu",
            "NVIDIA GeForce RTX 4090",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:02:00.0"),
        );
        let mut claims = NativeDeviceClaims::default();
        claims.record(&gpu_a);
        assert!(
            !claims.claim_matching_portable(&wgpu_b),
            "distinct PCI bus IDs must never collapse via name match"
        );

        let rtx_4080 = info(
            "cuda",
            "NVIDIA GeForce RTX 4080",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:03:00.0"),
        );
        let rtx_4080_super = info(
            "wgpu",
            "NVIDIA GeForce RTX 4080 SUPER",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:04:00.0"),
        );
        let mut subset_claims = NativeDeviceClaims::default();
        subset_claims.record(&rtx_4080);
        assert!(
            !subset_claims.claim_matching_portable(&rtx_4080_super),
            "distinct PCI bus IDs must never collapse via token subset match"
        );
    }

    #[test]
    fn partition_work_handles_alignment_edge_and_huge_weights() {
        // Equal to alignment routes to the highest-weighted device (index 0).
        let eq = partition_work(256, &[1000, 100], 256);
        assert_eq!(eq.len(), 1);
        assert_eq!(eq[0].device_index, 0);
        assert_eq!(eq[0].range, 0..256);

        // When earlier devices align down to 0, cursor == 0 routes to highest weight.
        let round_zero = partition_work(256, &[1000, 200], 256);
        assert_eq!(round_zero.len(), 1);
        assert_eq!(round_zero[0].device_index, 0);
        assert_eq!(round_zero[0].range, 0..256);

        // Huge weights with usize::MAX must not overflow u128.
        let huge = partition_work(usize::MAX, &[u64::MAX, u64::MAX, u64::MAX], 1);
        assert_eq!(huge.len(), 3);
        assert_eq!(huge[0].range.start, 0);
        assert_eq!(huge[2].range.end, usize::MAX);
    }
}
