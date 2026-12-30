# Heterogeneous Architecture & Regulation Blueprint

Hephaestus is designed to discover, profile, and coordinate **every** compute
device on a machine — today's CPUs and multi-vendor GPUs as well as emerging
NPUs, TPUs, FPGAs, DSPs, and custom AI ASICs — without double-counting physical
silicon or over-subscribing shared memory pools.

This chapter defines the architecture boundaries inside Hephaestus and the
coordinated roadmap with **Themis** (topology & locality law), **Moirai**
(dispatch regulation & execution), and **Mnemosyne** (memory-domain budgeting
& staging regulation).

## 1. Supported & Target Accelerator Matrix

| Family | Vendors / Examples | `DeviceKind` | Execution Model | Current / Planned Dialect |
| --- | --- | --- | --- | --- |
| Discrete GPU (native) | NVIDIA CUDA, AMD ROCm/HIP | `DiscreteGpu` | `Simt` | `CudaC`, `HipC` (dynamic `libloading`) |
| Discrete / Integrated GPU (portable) | Intel Arc, Intel UHD/Iris/Arc iGPU, AMD Vulkan, NVIDIA Vulkan, Apple Silicon | `DiscreteGpu` / `IntegratedGpu` | `Simt` | `Wgsl` (WGPU / Metal) |
| Host CPU | x86-64 / AArch64 SIMD + MIMD | `Cpu` | `SimdMimd` | `Host` (`hephaestus-host`) |
| NPU | Intel AI Boost, AMD XDNA / Ryzen AI, Apple Neural Engine, Qualcomm Hexagon, Huawei Ascend | `Npu` | `NeuralEngine` | `OnnxIr`, `MlirAie`, `CoreMlMil` (`GraphDevice`) |
| TPU | Google Cloud TPU (PJRT) | `Tpu` | `SystolicArray` | `StableHlo` (`GraphDevice`) |
| FPGA / Adaptive SoC | AMD Xilinx Alveo / Versal | `Fpga` | `Dataflow` | `GraphDevice` / custom `KernelDialect` |
| DSP | Qualcomm Hexagon / embedded DSP | `Dsp` | `Dataflow` | `OnnxIr` / custom dialect |
| AI ASIC | AWS Trainium/Inferentia, Groq LPU, Cerebras WSE, SambaNova, Tenstorrent | `Asic` | `GraphCompiled` / `SystolicArray` | `StableHlo` / vendor `GraphDialect` |

Both `DeviceVendor` and `DeviceKind` are `#[non_exhaustive]` so new vendors
and accelerator classes land without breaking downstream callers.

## 2. Two Complementary Execution Seams

- **SIMT Kernels (`KernelDevice` / `KernelDialect`)** — WGSL, CUDA C++, HIP C++,
  and future shader/compute dialects (e.g. Level Zero SPIR-V, SYCL, Metal).
- **Compiled Tensor Graphs (`GraphDevice` / `GraphDialect`)** — ahead-of-time
  graph IRs for non-SIMT matrix and dataflow engines (`StableHlo`, `OnnxIr`,
  `CoreMlMil`, `MlirAie`). Like `KernelDialect`, `GraphDialect` is an open trait
  so external backend crates can introduce new dialects without modifying
  `hephaestus-core`.

## 3. Regulation Seams in Hephaestus

### Identity, Topology & Locality (`accelerator_profile`)

- `MemoryDomainId` — groups unified-memory devices (CPU + iGPU + on-die NPU +
  Apple Silicon) under `MemoryDomainId::HOST_UNIFIED`, while assigning disjoint
  IDs to discrete PCIe accelerators (via `PciBusId` or `(backend, ordinal)`).
- `AcceleratorTopology` — wraps `themis::GpuTopology`, `themis::TpuTopology`,
  `themis::CpuTopology`, `NpuTopology`, and `CustomAcceleratorTopology`.
- `MemoryProfile` & `DispatchProfile` — describe primary `themis::MemoryTier`,
  NUMA locality, live free bytes (CUDA/ROCm), precision bitflags (`PrecisionSet`),
  workload capabilities (`WorkloadKindSet`), launch overhead tiers, dynamic
  shape support, and minimum efficient work-item thresholds.
- `TransferPlan::between(src, dst)` — classifies `SameDevice`,
  `UnifiedCoherent` (zero host staging), and `PcieHostStaged` (recommending
  `MemoryTier::HostPinned` on the nearest NUMA node when supported).

### Memory Regulation Seam (`MemoryRegulator` → Mnemosyne)

- `MemoryDomainPolicy` defines soft/hard byte limits per `MemoryDomainId`.
- `admit_allocation(domain, tier, bytes)` rejects budgeted-only tiers
  (`MemoryTier::Registers`, `MemoryTier::SharedMem`), enforces hard limits
  atomically, and returns an RAII `MemoryReservation`.
- `domain_pressure(domain)` reports `Normal`, `Elevated`, `High`, or `Critical`
  across the entire shared domain so concurrent CPU + iGPU + NPU activity cannot
  blindly oversubscribe unified DRAM.
- `SystemMemoryRegulator` provides the default in-process implementation until
  Mnemosyne supplies a cross-subsystem regulator.

### Dispatch Regulation & Execution Seams (`DispatchRegulator` / `DispatchExecutor` → Moirai)

- `DispatchRegulator::plan_dispatch` combines:
  1. Static precision, workload, and dynamic-shape capability filtering.
  2. Launch-overhead gating (routing tiny or latency-sensitive ops to CPU/local
     accelerators rather than high-overhead graph-compiled accelerators).
  3. Memory-pressure scaling and `Critical`-domain shedding.
  4. Low-power preference boosting (`IntegratedGpu`, `Npu`, `Dsp`).
  5. Closed-loop EWMA throughput adaptation and consecutive-failure cooldown.
- `DispatchExecutor::execute_all` decouples shard fan-out from ad-hoc OS thread
  spawning (`ScopedThreadExecutor` by default), letting Moirai bind tasks onto
  its NUMA-aware worker pools.
- `SystemDevices::execute_regulated` and `SystemDevices::scatter_regulated` wire
  all three seams end-to-end with automatic `MemoryReservation` release and
  per-shard telemetry feedback.

## 4. Coordinated Cross-Repo Roadmap

### Themis (`themis-topology`)

1. Promote `NpuTopology` / `NpuDeviceProperties`, `CustomAcceleratorTopology`,
   and an `#[non_exhaustive]` `AcceleratorTopology` enum upstream so
   Hephaestus re-exports them directly instead of mirroring them locally.
2. Extend `MemoryTier` with `Unified`, `Sram` (budgeted on-chip scratchpad,
   non-host-allocatable), and `Cxl` (host-attached pooled memory).
3. Refine `TpuDeviceProperties` fields from zero-sentinel integers to
   `Option<NonZero*>` matching `GpuDeviceProperties` so unreported capacity is
   type-level absence.
4. Carry optional `numa_node: Option<NumaNodeId>` and
   `locality_domain: Option<LocalityDomainId>` on GPU/TPU/NPU topologies plus a
   peer-interconnect distance matrix (NVLink / xGMI / ICI / PCIe hops).

### Moirai (`moirai-executor` & `moirai-gpu`)

1. Implement `DispatchExecutor` on `moirai-executor` using
   `themis::bind_current_thread_to` so each accelerator's host feeder thread is
   pinned to the device's closest NUMA node.
2. Extend `moirai-gpu` toward an architecture-general occupancy and batching
   planner covering both SIMT (`GpuTopology × KernelResourceBudget`) and
   matrix/graph accelerators (`NpuTopology`/`TpuTopology × tile/SRAM budgets`).
3. Implement `DispatchRegulator` using Moirai's scheduler metrics, queue
   permits (`max_in_flight`), thermal/power budgets, and closed-loop EWMA
   throughput feedback across heterogeneous pools.

### Mnemosyne (`mnemosyne-core`, `mnemosyne-backend`, `mnemosyne-heap`)

1. Generalize device memory backends beyond hardcoded CUDA ordinal `0` to
   multi-vendor, multi-ordinal handles (CUDA, ROCm/HIP, Level Zero, PJRT).
2. Track aggregate pressure across `MemoryDomainId::HOST_UNIFIED` so CPU,
   integrated GPU, and on-die NPU allocations share one coherent ceiling.
3. Key `HostPinned` DMA staging pools by `TransferPlan::staging_numa_node` so
   PCIe transfers avoid cross-socket DRAM bounces.
4. Add an `AcceleratorTileBudget` companion to `KernelResourceBudget` for
   non-host-allocatable NPU/TPU/FPGA on-chip SRAM accounting.
