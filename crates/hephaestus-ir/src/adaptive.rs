//! Adaptive kernel specialization and closed-loop runtime tuning driven by
//! **Themis** (device topology), **Mnemosyne** (memory pressure), and
//! **Moirai** (lock-sharded caching and dispatch telemetry).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use hephaestus_core::{
    AcceleratorTopology, DeviceProfile, DispatchRegulator, DispatchTelemetry, MemoryDomainId,
    MemoryPressure, MemoryRegulator, WorkloadKind,
};

use crate::ir::WorkgroupSize;
use crate::validate::MAX_WORKGROUP_INVOCATIONS;

/// Default maximum cached entries retained by [`AdaptiveKernelTuner`].
pub const DEFAULT_TUNER_CAPACITY: usize = 256;

const MAX_CANDIDATES: usize = 4;
const EWMA_ALPHA: f64 = 0.3;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv_mix(mut hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    hash
}

/// Kernel-fusion aggressiveness selected from live Mnemosyne memory pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FusionPolicy {
    /// Favor minimal register/shared-memory pressure over aggressive fusion.
    Minimal = 0,
    /// Balance fusion depth, occupancy, and intermediate reuse.
    #[default]
    Balanced = 1,
    /// Aggressively fuse chains to eliminate intermediate storage allocations.
    Aggressive = 2,
}

impl FusionPolicy {
    /// Derive fusion aggressiveness from a Mnemosyne [`MemoryPressure`] tier.
    #[inline]
    #[must_use]
    pub const fn from_memory_pressure(pressure: MemoryPressure) -> Self {
        match pressure {
            MemoryPressure::Normal => Self::Balanced,
            MemoryPressure::Elevated | MemoryPressure::High | MemoryPressure::Critical => {
                Self::Aggressive
            }
        }
    }
}

/// Static description of a kernel launch used to specialize workgroup geometry,
/// grid-stride unrolling, and shared-memory budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelShapeHint {
    /// Logical element count processed by the kernel.
    pub work_items: usize,
    /// Whether `workgroup_size.x` must be a power of two (e.g. tree reductions).
    pub requires_power_of_two: bool,
    /// Shared-memory bytes required per thread (0 for pure elementwise kernels).
    pub shared_bytes_per_thread: u32,
    /// Workload class reported to Moirai's [`DispatchRegulator`].
    pub workload_kind: WorkloadKind,
    /// Number of input storage buffers bound by the kernel.
    pub input_count: u16,
    /// Byte size of the primary element scalar type.
    pub scalar_bytes: u8,
}

impl KernelShapeHint {
    /// Hint for a 1-D fused elementwise kernel processing `work_items` elements.
    #[inline]
    #[must_use]
    pub const fn elementwise(work_items: usize) -> Self {
        Self {
            work_items,
            requires_power_of_two: false,
            shared_bytes_per_thread: 0,
            workload_kind: WorkloadKind::GeneralCompute,
            input_count: 1,
            scalar_bytes: 4,
        }
    }

    /// Hint for a 1-D fused map-reduce kernel with per-thread shared-memory scratch.
    #[inline]
    #[must_use]
    pub const fn map_reduce(work_items: usize, scalar_bytes: u8) -> Self {
        Self {
            work_items,
            requires_power_of_two: true,
            shared_bytes_per_thread: scalar_bytes as u32,
            workload_kind: WorkloadKind::GeneralCompute,
            input_count: 1,
            scalar_bytes,
        }
    }

    /// Override the number of bound input storage buffers.
    #[inline]
    #[must_use]
    pub const fn with_input_count(mut self, input_count: u16) -> Self {
        self.input_count = input_count;
        self
    }

    /// Override the Moirai [`WorkloadKind`] classification.
    #[inline]
    #[must_use]
    pub const fn with_workload_kind(mut self, workload_kind: WorkloadKind) -> Self {
        self.workload_kind = workload_kind;
        self
    }

    /// Override the primary element scalar byte width.
    #[inline]
    #[must_use]
    pub const fn with_scalar_bytes(mut self, scalar_bytes: u8) -> Self {
        self.scalar_bytes = scalar_bytes;
        self
    }
}

/// Hardware-, memory-, and telemetry-specialized kernel geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelSpecialization {
    /// Thread-block dimensions emitted into the compute module.
    pub workgroup_size: WorkgroupSize,
    /// Coalesced elements processed per thread (`1`, `2`, or `4`).
    pub elements_per_thread: u8,
    /// Fusion policy derived from live memory pressure.
    pub fusion_policy: FusionPolicy,
    /// Upper shared-memory budget (bytes) allowed for this specialization.
    pub shared_mem_budget_bytes: u32,
}

impl Default for KernelSpecialization {
    fn default() -> Self {
        Self {
            workgroup_size: WorkgroupSize::new_1d(256),
            elements_per_thread: 1,
            fusion_policy: FusionPolicy::Balanced,
            shared_mem_budget_bytes: 16 * 1024,
        }
    }
}

impl KernelSpecialization {
    /// Compute the 1-D workgroup count needed to cover `work_items` elements.
    ///
    /// Returns `None` when the workgroup count overflows `u32`.
    #[inline]
    #[must_use]
    pub const fn covering_workgroups_1d(self, work_items: usize) -> Option<u32> {
        if work_items == 0 {
            return Some(0);
        }
        let ept = if self.elements_per_thread == 0 {
            1
        } else {
            self.elements_per_thread
        };
        let tile = (self.workgroup_size.x as u64) * (ept as u64);
        if tile == 0 {
            return None;
        }
        let groups = (work_items as u64).div_ceil(tile);
        if groups > u32::MAX as u64 {
            None
        } else {
            Some(groups as u32)
        }
    }

    /// Deterministic 64-bit hash representing this specialization for pipeline caching.
    #[inline]
    #[must_use]
    pub const fn tuning_hash(self) -> u64 {
        let mut h = FNV_OFFSET;
        h = fnv_mix(h, self.workgroup_size.x as u64);
        h = fnv_mix(h, self.workgroup_size.y as u64);
        h = fnv_mix(h, self.workgroup_size.z as u64);
        h = fnv_mix(h, self.elements_per_thread as u64);
        h = fnv_mix(h, self.fusion_policy as u64);
        h
    }
}

/// Stateless planner translating **Themis** topology and **Mnemosyne** memory
/// pressure into concrete [`KernelSpecialization`] configurations.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdaptiveKernelPlanner;

impl AdaptiveKernelPlanner {
    /// Plan a single specialized kernel configuration from device topology and memory pressure.
    #[must_use]
    pub fn plan(
        profile: Option<&DeviceProfile>,
        memory: Option<&dyn MemoryRegulator>,
        hint: KernelShapeHint,
    ) -> KernelSpecialization {
        let pressure = current_pressure(profile, memory);
        let fusion_policy = FusionPolicy::from_memory_pressure(pressure);
        let (warp, max_threads, shared_limit, compute_units) = topology_constraints(profile);

        let pressure_shared_cap = match pressure {
            MemoryPressure::Normal => shared_limit,
            MemoryPressure::Elevated => shared_limit.min(32 * 1024),
            MemoryPressure::High => (shared_limit / 2).max(1024),
            MemoryPressure::Critical => (shared_limit / 4).max(512),
        };
        let shared_mem_budget_bytes = pressure_shared_cap.min(shared_limit);

        let mut wg = if hint.work_items <= 64 {
            64
        } else if hint.work_items <= 4096 {
            128
        } else {
            256
        };

        // Respect device thread limits and wave/warp alignment.
        wg = wg.min(max_threads).min(MAX_WORKGROUP_INVOCATIONS);
        if let Some(max_by_smem) = shared_mem_budget_bytes.checked_div(hint.shared_bytes_per_thread)
            && max_by_smem > 0
        {
            wg = wg.min(max_by_smem);
        }
        // Under high/critical pressure cap workgroup width so smaller resident footprints stay schedulable.
        if matches!(pressure, MemoryPressure::High | MemoryPressure::Critical) {
            wg = wg.min(128);
        }
        // Align to reported warp/wavefront width (or round to power of two for tree reductions).
        wg = normalize_workgroup_x(wg, warp, max_threads, hint.requires_power_of_two);

        // Select coalesced grid-stride unroll factor.
        let large_per_unit = match compute_units {
            Some(cu) if cu > 0 => hint.work_items >= (cu as usize).saturating_mul(wg as usize * 8),
            _ => hint.work_items >= (wg as usize).saturating_mul(64),
        };
        let elements_per_thread = match pressure {
            MemoryPressure::High | MemoryPressure::Critical => 1,
            MemoryPressure::Normal | MemoryPressure::Elevated => {
                if hint.requires_power_of_two {
                    if hint.work_items >= (wg as usize).saturating_mul(32) {
                        4
                    } else if hint.work_items >= (wg as usize).saturating_mul(8) {
                        2
                    } else {
                        1
                    }
                } else if large_per_unit {
                    4
                } else if hint.work_items >= (wg as usize).saturating_mul(8) {
                    2
                } else {
                    1
                }
            }
        };

        KernelSpecialization {
            workgroup_size: WorkgroupSize::new_1d(wg),
            elements_per_thread,
            fusion_policy,
            shared_mem_budget_bytes,
        }
    }

    /// Build a zero-allocation ladder of up to 4 distinct candidate specializations.
    ///
    /// Candidate `0` is always the static [`Self::plan`] baseline so cold launches
    /// start from an already topology- and pressure-appropriate geometry.
    #[must_use]
    pub fn candidate_ladder(
        profile: Option<&DeviceProfile>,
        memory: Option<&dyn MemoryRegulator>,
        hint: KernelShapeHint,
    ) -> ([KernelSpecialization; MAX_CANDIDATES], usize) {
        let baseline = Self::plan(profile, memory, hint);
        let (warp, max_threads, _shared_limit, _cu) = topology_constraints(profile);
        let mut out = [baseline; MAX_CANDIDATES];
        let mut len = 1usize;

        let mut push_unique = |cand: KernelSpecialization| {
            if len >= MAX_CANDIDATES {
                return;
            }
            if !out[..len].contains(&cand) {
                out[len] = cand;
                len += 1;
            }
        };

        // Candidate 2: alternate unroll factor with the same workgroup size.
        let alt_ept = if baseline.elements_per_thread == 2 {
            4
        } else {
            2
        };
        push_unique(KernelSpecialization {
            elements_per_thread: alt_ept,
            ..baseline
        });

        // Candidate 3: narrower workgroup (often helps latency-sensitive / low-occupancy shapes).
        let narrow_raw = (baseline.workgroup_size.x / 2).max(warp.max(1));
        let narrow_wg =
            normalize_workgroup_x(narrow_raw, warp, max_threads, hint.requires_power_of_two);
        push_unique(KernelSpecialization {
            workgroup_size: WorkgroupSize::new_1d(narrow_wg),
            ..baseline
        });

        // Candidate 4: wider workgroup (up to 512 / device limit / shared-memory budget).
        let mut wide_raw = baseline
            .workgroup_size
            .x
            .saturating_mul(2)
            .min(512)
            .min(max_threads);
        if let Some(max_by_smem) = baseline
            .shared_mem_budget_bytes
            .checked_div(hint.shared_bytes_per_thread)
            && max_by_smem > 0
        {
            wide_raw = wide_raw.min(max_by_smem);
        }
        let wide_wg =
            normalize_workgroup_x(wide_raw, warp, max_threads, hint.requires_power_of_two);
        push_unique(KernelSpecialization {
            workgroup_size: WorkgroupSize::new_1d(wide_wg),
            elements_per_thread: if baseline.elements_per_thread == 4 {
                1
            } else {
                baseline.elements_per_thread
            },
            ..baseline
        });

        (out, len)
    }
}

fn current_pressure(
    profile: Option<&DeviceProfile>,
    memory: Option<&dyn MemoryRegulator>,
) -> MemoryPressure {
    match (profile, memory) {
        (Some(prof), Some(reg)) => reg.domain_pressure(prof.memory.locality.memory_domain),
        _ => MemoryPressure::Normal,
    }
}

fn domain_raw(profile: Option<&DeviceProfile>) -> u64 {
    profile.map_or(MemoryDomainId::HOST_UNIFIED.raw(), |p| {
        p.memory.locality.memory_domain.raw()
    })
}

fn topology_constraints(profile: Option<&DeviceProfile>) -> (u32, u32, u32, Option<u32>) {
    let default_shared = 16 * 1024_u32;
    let Some(prof) = profile else {
        return (32, 256, default_shared, None);
    };
    let limit_threads = prof.limits.map_or(256, |l| {
        l.max_compute_invocations_per_workgroup
            .min(l.max_compute_workgroup_size_x)
            .clamp(1, MAX_WORKGROUP_INVOCATIONS)
    });
    let limit_shared = prof.limits.map_or(default_shared, |l| {
        l.max_compute_workgroup_storage_size.max(512)
    });
    match prof.topology.as_ref() {
        Some(AcceleratorTopology::Gpu(gpu)) => {
            let warp = gpu.warp_width().map_or(32, core::num::NonZeroU32::get);
            let max_t = gpu
                .max_threads_per_unit()
                .map_or(limit_threads, core::num::NonZeroU32::get)
                .min(limit_threads)
                .max(1);
            let smem = gpu
                .shared_mem_per_unit_bytes()
                .and_then(|b| u32::try_from(b.get()).ok())
                .map_or(limit_shared, |b| b.min(limit_shared));
            let cu = gpu.compute_units().map(core::num::NonZeroU32::get);
            (warp, max_t, smem, cu)
        }
        Some(AcceleratorTopology::Npu(npu)) => {
            let sram = npu
                .on_chip_sram_bytes()
                .and_then(|b| u32::try_from(b.get()).ok())
                .map_or(limit_shared, |b| b.min(limit_shared));
            let cores = npu.compute_cores().map(core::num::NonZeroU32::get);
            (32, limit_threads.min(256), sram, cores)
        }
        Some(AcceleratorTopology::Custom(custom)) => {
            let sram = custom
                .on_chip_sram_bytes()
                .and_then(|b| u32::try_from(b.get()).ok())
                .map_or(limit_shared, |b| b.min(limit_shared));
            let cu = custom.compute_units().map(core::num::NonZeroU32::get);
            (32, limit_threads.min(256), sram, cu)
        }
        Some(AcceleratorTopology::Tpu(tpu)) => {
            let cores = (tpu.core_count() > 0).then_some(tpu.core_count());
            (
                64,
                limit_threads.min(512),
                limit_shared.min(64 * 1024),
                cores,
            )
        }
        Some(_) | None => (32, limit_threads, limit_shared, None),
    }
}

fn normalize_workgroup_x(raw: u32, warp: u32, max_threads: u32, power_of_two: bool) -> u32 {
    let cap = max_threads.clamp(1, MAX_WORKGROUP_INVOCATIONS);
    let clamped = raw.clamp(1, cap);
    if power_of_two {
        let mut p = if clamped.is_power_of_two() {
            clamped
        } else {
            1_u32 << clamped.ilog2()
        };
        if p == 0 {
            p = 1;
        }
        while p > cap {
            p /= 2;
        }
        return p.max(1);
    }
    let align = warp.max(1).min(cap);
    let aligned = (clamped / align).max(1).saturating_mul(align);
    aligned.min(cap).max(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TunerKey {
    kernel_sig: u64,
    domain_id: u64,
    size_bucket: u8,
    pressure: u8,
}

impl TunerKey {
    fn from_context(
        kernel_sig: u64,
        profile: Option<&DeviceProfile>,
        memory: Option<&dyn MemoryRegulator>,
        work_items: usize,
    ) -> Self {
        let pressure = current_pressure(profile, memory);
        let size_bucket = (work_items.max(1).ilog2() / 2) as u8;
        Self {
            kernel_sig,
            domain_id: domain_raw(profile),
            size_bucket,
            pressure: pressure as u8,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CandidateStats {
    ewma_items_per_sec: f64,
    samples: u64,
    consecutive_failures: u32,
}

impl CandidateStats {
    fn score(self) -> f64 {
        let penalty = 1.0 / f64::from(1_u32 << self.consecutive_failures.min(4));
        if self.samples == 0 || !self.ewma_items_per_sec.is_finite() {
            0.0
        } else {
            self.ewma_items_per_sec * penalty
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "heuristic EWMA throughput scores use f64 approximation"
    )]
    fn record(&mut self, items: usize, elapsed_nanos: u64, failed: bool) {
        if failed {
            self.consecutive_failures = self.consecutive_failures.saturating_add(1);
            return;
        }
        self.consecutive_failures = 0;
        if items == 0 || elapsed_nanos == 0 {
            return;
        }
        let throughput = (items as f64) * 1_000_000_000.0 / (elapsed_nanos as f64);
        if self.samples == 0 {
            self.ewma_items_per_sec = throughput;
        } else {
            self.ewma_items_per_sec =
                EWMA_ALPHA * throughput + (1.0 - EWMA_ALPHA) * self.ewma_items_per_sec;
        }
        self.samples = self.samples.saturating_add(1);
    }
}

#[derive(Debug)]
struct TunerEntry {
    candidates: [KernelSpecialization; MAX_CANDIDATES],
    candidate_count: usize,
    stats: [CandidateStats; MAX_CANDIDATES],
    last_selected: usize,
}

/// Telemetry snapshot for [`AdaptiveKernelTuner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveTunerStats {
    /// Current number of cached specialization entries.
    pub entries: usize,
    /// Configured maximum entry capacity.
    pub max_entries: usize,
    /// Total specialization selections served.
    pub selections: u64,
    /// Total runtime telemetry observations recorded.
    pub observations: u64,
    /// Number of times the best candidate changed after observing telemetry.
    pub re_specializations: u64,
    /// Number of oldest entries evicted due to capacity bounds.
    pub evictions: u64,
}

/// Lock-sharded, bounded closed-loop runtime kernel autotuner backed by
/// `moirai_sync::sync::ConcurrentHashMap`.
///
/// Explores device-tailored candidates from [`AdaptiveKernelPlanner::candidate_ladder`],
/// converges to the fastest non-failing variant using EWMA throughput and failure
/// cooldown, and forwards telemetry samples straight into Moirai's
/// [`DispatchRegulator`] when attached.
#[derive(Clone, Debug)]
pub struct AdaptiveKernelTuner {
    entries: Arc<moirai_sync::sync::ConcurrentHashMap<TunerKey, Arc<Mutex<TunerEntry>>>>,
    order: Arc<Mutex<VecDeque<TunerKey>>>,
    max_entries: usize,
    entry_count: Arc<AtomicUsize>,
    selections: Arc<AtomicU64>,
    observations: Arc<AtomicU64>,
    re_specializations: Arc<AtomicU64>,
    evictions: Arc<AtomicU64>,
}

impl Default for AdaptiveKernelTuner {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveKernelTuner {
    /// Create a tuner bounded to [`DEFAULT_TUNER_CAPACITY`] entries.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_TUNER_CAPACITY)
    }

    /// Create a tuner bounded to at least `1` entry.
    #[must_use]
    pub fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: Arc::new(moirai_sync::sync::ConcurrentHashMap::new()),
            order: Arc::new(Mutex::new(VecDeque::with_capacity(cap.min(512)))),
            max_entries: cap,
            entry_count: Arc::new(AtomicUsize::new(0)),
            selections: Arc::new(AtomicU64::new(0)),
            observations: Arc::new(AtomicU64::new(0)),
            re_specializations: Arc::new(AtomicU64::new(0)),
            evictions: Arc::new(AtomicU64::new(0)),
        }
    }

    fn get_or_insert_entry(
        &self,
        key: TunerKey,
        profile: Option<&DeviceProfile>,
        memory: Option<&dyn MemoryRegulator>,
        hint: KernelShapeHint,
    ) -> Arc<Mutex<TunerEntry>> {
        if let Ok(Some(existing)) = self.entries.get(&key) {
            return existing;
        }
        let (candidates, candidate_count) =
            AdaptiveKernelPlanner::candidate_ladder(profile, memory, hint);
        let new_entry = Arc::new(Mutex::new(TunerEntry {
            candidates,
            candidate_count,
            stats: [CandidateStats::default(); MAX_CANDIDATES],
            last_selected: 0,
        }));
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Ok(Some(existing)) = self.entries.get(&key) {
            return existing;
        }
        while order.len() >= self.max_entries {
            if let Some(oldest) = order.pop_front() {
                if let Ok(Some(_)) = self.entries.remove(&oldest) {
                    self.entry_count.fetch_sub(1, Ordering::Relaxed);
                }
                self.evictions.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
        if let Ok(None) = self.entries.insert(key, Arc::clone(&new_entry)) {
            order.push_back(key);
            self.entry_count.fetch_add(1, Ordering::Relaxed);
        }
        new_entry
    }

    /// Select `(candidate_index, specialization)` for `(kernel_sig, device, pressure, size_bucket)`.
    ///
    /// Cycles through untried candidates once each before exploiting the highest
    /// cooldown-adjusted EWMA throughput candidate.
    #[must_use]
    pub fn select(
        &self,
        kernel_sig: u64,
        profile: Option<&DeviceProfile>,
        memory: Option<&dyn MemoryRegulator>,
        hint: KernelShapeHint,
    ) -> (usize, KernelSpecialization) {
        self.selections.fetch_add(1, Ordering::Relaxed);
        let key = TunerKey::from_context(kernel_sig, profile, memory, hint.work_items);
        let entry_arc = self.get_or_insert_entry(key, profile, memory, hint);
        let mut entry = entry_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        // Explore each untried, non-failing candidate once before exploiting.
        let chosen = if let Some(idx) = (0..entry.candidate_count)
            .find(|&i| entry.stats[i].samples == 0 && entry.stats[i].consecutive_failures == 0)
        {
            idx
        } else {
            let mut best_idx = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for i in 0..entry.candidate_count {
                let s = entry.stats[i].score();
                if s > best_score {
                    best_score = s;
                    best_idx = i;
                }
            }
            best_idx
        };

        if chosen != entry.last_selected {
            self.re_specializations.fetch_add(1, Ordering::Relaxed);
            entry.last_selected = chosen;
        }
        (chosen, entry.candidates[chosen])
    }

    /// Record runtime timing/failure feedback for `candidate_idx` and optionally
    /// forward a [`DispatchTelemetry`] sample into Moirai's [`DispatchRegulator`].
    #[expect(
        clippy::too_many_arguments,
        reason = "closed-loop feedback requires key, context, candidate index, outcome, and optional regulator"
    )]
    pub fn record_outcome(
        &self,
        kernel_sig: u64,
        profile: Option<&DeviceProfile>,
        memory: Option<&dyn MemoryRegulator>,
        hint: KernelShapeHint,
        candidate_idx: usize,
        elapsed_nanos: u64,
        failed: bool,
        dispatch_regulator: Option<(&dyn DispatchRegulator, usize)>,
    ) {
        self.observations.fetch_add(1, Ordering::Relaxed);
        let key = TunerKey::from_context(kernel_sig, profile, memory, hint.work_items);
        let entry_arc = self.get_or_insert_entry(key, profile, memory, hint);
        {
            let mut entry = entry_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if candidate_idx < entry.candidate_count {
                entry.stats[candidate_idx].record(hint.work_items, elapsed_nanos, failed);
            }
        }
        if let Some((regulator, device_index)) = dispatch_regulator {
            regulator.record_telemetry(DispatchTelemetry {
                device_index,
                kind: hint.workload_kind,
                items_processed: hint.work_items,
                elapsed_nanos,
                failed,
            });
        }
    }

    /// Remove all cached tuning entries.
    pub fn clear(&self) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in order.drain(..) {
            let _ = self.entries.remove(&key);
        }
        self.entry_count.store(0, Ordering::Relaxed);
    }

    /// Return current occupancy and telemetry counters.
    #[must_use]
    pub fn stats(&self) -> AdaptiveTunerStats {
        AdaptiveTunerStats {
            entries: self.entry_count.load(Ordering::Relaxed),
            max_entries: self.max_entries,
            selections: self.selections.load(Ordering::Relaxed),
            observations: self.observations.load(Ordering::Relaxed),
            re_specializations: self.re_specializations.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}
