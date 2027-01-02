//! Dispatch and memory regulation seams for **Moirai** and **Mnemosyne**.
//!
//! These traits define clean, object-safe boundaries so higher-level stack
//! members can regulate heterogeneous execution without coupling
//! `hephaestus-core` directly to mutable scheduler or allocator internals:
//!
//! - [`MemoryRegulator`](crate::MemoryRegulator) (Mnemosyne seam): domain-scoped byte accounting,
//!   budget-only tier rejection, pressure signaling, and staging placement
//!   recommendations.
//! - [`DispatchRegulator`](crate::DispatchRegulator) (Moirai seam): capability filtering, launch-overhead
//!   gating, pressure-aware throttling, EWMA throughput adaptation, and failure
//!   cooldown.
//! - [`DispatchExecutor`](crate::DispatchExecutor) (Moirai seam): fan-out execution surface so callers
//!   can plug in Moirai's NUMA-aware executor instead of spawning ad-hoc OS
//!   threads.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::domain::accelerator_profile::{
    DeviceProfile, MemoryDomainId, PrecisionSet, TransferPlan, WorkloadKind,
};
use crate::domain::error::{HephaestusError, Result};
use crate::domain::system::{DeviceWorkSlice, partition_work};

/// Memory-pressure level reported for a physical [`MemoryDomainId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPressure {
    /// Utilization is comfortably below the soft limit.
    Normal,
    /// Utilization is approaching the soft limit (`>= 70%` of soft).
    Elevated,
    /// Utilization has reached or exceeded the soft limit (below hard).
    High,
    /// Utilization has reached or exceeded the hard limit.
    Critical,
}

/// Admission limits for one physical [`MemoryDomainId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryDomainPolicy {
    /// Soft threshold where pressure transitions to [`MemoryPressure::High`].
    pub soft_limit_bytes: u64,
    /// Hard ceiling where new reservations are rejected.
    pub hard_limit_bytes: u64,
}

impl MemoryDomainPolicy {
    /// Unbounded policy used when capacity is unreported.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            soft_limit_bytes: u64::MAX,
            hard_limit_bytes: u64::MAX,
        }
    }

    /// Derive a policy as integer percentages of `total_bytes`.
    ///
    /// Percentages are clamped to `0..=100` and `soft_limit_bytes` is clamped
    /// to at most `hard_limit_bytes`.
    #[must_use]
    pub const fn from_capacity_fraction(
        total_bytes: u64,
        soft_percent: u8,
        hard_percent: u8,
    ) -> Self {
        let soft_pct = if soft_percent > 100 {
            100
        } else {
            soft_percent
        };
        let hard_pct = if hard_percent > 100 {
            100
        } else {
            hard_percent
        };
        let hard_limit_bytes = ((total_bytes as u128) * (hard_pct as u128) / 100) as u64;
        let raw_soft = ((total_bytes as u128) * (soft_pct as u128) / 100) as u64;
        let soft_limit_bytes = if raw_soft > hard_limit_bytes {
            hard_limit_bytes
        } else {
            raw_soft
        };
        Self {
            soft_limit_bytes,
            hard_limit_bytes,
        }
    }
}

/// RAII byte reservation held against a [`MemoryDomainId`].
///
/// Dropping or calling [`Self::release`] atomically returns the reserved bytes
/// back to the regulating domain.
#[derive(Debug)]
pub struct MemoryReservation {
    domain: MemoryDomainId,
    bytes: u64,
    counter: Option<Arc<AtomicU64>>,
    released: bool,
}

impl MemoryReservation {
    /// Construct a reservation backed by an atomic domain counter.
    #[must_use]
    pub fn tracked(domain: MemoryDomainId, bytes: u64, counter: Arc<AtomicU64>) -> Self {
        Self {
            domain,
            bytes,
            counter: Some(counter),
            released: false,
        }
    }

    /// Construct a zero-tracking reservation for custom external regulators.
    #[must_use]
    pub const fn untracked(domain: MemoryDomainId, bytes: u64) -> Self {
        Self {
            domain,
            bytes,
            counter: None,
            released: false,
        }
    }

    /// Domain owning this reservation.
    #[must_use]
    pub const fn domain(&self) -> MemoryDomainId {
        self.domain
    }

    /// Reserved byte count.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Explicitly release the reserved bytes back to the domain.
    pub fn release(mut self) {
        self.release_inner();
    }

    fn release_inner(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        if let Some(counter) = &self.counter {
            let bytes = self.bytes;
            let _ = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                Some(current.saturating_sub(bytes))
            });
        }
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// Memory-regulation contract implemented by Mnemosyne or
/// [`SystemMemoryRegulator`].
pub trait MemoryRegulator: Send + Sync {
    /// Register or tighten the admission policy for `domain`.
    fn register_domain(&self, domain: MemoryDomainId, policy: MemoryDomainPolicy);

    /// Reserve `bytes` in `domain` for `tier`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] for non-host-allocatable
    /// tiers (`Registers`, `SharedMem`) or [`HephaestusError::AllocationFailed`]
    /// when admitting `bytes` would exceed the domain's hard limit.
    fn admit_allocation(
        &self,
        domain: MemoryDomainId,
        tier: themis::MemoryTier,
        bytes: u64,
    ) -> Result<MemoryReservation>;

    /// Return currently reserved bytes tracked for `domain`.
    fn reserved_bytes(&self, domain: MemoryDomainId) -> u64;

    /// Return the current pressure tier for `domain`.
    fn domain_pressure(&self, domain: MemoryDomainId) -> MemoryPressure;

    /// Recommend a `themis::PlacementHint` for staging transfers from `src` to `dst`.
    fn recommended_staging_hint(
        &self,
        src: &DeviceProfile,
        dst: &DeviceProfile,
    ) -> themis::PlacementHint {
        let plan = TransferPlan::between(src, dst);
        if matches!(plan.preferred_staging_tier, themis::MemoryTier::Dram)
            && let Some(node) = plan.staging_numa_node
        {
            return themis::PlacementHint::Numa(node);
        }
        themis::PlacementHint::Tier(plan.preferred_staging_tier)
    }
}

#[derive(Debug)]
struct DomainState {
    policy: MemoryDomainPolicy,
    reserved: Arc<AtomicU64>,
}

/// Default lock-minimized [`MemoryRegulator`] implementation tracking shared
/// and discrete memory domains in process memory.
#[derive(Debug, Default)]
pub struct SystemMemoryRegulator {
    domains: RwLock<BTreeMap<MemoryDomainId, DomainState>>,
}

impl SystemMemoryRegulator {
    /// Create an empty regulator with no pre-registered domains.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a regulator populated from discovered device profiles.
    ///
    /// Domains with known capacity are bounded at 75% soft / 90% hard; when
    /// multiple unified devices share a domain, the strictest known capacity is
    /// retained. Domains without reported capacity default to
    /// [`MemoryDomainPolicy::unlimited`].
    #[must_use]
    pub fn from_profiles(profiles: &[DeviceProfile]) -> Self {
        let regulator = Self::new();
        let mut capacities: BTreeMap<MemoryDomainId, Option<u64>> = BTreeMap::new();
        for profile in profiles {
            let domain = profile.memory.locality.memory_domain;
            let entry = capacities.entry(domain).or_insert(None);
            if let Some(total) = profile.memory.total_bytes {
                *entry = Some(entry.map_or(total, |prev| prev.min(total)));
            }
        }
        for (domain, total) in capacities {
            let policy = total.map_or_else(MemoryDomainPolicy::unlimited, |bytes| {
                MemoryDomainPolicy::from_capacity_fraction(bytes, 75, 90)
            });
            regulator.register_domain(domain, policy);
        }
        regulator
    }

    fn read_domains(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, BTreeMap<MemoryDomainId, DomainState>> {
        self.domains
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_domains(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, BTreeMap<MemoryDomainId, DomainState>> {
        self.domains
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl MemoryRegulator for SystemMemoryRegulator {
    fn register_domain(&self, domain: MemoryDomainId, policy: MemoryDomainPolicy) {
        let mut map = self.write_domains();
        match map.get_mut(&domain) {
            Some(state) => {
                state.policy = policy;
            }
            None => {
                map.insert(
                    domain,
                    DomainState {
                        policy,
                        reserved: Arc::new(AtomicU64::new(0)),
                    },
                );
            }
        }
    }

    fn admit_allocation(
        &self,
        domain: MemoryDomainId,
        tier: themis::MemoryTier,
        bytes: u64,
    ) -> Result<MemoryReservation> {
        if !tier.is_host_allocatable() {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "memory tier {tier:?} is budgeted-only and cannot be host-allocated"
                ),
            });
        }
        let (policy, counter) = {
            let existing = self
                .read_domains()
                .get(&domain)
                .map(|state| (state.policy, Arc::clone(&state.reserved)));
            if let Some(pair) = existing {
                pair
            } else {
                let mut map = self.write_domains();
                let state = map.entry(domain).or_insert_with(|| DomainState {
                    policy: MemoryDomainPolicy::unlimited(),
                    reserved: Arc::new(AtomicU64::new(0)),
                });
                (state.policy, Arc::clone(&state.reserved))
            }
        };

        if bytes == 0 {
            return Ok(MemoryReservation::tracked(domain, 0, counter));
        }

        let update = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            let next = current.checked_add(bytes)?;
            (next <= policy.hard_limit_bytes).then_some(next)
        });
        if update.is_err() {
            let current = counter.load(Ordering::Acquire);
            return Err(HephaestusError::AllocationFailed {
                message: format!(
                    "memory domain 0x{:016x} denied {bytes} bytes (reserved {current}, hard limit {})",
                    domain.raw(),
                    policy.hard_limit_bytes
                ),
            });
        }
        Ok(MemoryReservation::tracked(domain, bytes, counter))
    }

    fn reserved_bytes(&self, domain: MemoryDomainId) -> u64 {
        self.read_domains()
            .get(&domain)
            .map_or(0, |state| state.reserved.load(Ordering::Acquire))
    }

    fn domain_pressure(&self, domain: MemoryDomainId) -> MemoryPressure {
        let Some((policy, reserved)) = self
            .read_domains()
            .get(&domain)
            .map(|state| (state.policy, state.reserved.load(Ordering::Acquire)))
        else {
            return MemoryPressure::Normal;
        };
        if reserved >= policy.hard_limit_bytes {
            return MemoryPressure::Critical;
        }
        if reserved >= policy.soft_limit_bytes {
            return MemoryPressure::High;
        }
        let elevated_threshold = ((policy.soft_limit_bytes as u128) * 70 / 100) as u64;
        if reserved > 0 && reserved >= elevated_threshold {
            MemoryPressure::Elevated
        } else {
            MemoryPressure::Normal
        }
    }
}

/// Description of a dispatchable workload consumed by [`DispatchRegulator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadSpec {
    /// Workload category.
    pub kind: WorkloadKind,
    /// Required numeric precision flags.
    pub required_precision: PrecisionSet,
    /// Total logical item count to partition.
    pub total_items: usize,
    /// Work-item alignment boundary when partitioning.
    pub alignment: usize,
    /// Estimated memory footprint per item in bytes (for admission control).
    pub estimated_bytes_per_item: usize,
    /// Whether the workload requires dynamic runtime shapes.
    pub requires_dynamic_shapes: bool,
    /// Whether launch latency takes priority over peak batch throughput.
    pub latency_sensitive: bool,
    /// Whether energy-efficient accelerators should be preferred.
    pub prefer_low_power: bool,
}

impl WorkloadSpec {
    /// Construct a standard general-purpose workload specification.
    #[must_use]
    pub const fn new(
        kind: WorkloadKind,
        required_precision: PrecisionSet,
        total_items: usize,
    ) -> Self {
        Self {
            kind,
            required_precision,
            total_items,
            alignment: 1,
            estimated_bytes_per_item: 0,
            requires_dynamic_shapes: true,
            latency_sensitive: false,
            prefer_low_power: false,
        }
    }

    /// Set the partitioning alignment boundary.
    #[must_use]
    pub const fn with_alignment(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }

    /// Set estimated memory bytes per item for memory admission control.
    #[must_use]
    pub const fn with_bytes_per_item(mut self, bytes: usize) -> Self {
        self.estimated_bytes_per_item = bytes;
        self
    }

    /// Indicate whether dynamic tensor shapes are required.
    #[must_use]
    pub const fn with_dynamic_shapes(mut self, required: bool) -> Self {
        self.requires_dynamic_shapes = required;
        self
    }

    /// Prioritize low-latency dispatch over maximum throughput.
    #[must_use]
    pub const fn with_latency_sensitive(mut self, sensitive: bool) -> Self {
        self.latency_sensitive = sensitive;
        self
    }

    /// Prefer energy-efficient accelerators (NPU, iGPU, DSP).
    #[must_use]
    pub const fn with_low_power(mut self, low_power: bool) -> Self {
        self.prefer_low_power = low_power;
        self
    }
}

/// Runtime feedback sample recorded after executing a device shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchTelemetry {
    /// Device index in the active pool.
    pub device_index: usize,
    /// Workload category executed.
    pub kind: WorkloadKind,
    /// Number of logical items completed.
    pub items_processed: usize,
    /// Wall-clock duration in nanoseconds.
    pub elapsed_nanos: u64,
    /// Whether the shard execution failed.
    pub failed: bool,
}

/// Dispatch-regulation contract implemented by Moirai or
/// [`AdaptiveDispatchRegulator`].
pub trait DispatchRegulator: Send + Sync {
    /// Partition `spec.total_items` across eligible devices taking capabilities,
    /// memory pressure, and runtime telemetry into account.
    fn plan_dispatch(
        &self,
        devices: &[DeviceProfile],
        base_weights: &[u64],
        memory: &dyn MemoryRegulator,
        spec: &WorkloadSpec,
    ) -> Vec<DeviceWorkSlice>;

    /// Incorporate an execution telemetry sample for adaptive re-weighting.
    fn record_telemetry(&self, sample: DispatchTelemetry);

    /// Recommended maximum concurrent in-flight dispatches for a device.
    fn max_in_flight(&self, device_index: usize, profile: &DeviceProfile) -> usize;
}

#[derive(Debug, Clone, Copy, Default)]
struct TelemetryState {
    ewma_items_per_sec: f64,
    samples: u64,
    consecutive_failures: u32,
}

/// Adaptive dispatch regulator combining static capability filtering,
/// memory-pressure shedding, launch-overhead gating, and EWMA throughput
/// feedback.
#[derive(Debug, Default)]
pub struct AdaptiveDispatchRegulator {
    telemetry: RwLock<BTreeMap<(usize, u8), TelemetryState>>,
}

impl AdaptiveDispatchRegulator {
    /// Create a fresh regulator with no prior telemetry history.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the combined EWMA throughput and failure-cooldown multiplier
    /// for `(device_index, kind)` so external routers (such as
    /// `HeterogeneousRouter`) share live telemetry state without duplication.
    ///
    /// Returns `1.0` when no telemetry exists for the pair. Failure cooldown
    /// halves the multiplier per consecutive failure down to `1 / 16`.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "heuristic EWMA scheduling multipliers use f64 approximation"
    )]
    pub fn effective_weight_multiplier(&self, device_index: usize, kind: WorkloadKind) -> f64 {
        let kind_code = kind.code();
        let guard = self.read_telemetry();
        let Some(state) = guard.get(&(device_index, kind_code)) else {
            return 1.0;
        };
        let failure_shift = state.consecutive_failures.min(4);
        let penalty = 1.0 / f64::from(1_u32 << failure_shift);
        if state.samples == 0
            || !state.ewma_items_per_sec.is_finite()
            || state.ewma_items_per_sec <= 0.0
        {
            return penalty;
        }
        let mut sum = 0.0_f64;
        let mut count = 0_u64;
        for (&(_, entry_kind), entry) in guard.iter() {
            if entry_kind == kind_code
                && entry.samples > 0
                && entry.ewma_items_per_sec.is_finite()
                && entry.ewma_items_per_sec > 0.0
            {
                sum += entry.ewma_items_per_sec;
                count += 1;
            }
        }
        if count == 0 || sum <= 0.0 {
            return penalty;
        }
        let mean = sum / (count as f64);
        let ratio = (state.ewma_items_per_sec / mean).clamp(0.25, 4.0);
        (0.5 + 0.5 * ratio) * penalty
    }

    fn read_telemetry(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, BTreeMap<(usize, u8), TelemetryState>> {
        self.telemetry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn write_telemetry(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, BTreeMap<(usize, u8), TelemetryState>> {
        self.telemetry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn is_capable(profile: &DeviceProfile, spec: &WorkloadSpec) -> bool {
    profile
        .dispatch
        .supported_precisions
        .contains_all(spec.required_precision)
        && profile.dispatch.supported_workloads.contains(spec.kind)
        && (!spec.requires_dynamic_shapes || profile.dispatch.supports_dynamic_shapes)
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "heuristic EWMA scheduling weights are intentionally approximate positive integers"
)]
fn scale_weight(base: u64, factor: f64) -> u64 {
    if !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    ((base as f64) * factor).round().max(1.0) as u64
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "heuristic EWMA scheduling weights are intentionally approximate positive integers"
)]
fn blend_ewma_weight(base: u64, ewma: f64, norm_rate: f64, factor: f64) -> u64 {
    if !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    let measured_base = ewma * norm_rate;
    let blended_base = 0.5 * (base as f64) + 0.5 * measured_base;
    let scaled = (blended_base * factor).round();
    if !scaled.is_finite() || scaled <= 0.0 {
        return 1;
    }
    scaled.clamp(1.0, (u64::MAX / 2) as f64) as u64
}

impl DispatchRegulator for AdaptiveDispatchRegulator {
    fn plan_dispatch(
        &self,
        devices: &[DeviceProfile],
        base_weights: &[u64],
        memory: &dyn MemoryRegulator,
        spec: &WorkloadSpec,
    ) -> Vec<DeviceWorkSlice> {
        if spec.total_items == 0 || devices.is_empty() {
            return Vec::new();
        }
        let count = devices.len().min(base_weights.len());
        let capable: Vec<usize> = (0..count)
            .filter(|&i| base_weights[i] > 0 && is_capable(&devices[i], spec))
            .collect();
        if capable.is_empty() {
            return Vec::new();
        }

        // Launch-overhead gating: avoid dispatching tiny workloads onto
        // high-overhead accelerators when a lower-overhead non-Critical device exists.
        let meets_min_work =
            |idx: usize| spec.total_items >= devices[idx].dispatch.min_efficient_work_items;
        let non_critical: Vec<usize> = capable
            .iter()
            .copied()
            .filter(|&i| {
                memory.domain_pressure(devices[i].memory.locality.memory_domain)
                    != MemoryPressure::Critical
            })
            .collect();
        let has_efficient = non_critical.iter().any(|&i| meets_min_work(i));
        let participating: Vec<usize> = non_critical
            .iter()
            .copied()
            .filter(|&i| !has_efficient || meets_min_work(i))
            .collect();
        let min_overhead = participating
            .iter()
            .map(|&i| devices[i].dispatch.launch_overhead)
            .min();

        let telemetry_guard = self.read_telemetry();
        let kind_code = spec.kind.code();

        // Compute a dimensionless normalization factor across participating
        // devices so measured items/sec shares the same scale as `base_weights`.
        let mut sum_base = 0.0_f64;
        let mut sum_ewma = 0.0_f64;
        for &idx in &participating {
            if let Some(state) = telemetry_guard.get(&(idx, kind_code))
                && state.samples > 0
                && state.ewma_items_per_sec.is_finite()
                && state.ewma_items_per_sec > 0.0
            {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "EWMA normalization sums heuristic positive integer weights"
                )]
                let base_f64 = base_weights[idx] as f64;
                sum_base += base_f64;
                sum_ewma += state.ewma_items_per_sec;
            }
        }
        let norm_rate = if sum_ewma > 0.0 {
            sum_base / sum_ewma
        } else {
            0.0
        };

        let mut weights = vec![0_u64; devices.len()];
        let mut any_nonzero = false;

        for &idx in &participating {
            let profile = &devices[idx];
            let mut factor = match memory.domain_pressure(profile.memory.locality.memory_domain) {
                MemoryPressure::Normal => 1.0,
                MemoryPressure::Elevated => 0.75,
                MemoryPressure::High => 0.35,
                MemoryPressure::Critical => 0.0,
            };
            if factor == 0.0 {
                continue;
            }

            if spec.latency_sensitive
                && let Some(best) = min_overhead
                && profile.dispatch.launch_overhead > best
            {
                if !has_efficient {
                    continue;
                }
                let overhead_delta =
                    (profile.dispatch.launch_overhead as u8).saturating_sub(best as u8);
                factor /= 1.0 + f64::from(overhead_delta);
            }

            if spec.prefer_low_power {
                if profile.info.kind.is_low_power_accelerator() {
                    factor *= 2.0;
                } else if matches!(
                    profile.info.kind,
                    crate::domain::system::DeviceKind::DiscreteGpu
                ) {
                    factor *= 0.5;
                }
            }
            if !spec.required_precision.is_empty()
                && profile
                    .dispatch
                    .preferred_precisions
                    .contains_all(spec.required_precision)
            {
                factor *= 1.25;
            }

            let mut weight = if let Some(state) = telemetry_guard.get(&(idx, kind_code)) {
                let failure_shift = state.consecutive_failures.min(4);
                let penalty = 1.0 / f64::from(1_u32 << failure_shift);
                if state.samples > 0
                    && state.ewma_items_per_sec.is_finite()
                    && state.ewma_items_per_sec > 0.0
                    && norm_rate > 0.0
                {
                    blend_ewma_weight(
                        base_weights[idx],
                        state.ewma_items_per_sec,
                        norm_rate,
                        factor * penalty,
                    )
                } else {
                    scale_weight(base_weights[idx], factor * penalty)
                }
            } else {
                scale_weight(base_weights[idx], factor)
            };

            if weight == 0 {
                weight = 1;
            }
            weights[idx] = weight;
            any_nonzero = true;
        }
        drop(telemetry_guard);

        // If every capable device was filtered out due to Critical memory
        // pressure or latency gating, fall back minimally to the lowest-overhead
        // capable device so work still makes progress.
        if !any_nonzero {
            let fallback = capable.iter().copied().min_by_key(|&i| {
                (
                    memory.domain_pressure(devices[i].memory.locality.memory_domain),
                    devices[i].dispatch.launch_overhead,
                )
            });
            if let Some(idx) = fallback {
                weights[idx] = 1;
            }
        }

        partition_work(spec.total_items, &weights, spec.alignment.max(1))
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "EWMA throughput uses f64 approximation"
    )]
    fn record_telemetry(&self, sample: DispatchTelemetry) {
        let mut map = self.write_telemetry();
        let entry = map
            .entry((sample.device_index, sample.kind.code()))
            .or_default();
        if sample.failed {
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            return;
        }
        entry.consecutive_failures = 0;
        if sample.items_processed == 0 || sample.elapsed_nanos == 0 {
            return;
        }
        let throughput =
            (sample.items_processed as f64) * 1_000_000_000.0 / (sample.elapsed_nanos as f64);
        if entry.samples == 0 {
            entry.ewma_items_per_sec = throughput;
        } else {
            const ALPHA: f64 = 0.3;
            entry.ewma_items_per_sec =
                ALPHA * throughput + (1.0 - ALPHA) * entry.ewma_items_per_sec;
        }
        entry.samples = entry.samples.saturating_add(1);
    }

    fn max_in_flight(&self, _device_index: usize, profile: &DeviceProfile) -> usize {
        profile.dispatch.max_concurrent_queues.max(1) as usize
    }
}

/// Fan-out execution seam allowing **Moirai** to execute device-dispatch tasks
/// on its NUMA-pinned thread pool without spawning OS threads per dispatch.
pub trait DispatchExecutor: Send + Sync {
    /// Execute every task in `tasks` and block until all tasks complete.
    fn execute_all<'scope>(&self, tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>);

    /// Execute every task in `tasks`, returning an error if dispatch fails or
    /// a worker task panics.
    fn try_execute_all<'scope>(
        &self,
        tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>,
    ) -> crate::Result<()> {
        self.execute_all(tasks);
        Ok(())
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

/// Default [`DispatchExecutor`] using `std::thread::scope`.
///
/// Single-task batches execute inline with zero thread-spawn overhead.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScopedThreadExecutor;

impl DispatchExecutor for ScopedThreadExecutor {
    fn execute_all<'scope>(&self, tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>) {
        let _ = self.try_execute_all(tasks);
    }

    fn try_execute_all<'scope>(
        &self,
        mut tasks: Vec<Box<dyn FnOnce() + Send + 'scope>>,
    ) -> crate::Result<()> {
        match tasks.len() {
            0 => Ok(()),
            1 => {
                if let Some(task) = tasks.pop() {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(task)).map_err(
                        |payload| crate::HephaestusError::DispatchFailed {
                            message: format!(
                                "scoped shard task panicked: {}",
                                panic_payload_message(&*payload)
                            ),
                        },
                    )?;
                }
                Ok(())
            }
            _ => std::thread::scope(|scope| {
                let handles: Vec<_> = tasks.into_iter().map(|task| scope.spawn(task)).collect();
                let mut first_error = None;
                for handle in handles {
                    if let Err(payload) = handle.join()
                        && first_error.is_none()
                    {
                        first_error = Some(crate::HephaestusError::DispatchFailed {
                            message: format!(
                                "scoped shard task panicked: {}",
                                panic_payload_message(&*payload)
                            ),
                        });
                    }
                }
                match first_error {
                    Some(err) => Err(err),
                    None => Ok(()),
                }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::accelerator_profile::{DispatchProfile, MemoryProfile};
    use crate::domain::system::{DeviceInfo, DeviceKind, DeviceVendor, PciBusId};
    use std::sync::atomic::AtomicUsize;

    fn mock_profile(
        backend: &'static str,
        vendor: DeviceVendor,
        kind: DeviceKind,
        pci: Option<&str>,
        total_bytes: Option<u64>,
    ) -> DeviceProfile {
        let info = DeviceInfo {
            backend,
            name: format!("{vendor}-{kind}"),
            vendor,
            vendor_id: None,
            device_id: None,
            kind,
            pci_bus_id: pci.and_then(PciBusId::parse),
            backend_ordinal: 0,
            driver: None,
        };
        let mut memory = MemoryProfile::from_device_info(&info, None);
        memory.total_bytes = total_bytes;
        let dispatch = DispatchProfile::from_device_info(&info, None);
        DeviceProfile {
            info,
            topology: None,
            memory,
            dispatch,
            limits: None,
        }
    }

    #[test]
    fn memory_regulator_rejects_budget_tiers_and_tracks_raii_reservations() {
        let reg = SystemMemoryRegulator::new();
        let domain = MemoryDomainId::HOST_UNIFIED;
        reg.register_domain(
            domain,
            MemoryDomainPolicy::from_capacity_fraction(1000, 50, 80),
        );

        assert!(matches!(
            reg.admit_allocation(domain, themis::MemoryTier::Registers, 16),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        assert!(matches!(
            reg.admit_allocation(domain, themis::MemoryTier::SharedMem, 16),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));

        assert_eq!(reg.domain_pressure(domain), MemoryPressure::Normal);
        let r1 = reg
            .admit_allocation(domain, themis::MemoryTier::Dram, 360)
            .expect("360 bytes fits under elevated");
        assert_eq!(reg.domain_pressure(domain), MemoryPressure::Elevated);

        let r2 = reg
            .admit_allocation(domain, themis::MemoryTier::Dram, 200)
            .expect("560 bytes reaches high");
        assert_eq!(reg.domain_pressure(domain), MemoryPressure::High);

        assert!(matches!(
            reg.admit_allocation(domain, themis::MemoryTier::Dram, 300),
            Err(HephaestusError::AllocationFailed { .. })
        ));

        let r3 = reg
            .admit_allocation(domain, themis::MemoryTier::Dram, 240)
            .expect("800 bytes hits critical");
        assert_eq!(reg.domain_pressure(domain), MemoryPressure::Critical);

        drop(r3);
        drop(r2);
        drop(r1);
        assert_eq!(reg.reserved_bytes(domain), 0);
        assert_eq!(reg.domain_pressure(domain), MemoryPressure::Normal);
    }

    #[test]
    fn dispatch_regulator_filters_capabilities_overhead_pressure_and_telemetry() {
        let cpu = mock_profile(
            "host",
            DeviceVendor::HostCpu,
            DeviceKind::Cpu,
            None,
            Some(10_000),
        );
        let dgpu = mock_profile(
            "cuda",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
            Some(10_000),
        );
        let npu = mock_profile(
            "xdna",
            DeviceVendor::Amd,
            DeviceKind::Npu,
            None,
            Some(10_000),
        );
        let tpu = mock_profile(
            "pjrt",
            DeviceVendor::Google,
            DeviceKind::Tpu,
            None,
            Some(10_000),
        );
        let profiles = [cpu, dgpu, npu, tpu];
        let base_weights = [200, 1000, 450, 1500];

        let mem = SystemMemoryRegulator::from_profiles(&profiles);
        let reg = AdaptiveDispatchRegulator::new();

        // FP64 PDE excludes NPU and TPU; only CPU + dGPU are eligible.
        let pde = WorkloadSpec::new(WorkloadKind::StencilPde, PrecisionSet::F64, 16_384);
        let slices = reg.plan_dispatch(&profiles, &base_weights, &mem, &pde);
        assert!(
            slices
                .iter()
                .all(|s| s.device_index == 0 || s.device_index == 1)
        );
        assert_eq!(slices.iter().map(|s| s.range.len()).sum::<usize>(), 16_384);

        // Tiny latency-sensitive job stays on CPU.
        let tiny = WorkloadSpec::new(WorkloadKind::GeneralCompute, PrecisionSet::F32, 32)
            .with_latency_sensitive(true);
        let tiny_slices = reg.plan_dispatch(&profiles, &base_weights, &mem, &tiny);
        assert_eq!(tiny_slices.len(), 1);
        assert_eq!(tiny_slices[0].device_index, 0);

        // Quantized inference with low-power preference routes to NPU/TPU/CPU (dynamic shapes off).
        let quant = WorkloadSpec::new(WorkloadKind::QuantizedInference, PrecisionSet::I8, 32_768)
            .with_dynamic_shapes(false)
            .with_low_power(true);
        let q_slices = reg.plan_dispatch(&profiles, &base_weights, &mem, &quant);
        assert!(q_slices.iter().any(|s| s.device_index == 2));

        // Critical pressure on discrete GPU sheds work onto CPU.
        let _hold = mem
            .admit_allocation(
                profiles[1].memory.locality.memory_domain,
                themis::MemoryTier::Device,
                9000,
            )
            .expect("fill dGPU to hard limit");
        let after_pressure = reg.plan_dispatch(&profiles, &base_weights, &mem, &pde);
        assert_eq!(after_pressure.len(), 1);
        assert_eq!(after_pressure[0].device_index, 0);

        // Telemetry failure lowers weight, success restores EWMA tracking.
        reg.record_telemetry(DispatchTelemetry {
            device_index: 2,
            kind: WorkloadKind::QuantizedInference,
            items_processed: 0,
            elapsed_nanos: 0,
            failed: true,
        });
        reg.record_telemetry(DispatchTelemetry {
            device_index: 2,
            kind: WorkloadKind::QuantizedInference,
            items_processed: 1000,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
        assert_eq!(reg.max_in_flight(2, &profiles[2]), 2);
    }

    #[test]
    fn scoped_thread_executor_runs_inline_and_concurrently() {
        let exec = ScopedThreadExecutor;
        let count = AtomicUsize::new(0);
        exec.execute_all(vec![Box::new(|| {
            count.fetch_add(1, Ordering::Relaxed);
        })]);
        assert_eq!(count.load(Ordering::Relaxed), 1);

        exec.execute_all(vec![
            Box::new(|| {
                count.fetch_add(10, Ordering::Relaxed);
            }),
            Box::new(|| {
                count.fetch_add(100, Ordering::Relaxed);
            }),
        ]);
        assert_eq!(count.load(Ordering::Relaxed), 111);
    }

    #[test]
    fn memory_regulator_zero_reserved_stays_normal_with_tiny_soft_limit() {
        let reg = SystemMemoryRegulator::new();
        let domain = MemoryDomainId::HOST_UNIFIED;
        reg.register_domain(
            domain,
            MemoryDomainPolicy {
                soft_limit_bytes: 1,
                hard_limit_bytes: 10,
            },
        );
        assert_eq!(reg.domain_pressure(domain), MemoryPressure::Normal);
    }

    #[test]
    fn dispatch_regulator_normalizes_ewma_and_penalizes_latency_overhead() {
        let cpu = mock_profile(
            "host",
            DeviceVendor::HostCpu,
            DeviceKind::Cpu,
            None,
            Some(100_000),
        );
        let dgpu = mock_profile(
            "cuda",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
            Some(100_000),
        );
        let profiles = [cpu, dgpu];
        let base_weights = [1000, 1000];
        let mem = SystemMemoryRegulator::from_profiles(&profiles);
        let reg = AdaptiveDispatchRegulator::new();

        // High-throughput EWMA (200M vs 50M items/sec) should not saturate at 1M.
        reg.record_telemetry(DispatchTelemetry {
            device_index: 0,
            kind: WorkloadKind::GeneralCompute,
            items_processed: 200_000,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
        reg.record_telemetry(DispatchTelemetry {
            device_index: 1,
            kind: WorkloadKind::GeneralCompute,
            items_processed: 50_000,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
        let spec = WorkloadSpec::new(WorkloadKind::GeneralCompute, PrecisionSet::F32, 10_000);
        let slices = reg.plan_dispatch(&profiles, &base_weights, &mem, &spec);
        let cpu_len = slices
            .iter()
            .find(|s| s.device_index == 0)
            .map_or(0, |s| s.range.len());
        let gpu_len = slices
            .iter()
            .find(|s| s.device_index == 1)
            .map_or(0, |s| s.range.len());
        assert!(
            cpu_len > gpu_len,
            "faster normalized EWMA device should receive larger share ({cpu_len} vs {gpu_len})"
        );

        // Mixing one sampled device with one unsampled device must not inflate
        // the sampled device by 1000x.
        let mixed_reg = AdaptiveDispatchRegulator::new();
        mixed_reg.record_telemetry(DispatchTelemetry {
            device_index: 0,
            kind: WorkloadKind::GeneralCompute,
            items_processed: 100_000,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
        let mixed = mixed_reg.plan_dispatch(&profiles, &base_weights, &mem, &spec);
        assert_eq!(mixed.len(), 2);
        let m0 = mixed[0].range.len();
        let m1 = mixed[1].range.len();
        assert_eq!(m0, m1, "single sampled device keeps normalized base scale");

        // latency_sensitive boosts lower-overhead device even when work is efficient.
        let fresh_reg = AdaptiveDispatchRegulator::new();
        let normal = fresh_reg.plan_dispatch(&profiles, &base_weights, &mem, &spec);
        let lat = fresh_reg.plan_dispatch(
            &profiles,
            &base_weights,
            &mem,
            &spec.with_latency_sensitive(true),
        );
        let normal_cpu = normal
            .iter()
            .find(|s| s.device_index == 0)
            .map_or(0, |s| s.range.len());
        let lat_cpu = lat
            .iter()
            .find(|s| s.device_index == 0)
            .map_or(0, |s| s.range.len());
        assert!(
            lat_cpu > normal_cpu,
            "latency-sensitive dispatch should favor lower-overhead CPU ({lat_cpu} vs {normal_cpu})"
        );
    }

    #[test]
    fn adaptive_regulator_sheds_critical_low_threshold_device_to_normal_gpu() {
        let mut cpu_profile = mock_profile(
            "host",
            DeviceVendor::HostCpu,
            DeviceKind::Cpu,
            None,
            Some(100_000),
        );
        cpu_profile.dispatch.min_efficient_work_items = 1;
        cpu_profile.dispatch.launch_overhead = crate::LaunchOverhead::DirectCpu;
        let mut gpu_profile = mock_profile(
            "cuda",
            DeviceVendor::Nvidia,
            DeviceKind::DiscreteGpu,
            Some("0000:01:00.0"),
            Some(100_000),
        );
        gpu_profile.dispatch.min_efficient_work_items = 4096;
        gpu_profile.dispatch.launch_overhead = crate::LaunchOverhead::DriverQueued;

        let mem = SystemMemoryRegulator::new();
        mem.register_domain(
            cpu_profile.memory.locality.memory_domain,
            MemoryDomainPolicy {
                soft_limit_bytes: 100,
                hard_limit_bytes: 100,
            },
        );
        mem.register_domain(
            gpu_profile.memory.locality.memory_domain,
            MemoryDomainPolicy {
                soft_limit_bytes: 1_000_000,
                hard_limit_bytes: 1_000_000,
            },
        );
        let _full = mem
            .admit_allocation(
                cpu_profile.memory.locality.memory_domain,
                themis::MemoryTier::Dram,
                100,
            )
            .expect("fill cpu domain to critical");
        assert_eq!(
            mem.domain_pressure(cpu_profile.memory.locality.memory_domain),
            MemoryPressure::Critical
        );

        let reg = AdaptiveDispatchRegulator::new();
        let spec = WorkloadSpec::new(WorkloadKind::GeneralCompute, PrecisionSet::F32, 100);
        let slices = reg.plan_dispatch(&[gpu_profile, cpu_profile], &[1000, 100], &mem, &spec);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].device_index, 0);
        assert_eq!(slices[0].range, 0..100);
    }

    #[test]
    fn scoped_thread_executor_try_execute_all_surfaces_panics() {
        let exec = ScopedThreadExecutor;
        let single = exec
            .try_execute_all(vec![Box::new(|| {
                panic!("single boom");
            })])
            .expect_err("single-task panic must return Err");
        assert!(
            matches!(
                &single,
                HephaestusError::DispatchFailed { message } if message.contains("single boom")
            ),
            "unexpected error: {single:?}"
        );

        let completed = AtomicUsize::new(0);
        let completed_ref = &completed;
        let multi = exec
            .try_execute_all(vec![
                Box::new(move || {
                    completed_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }),
                Box::new(|| {
                    panic!("multi boom");
                }),
            ])
            .expect_err("multi-task panic must return Err");
        assert_eq!(completed.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(
            matches!(
                &multi,
                HephaestusError::DispatchFailed { message } if message.contains("multi boom")
            ),
            "unexpected error: {multi:?}"
        );
    }
}
