//! Zero-copy, workspace-reusing, `moirai`-cached WGSL shader validation and
//! cross-target lowering (Vulkan SPIR-V 1.3, DX12 HLSL SM 5.1 / 6.0, Metal MSL 2.3).
//!
//! This module is the single Atlas source of truth for offline shader checking
//! across `hephaestus-wgpu` and downstream domain crates (such as `theia-mvs`),
//! keeping direct `naga` dependencies out of consumer workspaces while reusing
//! validator state and output scratch buffers across shader variants.
//!
//! - `WgslTarget` is always available using `wgpu::naga` already linked by
//!   `hephaestus-wgpu`.
//! - Enabling the additive `shader-validation` feature unlocks
//!   `VulkanSpirvTarget`, `Dx12HlslTarget`, `MetalMslTarget`, and
//!   `PortableComputeTargets`, plus reusable `spv::Writer`, SPIR-V, HLSL, and
//!   MSL scratch buffers inside `ShaderValidationWorkspace`.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use hephaestus_core::DeviceFeature;
use wgpu::naga;

/// Bit flags describing shader capabilities requested for validation.
///
/// The representation is a compact `Copy` byte so cache keys never allocate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderCapabilities {
    bits: u8,
}

impl ShaderCapabilities {
    const F16: u8 = 1 << 0;
    const F64: u8 = 1 << 1;
    const SUBGROUP: u8 = 1 << 2;
    const F16_IN_F32: u8 = 1 << 3;
    const ALL_PORTABLE: u8 = Self::F16 | Self::F64 | Self::SUBGROUP | Self::F16_IN_F32;

    /// No optional capabilities beyond baseline WGSL compute.
    #[must_use]
    pub const fn baseline() -> Self {
        Self { bits: 0 }
    }

    /// All portable Atlas compute capabilities (`f16`, `f64`, `subgroup`, `f16-in-f32`).
    #[must_use]
    pub const fn all_portable() -> Self {
        Self {
            bits: Self::ALL_PORTABLE,
        }
    }

    /// Enable or disable `f16` shader arithmetic (`enable f16;`).
    #[must_use]
    pub const fn with_f16(mut self, enabled: bool) -> Self {
        if enabled {
            self.bits |= Self::F16;
        } else {
            self.bits &= !Self::F16;
        }
        self
    }

    /// Enable or disable `f64` shader arithmetic.
    #[must_use]
    pub const fn with_f64(mut self, enabled: bool) -> Self {
        if enabled {
            self.bits |= Self::F64;
        } else {
            self.bits &= !Self::F64;
        }
        self
    }

    /// Enable or disable subgroup operations.
    #[must_use]
    pub const fn with_subgroup(mut self, enabled: bool) -> Self {
        if enabled {
            self.bits |= Self::SUBGROUP;
        } else {
            self.bits &= !Self::SUBGROUP;
        }
        self
    }

    /// Enable or disable `SHADER_FLOAT16_IN_FLOAT32` (used by quantized f16-in-f32 shaders).
    #[must_use]
    pub const fn with_f16_in_f32(mut self, enabled: bool) -> Self {
        if enabled {
            self.bits |= Self::F16_IN_F32;
        } else {
            self.bits &= !Self::F16_IN_F32;
        }
        self
    }

    /// Raw packed capability bits used in [`ShaderCacheKey`].
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Build capabilities directly from Hephaestus/Themis device features.
    #[must_use]
    pub fn from_device_features(features: &[DeviceFeature]) -> Self {
        let mut caps = Self::baseline();
        for feature in features {
            match feature {
                DeviceFeature::ShaderF16 => caps = caps.with_f16(true),
                DeviceFeature::ShaderF64 => caps = caps.with_f64(true),
                _ => {}
            }
        }
        caps
    }

    /// Detect optional WGSL `enable` directives in `source` without allocating.
    #[must_use]
    pub fn from_wgsl_source(source: &str) -> Self {
        Self::baseline()
            .with_f16(source.contains("enable f16;"))
            .with_f64(source.contains("enable f64;"))
            .with_subgroup(source.contains("enable subgroups;"))
    }

    fn to_naga(self) -> naga::valid::Capabilities {
        let mut caps = naga::valid::Capabilities::empty();
        if self.bits & Self::F16 != 0 {
            caps |= naga::valid::Capabilities::SHADER_FLOAT16;
        }
        if self.bits & Self::F64 != 0 {
            caps |= naga::valid::Capabilities::FLOAT64;
        }
        if self.bits & Self::SUBGROUP != 0 {
            caps |= naga::valid::Capabilities::SUBGROUP;
        }
        if self.bits & Self::F16_IN_F32 != 0 {
            caps |= naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        }
        caps
    }
}

/// Summary report returned after validating (and optionally lowering) one WGSL module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderValidationReport {
    /// Number of entry points present in the validated module.
    pub entry_points: u32,
    /// Number of SPIR-V 32-bit words emitted (0 if SPIR-V lowering did not run).
    pub spirv_words: usize,
    /// Length in bytes of emitted HLSL SM 5.1 source (0 if not lowered).
    pub hlsl_sm51_bytes: usize,
    /// Length in bytes of emitted HLSL SM 6.0 source (0 if not lowered).
    pub hlsl_sm60_bytes: usize,
    /// Length in bytes of emitted MSL 2.3 source (0 if not lowered).
    pub msl_bytes: usize,
}

/// Error produced when WGSL parsing, validation, or backend lowering fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderValidationError {
    /// WGSL syntax or lowering error while parsing source text.
    Parse {
        /// Caller-supplied shader label.
        label: String,
        /// Rendered diagnostic message.
        message: String,
    },
    /// Naga IR validation failure.
    Validate {
        /// Caller-supplied shader label.
        label: String,
        /// Rendered validation error.
        message: String,
    },
    /// Backend codegen or contract verification failure (e.g. SPIR-V, HLSL, MSL).
    Lower {
        /// Caller-supplied shader label.
        label: String,
        /// Target backend name.
        target: &'static str,
        /// Rendered error message.
        message: String,
    },
    /// Unsupported HLSL shader model requested via `Dx12HlslTarget`.
    UnsupportedShaderModel {
        /// Requested major version.
        major: u8,
        /// Requested minor version.
        minor: u8,
    },
}

impl fmt::Display for ShaderValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse { label, message } => {
                write!(f, "shader '{label}' WGSL parse failed: {message}")
            }
            Self::Validate { label, message } => {
                write!(f, "shader '{label}' WGSL validation failed: {message}")
            }
            Self::Lower {
                label,
                target,
                message,
            } => write!(f, "shader '{label}' {target} lowering failed: {message}"),
            Self::UnsupportedShaderModel { major, minor } => {
                write!(f, "unsupported HLSL shader model {major}.{minor}")
            }
        }
    }
}

impl std::error::Error for ShaderValidationError {}

/// Content-addressed zero-copy cache key computed directly from WGSL bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShaderCacheKey {
    hash_lo: u64,
    hash_hi: u64,
    len: usize,
    caps_bits: u8,
    target_id: u8,
}

impl ShaderCacheKey {
    /// Compute a 128-bit streaming content hash over `source` with zero allocation.
    #[must_use]
    pub fn compute(source: &str, caps: ShaderCapabilities, target_id: u8) -> Self {
        let bytes = source.as_bytes();
        // Dual independent 64-bit FNV-1a/splitmix-mixed accumulators keep collision
        // probability negligible without pulling an external hash crate.
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ (bytes.len() as u64);
        for &b in bytes {
            h1 ^= u64::from(b);
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
            h2 = h2.rotate_left(11) ^ u64::from(b).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h2 = h2.wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        Self {
            hash_lo: h1,
            hash_hi: h2,
            len: bytes.len(),
            caps_bits: caps.bits(),
            target_id,
        }
    }
}

/// Snapshot of [`ShaderValidationCache`] occupancy and hit/miss counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCacheStats {
    /// Number of validated entries stored in the cache.
    pub entries: usize,
    /// Total cache hits recorded.
    pub hits: u64,
    /// Total cache misses recorded.
    pub misses: u64,
}

/// Default maximum entries retained by [`ShaderValidationCache`].
pub const DEFAULT_SHADER_VALIDATION_CACHE_CAPACITY: usize = 1024;

/// Lock-sharded, bounded content-addressed validation cache backed by `moirai_sync::sync::ConcurrentHashMap`.
#[derive(Clone, Debug)]
pub struct ShaderValidationCache {
    entries: Arc<moirai_sync::sync::ConcurrentHashMap<ShaderCacheKey, ShaderValidationReport>>,
    order: Arc<Mutex<VecDeque<ShaderCacheKey>>>,
    max_entries: usize,
    entry_count: Arc<AtomicUsize>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
}

impl Default for ShaderValidationCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderValidationCache {
    /// Create an empty validation cache bounded to [`DEFAULT_SHADER_VALIDATION_CACHE_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_SHADER_VALIDATION_CACHE_CAPACITY)
    }

    /// Create an empty validation cache bounded to at least 1 entry.
    #[must_use]
    pub fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: Arc::new(moirai_sync::sync::ConcurrentHashMap::new()),
            order: Arc::new(Mutex::new(VecDeque::with_capacity(cap.min(1024)))),
            max_entries: cap,
            entry_count: Arc::new(AtomicUsize::new(0)),
            hits: Arc::new(AtomicU64::new(0)),
            misses: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Look up a previously validated report without cloning source text.
    #[must_use]
    pub fn get(&self, key: ShaderCacheKey) -> Option<ShaderValidationReport> {
        let hit = self.entries.get(&key).ok().flatten();
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Insert a validated report into the cache with bounded FIFO eviction.
    pub fn insert(&self, key: ShaderCacheKey, report: ShaderValidationReport) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(self.entries.get(&key), Ok(Some(_))) {
            let _ = self.entries.insert(key, report);
            return;
        }
        while order.len() >= self.max_entries {
            if let Some(oldest) = order.pop_front() {
                if let Ok(Some(_)) = self.entries.remove(&oldest) {
                    self.entry_count.fetch_sub(1, Ordering::Relaxed);
                }
            } else {
                break;
            }
        }
        if let Ok(None) = self.entries.insert(key, report) {
            order.push_back(key);
            self.entry_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Clear all cached validation reports.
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

    /// Return current entry count and hit/miss counters.
    #[must_use]
    pub fn stats(&self) -> ShaderCacheStats {
        ShaderCacheStats {
            entries: self.entry_count.load(Ordering::Relaxed),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }
}

/// Monomorphized zero-sized target marker trait for offline WGSL validation and lowering.
pub trait ShaderTarget: Copy + Send + Sync + 'static {
    /// Compact unique target tag folded into [`ShaderCacheKey`].
    const TARGET_ID: u8;

    /// Validate (and optionally lower) a parsed/validated WGSL module using `workspace`.
    ///
    /// # Errors
    /// Returns [`ShaderValidationError::Lower`] if target lowering fails or violates
    /// the target contract (such as invalid SPIR-V magic or missing compute kernel).
    fn lower(
        workspace: &mut ShaderValidationWorkspace,
        label: &str,
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        report: &mut ShaderValidationReport,
    ) -> std::result::Result<(), ShaderValidationError>;
}

/// Zero-sized target performing WGSL parsing and IR validation only.
#[derive(Clone, Copy, Debug, Default)]
pub struct WgslTarget;

impl ShaderTarget for WgslTarget {
    const TARGET_ID: u8 = 1;

    fn lower(
        _workspace: &mut ShaderValidationWorkspace,
        _label: &str,
        _module: &naga::Module,
        _info: &naga::valid::ModuleInfo,
        _report: &mut ShaderValidationReport,
    ) -> std::result::Result<(), ShaderValidationError> {
        Ok(())
    }
}

/// Zero-sized target lowering validated WGSL to Vulkan SPIR-V 1.3.
#[cfg(feature = "shader-validation")]
#[derive(Clone, Copy, Debug, Default)]
pub struct VulkanSpirvTarget;

#[cfg(feature = "shader-validation")]
impl ShaderTarget for VulkanSpirvTarget {
    const TARGET_ID: u8 = 2;

    fn lower(
        workspace: &mut ShaderValidationWorkspace,
        label: &str,
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        report: &mut ShaderValidationReport,
    ) -> std::result::Result<(), ShaderValidationError> {
        report.spirv_words = workspace.lower_spirv_1_3(label, module, info)?;
        Ok(())
    }
}

/// Zero-sized target lowering validated WGSL to DirectX 12 HLSL `SM <MAJOR>.<MINOR>`.
#[cfg(feature = "shader-validation")]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dx12HlslTarget<const MAJOR: u8, const MINOR: u8>;

#[cfg(feature = "shader-validation")]
impl<const MAJOR: u8, const MINOR: u8> ShaderTarget for Dx12HlslTarget<MAJOR, MINOR> {
    const TARGET_ID: u8 = ((MAJOR & 0x0F) << 4) | (MINOR & 0x0F);

    fn lower(
        workspace: &mut ShaderValidationWorkspace,
        label: &str,
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        report: &mut ShaderValidationReport,
    ) -> std::result::Result<(), ShaderValidationError> {
        let model = match (MAJOR, MINOR) {
            (5, 0) => ::naga::back::hlsl::ShaderModel::V5_0,
            (5, 1) => ::naga::back::hlsl::ShaderModel::V5_1,
            (6, 0) => ::naga::back::hlsl::ShaderModel::V6_0,
            (6, 1) => ::naga::back::hlsl::ShaderModel::V6_1,
            (6, 2) => ::naga::back::hlsl::ShaderModel::V6_2,
            (6, 3) => ::naga::back::hlsl::ShaderModel::V6_3,
            (6, 4) => ::naga::back::hlsl::ShaderModel::V6_4,
            (6, 5) => ::naga::back::hlsl::ShaderModel::V6_5,
            (6, 6) => ::naga::back::hlsl::ShaderModel::V6_6,
            (6, 7) => ::naga::back::hlsl::ShaderModel::V6_7,
            (6, 8) => ::naga::back::hlsl::ShaderModel::V6_8,
            (6, 9) => ::naga::back::hlsl::ShaderModel::V6_9,
            _ => {
                return Err(ShaderValidationError::UnsupportedShaderModel {
                    major: MAJOR,
                    minor: MINOR,
                });
            }
        };
        let bytes = workspace.lower_hlsl(label, model, module, info)?;
        if (MAJOR, MINOR) == (6, 0) {
            report.hlsl_sm60_bytes = bytes;
        } else {
            report.hlsl_sm51_bytes = bytes;
        }
        Ok(())
    }
}

/// Zero-sized target lowering validated WGSL to Apple Metal MSL 2.3.
#[cfg(feature = "shader-validation")]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalMslTarget;

#[cfg(feature = "shader-validation")]
impl ShaderTarget for MetalMslTarget {
    const TARGET_ID: u8 = 3;

    fn lower(
        workspace: &mut ShaderValidationWorkspace,
        label: &str,
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        report: &mut ShaderValidationReport,
    ) -> std::result::Result<(), ShaderValidationError> {
        report.msl_bytes = workspace.lower_msl_2_3(label, module, info)?;
        Ok(())
    }
}

/// Zero-sized composite target that parses and validates WGSL once, then lowers
/// to Vulkan SPIR-V 1.3, DX12 HLSL SM 5.1 & 6.0, and Metal MSL 2.3 reusing the
/// same workspace buffers.
#[cfg(feature = "shader-validation")]
#[derive(Clone, Copy, Debug, Default)]
pub struct PortableComputeTargets;

#[cfg(feature = "shader-validation")]
impl ShaderTarget for PortableComputeTargets {
    const TARGET_ID: u8 = 4;

    fn lower(
        workspace: &mut ShaderValidationWorkspace,
        label: &str,
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        report: &mut ShaderValidationReport,
    ) -> std::result::Result<(), ShaderValidationError> {
        report.spirv_words = workspace.lower_spirv_1_3(label, module, info)?;
        report.hlsl_sm51_bytes =
            workspace.lower_hlsl(label, ::naga::back::hlsl::ShaderModel::V5_1, module, info)?;
        report.hlsl_sm60_bytes =
            workspace.lower_hlsl(label, ::naga::back::hlsl::ShaderModel::V6_0, module, info)?;
        report.msl_bytes = workspace.lower_msl_2_3(label, module, info)?;
        Ok(())
    }
}

/// Reusable validation and lowering scratch workspace.
///
/// Reuses `naga`'s validator arenas (via [`naga::valid::Validator::reset`]) and
/// all backend output buffers across shaders so multi-variant shader suites
/// avoid per-shader heap churn.
pub struct ShaderValidationWorkspace {
    frontend: naga::front::wgsl::Frontend,
    validator: Option<(ShaderCapabilities, naga::valid::Validator)>,
    #[cfg(feature = "shader-validation")]
    spv_writer: Option<::naga::back::spv::Writer>,
    #[cfg(feature = "shader-validation")]
    spv_words: Vec<u32>,
    #[cfg(feature = "shader-validation")]
    hlsl_buf: String,
    #[cfg(feature = "shader-validation")]
    msl_buf: String,
}

impl Default for ShaderValidationWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ShaderValidationWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut d = f.debug_struct("ShaderValidationWorkspace");
        d.field("has_validator", &self.validator.is_some());
        #[cfg(feature = "shader-validation")]
        {
            d.field("spv_cap_words", &self.spv_words.capacity())
                .field("hlsl_cap_bytes", &self.hlsl_buf.capacity())
                .field("msl_cap_bytes", &self.msl_buf.capacity());
        }
        d.finish_non_exhaustive()
    }
}

impl ShaderValidationWorkspace {
    /// Create a fresh reusable validation workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            frontend: naga::front::wgsl::Frontend::new(),
            validator: None,
            #[cfg(feature = "shader-validation")]
            spv_writer: None,
            #[cfg(feature = "shader-validation")]
            spv_words: Vec::new(),
            #[cfg(feature = "shader-validation")]
            hlsl_buf: String::new(),
            #[cfg(feature = "shader-validation")]
            msl_buf: String::new(),
        }
    }

    /// Validate (and optionally lower) `source` for target `T` without caching.
    ///
    /// # Errors
    /// Returns [`ShaderValidationError`] on parse, validation, or lowering failure.
    pub fn validate<T: ShaderTarget>(
        &mut self,
        label: &str,
        source: &str,
        caps: ShaderCapabilities,
    ) -> std::result::Result<ShaderValidationReport, ShaderValidationError> {
        let module = self
            .frontend
            .parse(source)
            .map_err(|err| ShaderValidationError::Parse {
                label: label.to_owned(),
                message: err.emit_to_string(source),
            })?;

        let entry_points = u32::try_from(module.entry_points.len()).unwrap_or(u32::MAX);
        let needs_new_validator = !matches!(self.validator.as_ref(), Some((c, _)) if *c == caps);
        if needs_new_validator {
            self.validator = Some((
                caps,
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps.to_naga()),
            ));
        }

        let info = if let Some((_, validator)) = self.validator.as_mut() {
            validator.reset();
            validator
                .validate(&module)
                .map_err(|err| ShaderValidationError::Validate {
                    label: label.to_owned(),
                    message: format!("{err:?}"),
                })?
        } else {
            return Err(ShaderValidationError::Validate {
                label: label.to_owned(),
                message: "validator state missing".to_owned(),
            });
        };

        let mut report = ShaderValidationReport {
            entry_points,
            ..ShaderValidationReport::default()
        };
        T::lower(self, label, &module, &info, &mut report)?;
        Ok(report)
    }

    /// Validate (and optionally lower) `source` with zero-copy content-hash caching.
    ///
    /// # Errors
    /// Returns [`ShaderValidationError`] on parse, validation, or lowering failure.
    pub fn validate_cached<T: ShaderTarget>(
        &mut self,
        cache: &ShaderValidationCache,
        label: &str,
        source: &str,
        caps: ShaderCapabilities,
    ) -> std::result::Result<ShaderValidationReport, ShaderValidationError> {
        let key = ShaderCacheKey::compute(source, caps, T::TARGET_ID);
        if let Some(report) = cache.get(key) {
            return Ok(report);
        }
        let report = self.validate::<T>(label, source, caps)?;
        cache.insert(key, report);
        Ok(report)
    }

    /// Current retained SPIR-V scratch buffer capacity in 32-bit words.
    #[cfg(feature = "shader-validation")]
    #[must_use]
    pub fn spirv_buffer_capacity(&self) -> usize {
        self.spv_words.capacity()
    }

    /// Current retained HLSL scratch buffer capacity in bytes.
    #[cfg(feature = "shader-validation")]
    #[must_use]
    pub fn hlsl_buffer_capacity(&self) -> usize {
        self.hlsl_buf.capacity()
    }

    /// Current retained MSL scratch buffer capacity in bytes.
    #[cfg(feature = "shader-validation")]
    #[must_use]
    pub fn msl_buffer_capacity(&self) -> usize {
        self.msl_buf.capacity()
    }

    #[cfg(feature = "shader-validation")]
    fn lower_spirv_1_3(
        &mut self,
        label: &str,
        module: &::naga::Module,
        info: &::naga::valid::ModuleInfo,
    ) -> std::result::Result<usize, ShaderValidationError> {
        use ::naga::back::spv;
        if self.spv_writer.is_none() {
            let opts = spv::Options {
                lang_version: (1, 3),
                ..spv::Options::default()
            };
            let writer = spv::Writer::new(&opts).map_err(|err| ShaderValidationError::Lower {
                label: label.to_owned(),
                target: "SPIR-V 1.3",
                message: format!("{err:?}"),
            })?;
            self.spv_writer = Some(writer);
        }
        self.spv_words.clear();
        if let Some(writer) = self.spv_writer.as_mut() {
            writer
                .write(module, info, None, &None, &mut self.spv_words)
                .map_err(|err| ShaderValidationError::Lower {
                    label: label.to_owned(),
                    target: "SPIR-V 1.3",
                    message: format!("{err:?}"),
                })?;
        }
        if self.spv_words.len() <= 16 || self.spv_words[0] != 0x0723_0203 {
            return Err(ShaderValidationError::Lower {
                label: label.to_owned(),
                target: "SPIR-V 1.3",
                message: "invalid SPIR-V magic word or truncated output".to_owned(),
            });
        }
        Ok(self.spv_words.len())
    }

    #[cfg(feature = "shader-validation")]
    fn lower_hlsl(
        &mut self,
        label: &str,
        shader_model: ::naga::back::hlsl::ShaderModel,
        module: &::naga::Module,
        info: &::naga::valid::ModuleInfo,
    ) -> std::result::Result<usize, ShaderValidationError> {
        use ::naga::back::hlsl;
        self.hlsl_buf.clear();
        let opts = hlsl::Options {
            shader_model,
            ..hlsl::Options::default()
        };
        hlsl::Writer::new(&mut self.hlsl_buf, &opts, &hlsl::PipelineOptions::default())
            .write(module, info, None)
            .map_err(|err| ShaderValidationError::Lower {
                label: label.to_owned(),
                target: "DX12 HLSL",
                message: format!("{err:?}"),
            })?;
        if self.hlsl_buf.is_empty() {
            return Err(ShaderValidationError::Lower {
                label: label.to_owned(),
                target: "DX12 HLSL",
                message: "emitted empty HLSL output".to_owned(),
            });
        }
        Ok(self.hlsl_buf.len())
    }

    #[cfg(feature = "shader-validation")]
    fn lower_msl_2_3(
        &mut self,
        label: &str,
        module: &::naga::Module,
        info: &::naga::valid::ModuleInfo,
    ) -> std::result::Result<usize, ShaderValidationError> {
        use ::naga::back::msl;
        self.msl_buf.clear();
        let opts = msl::Options {
            lang_version: (2, 3),
            ..msl::Options::default()
        };
        let _ = msl::Writer::new(&mut self.msl_buf)
            .write(module, info, &opts, &msl::PipelineOptions::default())
            .map_err(|err| ShaderValidationError::Lower {
                label: label.to_owned(),
                target: "Metal MSL 2.3",
                message: format!("{err:?}"),
            })?;
        if module
            .entry_points
            .iter()
            .any(|ep| ep.stage == ::naga::ShaderStage::Compute)
            && !self.msl_buf.contains("kernel ")
        {
            return Err(ShaderValidationError::Lower {
                label: label.to_owned(),
                target: "Metal MSL 2.3",
                message: "compute entry point missing `kernel ` qualifier".to_owned(),
            });
        }
        Ok(self.msl_buf.len())
    }
}

/// Validate a batch of `(label, wgsl_source)` shaders in parallel chunks when
/// more than one shader is supplied.
///
/// Each worker thread owns a single reusable [`ShaderValidationWorkspace`] and
/// shares the optional [`ShaderValidationCache`] lock-free via `moirai_sync`.
///
/// # Errors
/// Returns the first [`ShaderValidationError`] encountered while preserving
/// input ordering for successful batches.
pub fn validate_batch<T: ShaderTarget>(
    shaders: &[(&str, &str)],
    caps: ShaderCapabilities,
    cache: Option<&ShaderValidationCache>,
) -> std::result::Result<Vec<ShaderValidationReport>, ShaderValidationError> {
    if shaders.is_empty() {
        return Ok(Vec::new());
    }
    if shaders.len() == 1 {
        let mut ws = ShaderValidationWorkspace::new();
        let (label, src) = shaders[0];
        let report = match cache {
            Some(c) => ws.validate_cached::<T>(c, label, src, caps)?,
            None => ws.validate::<T>(label, src, caps)?,
        };
        return Ok(vec![report]);
    }

    let max_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(shaders.len());
    let chunk_size = shaders.len().div_ceil(max_threads);

    let chunk_results: Vec<
        std::result::Result<Vec<ShaderValidationReport>, ShaderValidationError>,
    > = std::thread::scope(|scope| {
        let handles: Vec<_> = shaders
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut ws = ShaderValidationWorkspace::new();
                    let mut reports = Vec::with_capacity(chunk.len());
                    for &(label, src) in chunk {
                        let report = match cache {
                            Some(c) => ws.validate_cached::<T>(c, label, src, caps)?,
                            None => ws.validate::<T>(label, src, caps)?,
                        };
                        reports.push(report);
                    }
                    Ok(reports)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(ShaderValidationError::Validate {
                        label: "batch".to_owned(),
                        message: "shader validation worker thread panicked".to_owned(),
                    })
                })
            })
            .collect()
    });

    let mut out = Vec::with_capacity(shaders.len());
    for res in chunk_results {
        out.extend(res?);
    }
    Ok(out)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "unit tests assert invariants directly with unwrap"
)]
mod tests {
    use super::*;

    const SAMPLE_COMPUTE: &str = r"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < arrayLength(&src) {
        dst[i] = src[i] * 2.0 + 1.0;
    }
}
";

    const SAMPLE_COMPUTE_ALT: &str = r"
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < arrayLength(&buf) {
        buf[i] = buf[i] + f32(i);
    }
}
";

    #[test]
    fn wgsl_target_validates_caches_and_reuses_workspace() {
        let cache = ShaderValidationCache::new();
        let mut ws = ShaderValidationWorkspace::new();
        let r1 = ws
            .validate_cached::<WgslTarget>(
                &cache,
                "sample",
                SAMPLE_COMPUTE,
                ShaderCapabilities::baseline(),
            )
            .unwrap();
        assert_eq!(r1.entry_points, 1);
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);

        let r2 = ws
            .validate_cached::<WgslTarget>(
                &cache,
                "sample",
                SAMPLE_COMPUTE,
                ShaderCapabilities::baseline(),
            )
            .unwrap();
        assert_eq!(r1, r2);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().entries, 1);

        // Different capability bits must produce a distinct cache key.
        let _ = ws
            .validate_cached::<WgslTarget>(
                &cache,
                "sample",
                SAMPLE_COMPUTE,
                ShaderCapabilities::baseline().with_f16(true),
            )
            .unwrap();
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().misses, 2);
    }

    #[test]
    fn rejects_invalid_wgsl_with_label() {
        let mut ws = ShaderValidationWorkspace::new();
        let err = ws
            .validate::<WgslTarget>("broken_kernel", "fn bad( {", ShaderCapabilities::baseline())
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("broken_kernel"), "{msg}");
        assert!(msg.contains("parse failed"), "{msg}");
    }

    #[test]
    fn parallel_batch_matches_sequential_results() {
        let batch = [
            ("k1", SAMPLE_COMPUTE),
            ("k2", SAMPLE_COMPUTE_ALT),
            ("k3", SAMPLE_COMPUTE),
        ];
        let cache = ShaderValidationCache::new();
        let parallel =
            validate_batch::<WgslTarget>(&batch, ShaderCapabilities::baseline(), Some(&cache))
                .unwrap();
        assert_eq!(parallel.len(), 3);

        let mut ws = ShaderValidationWorkspace::new();
        for ((label, src), report) in batch.iter().zip(parallel.iter()) {
            let seq = ws
                .validate::<WgslTarget>(label, src, ShaderCapabilities::baseline())
                .unwrap();
            assert_eq!(*report, seq);
        }
    }

    #[cfg(feature = "shader-validation")]
    #[test]
    fn lowers_portable_compute_targets_and_reuses_buffers() {
        let mut ws = ShaderValidationWorkspace::new();
        let caps = ShaderCapabilities::all_portable();

        let spv = ws
            .validate::<VulkanSpirvTarget>("sample", SAMPLE_COMPUTE, caps)
            .unwrap();
        assert!(spv.spirv_words > 16);

        let h51 = ws
            .validate::<Dx12HlslTarget<5, 1>>("sample", SAMPLE_COMPUTE, caps)
            .unwrap();
        assert!(h51.hlsl_sm51_bytes > 0);

        let h60 = ws
            .validate::<Dx12HlslTarget<6, 0>>("sample", SAMPLE_COMPUTE, caps)
            .unwrap();
        assert!(h60.hlsl_sm60_bytes > 0);

        let msl = ws
            .validate::<MetalMslTarget>("sample", SAMPLE_COMPUTE, caps)
            .unwrap();
        assert!(msl.msl_bytes > 0);

        let portable = ws
            .validate::<PortableComputeTargets>("sample", SAMPLE_COMPUTE, caps)
            .unwrap();
        assert_eq!(portable.spirv_words, spv.spirv_words);
        assert_eq!(portable.hlsl_sm51_bytes, h51.hlsl_sm51_bytes);
        assert_eq!(portable.hlsl_sm60_bytes, h60.hlsl_sm60_bytes);
        assert_eq!(portable.msl_bytes, msl.msl_bytes);

        let spv_cap = ws.spirv_buffer_capacity();
        let hlsl_cap = ws.hlsl_buffer_capacity();
        let msl_cap = ws.msl_buffer_capacity();
        assert!(spv_cap > 0 && hlsl_cap > 0 && msl_cap > 0);

        // Second shader reuses existing allocations without shrinking.
        let alt = ws
            .validate::<PortableComputeTargets>("alt", SAMPLE_COMPUTE_ALT, caps)
            .unwrap();
        assert!(alt.spirv_words > 16 && alt.msl_bytes > 0);
        assert!(ws.spirv_buffer_capacity() >= spv_cap);
        assert!(ws.hlsl_buffer_capacity() >= hlsl_cap);
        assert!(ws.msl_buffer_capacity() >= msl_cap);
    }

    #[cfg(feature = "shader-validation")]
    #[test]
    fn rejects_unsupported_hlsl_shader_model() {
        let mut ws = ShaderValidationWorkspace::new();
        let err = ws
            .validate::<Dx12HlslTarget<4, 0>>(
                "sample",
                SAMPLE_COMPUTE,
                ShaderCapabilities::baseline(),
            )
            .unwrap_err();
        assert_eq!(
            err,
            ShaderValidationError::UnsupportedShaderModel { major: 4, minor: 0 }
        );
    }

    #[cfg(feature = "shader-validation")]
    #[test]
    fn dx12_target_ids_are_distinct_and_cache_evicts_fifo() {
        let ids = [
            WgslTarget::TARGET_ID,
            VulkanSpirvTarget::TARGET_ID,
            MetalMslTarget::TARGET_ID,
            PortableComputeTargets::TARGET_ID,
            Dx12HlslTarget::<5, 0>::TARGET_ID,
            Dx12HlslTarget::<5, 1>::TARGET_ID,
            Dx12HlslTarget::<5, 4>::TARGET_ID,
            Dx12HlslTarget::<6, 0>::TARGET_ID,
            Dx12HlslTarget::<6, 4>::TARGET_ID,
            Dx12HlslTarget::<6, 9>::TARGET_ID,
        ];
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                assert_ne!(ids[i], ids[j], "TARGET_ID collision at ({i}, {j})");
            }
        }

        let cache = ShaderValidationCache::with_capacity(2);
        let mut ws = ShaderValidationWorkspace::new();
        let caps = ShaderCapabilities::baseline();
        let _ = ws
            .validate_cached::<WgslTarget>(&cache, "k1", SAMPLE_COMPUTE, caps)
            .unwrap();
        let _ = ws
            .validate_cached::<WgslTarget>(&cache, "k2", SAMPLE_COMPUTE_ALT, caps)
            .unwrap();
        assert_eq!(cache.stats().entries, 2);
        let _ = ws
            .validate_cached::<WgslTarget>(&cache, "k3", SAMPLE_COMPUTE, caps.with_f16(true))
            .unwrap();
        assert_eq!(cache.stats().entries, 2);
        let k1 = ShaderCacheKey::compute(SAMPLE_COMPUTE, caps, WgslTarget::TARGET_ID);
        let k2 = ShaderCacheKey::compute(SAMPLE_COMPUTE_ALT, caps, WgslTarget::TARGET_ID);
        assert!(cache.get(k1).is_none());
        assert!(cache.get(k2).is_some());
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
    }
}
