//! Lock-sharded content-addressed kernel compilation cache backed by
//! `moirai_sync::sync::ConcurrentHashMap`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::arena::EmitWorkspace;
use crate::error::Result;
use crate::ir::ComputeModule;
use crate::targets::IrTarget;
use crate::validate::IrModuleHash;

/// Default maximum cached compiled kernel artifacts before bounded eviction clears stale entries.
pub const DEFAULT_KERNEL_CACHE_CAPACITY: usize = 512;

/// Zero-allocation content-addressed key `(module_hash, target_id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompiledKernelKey {
    /// 128-bit content hash of the [`ComputeModule`].
    pub module_hash: IrModuleHash,
    /// Unique target discriminator from [`IrTarget::TARGET_ID`].
    pub target_id: u8,
}

/// Immutable compiled shader artifact shared across threads via `Arc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledArtifact {
    /// Binary SPIR-V 32-bit word stream.
    Spirv(Arc<[u32]>),
    /// UTF-8 target source text (WGSL, MSL 2.3, HLSL SM 6.0, or PTX 7.8).
    Text(Arc<str>),
}

impl CompiledArtifact {
    /// Borrow as SPIR-V words if this artifact is binary SPIR-V.
    #[inline]
    #[must_use]
    pub fn as_spirv(&self) -> Option<&[u32]> {
        match self {
            Self::Spirv(words) => Some(words),
            Self::Text(_) => None,
        }
    }

    /// Borrow as UTF-8 text if this artifact is text source.
    #[inline]
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::Spirv(_) => None,
        }
    }

    /// Byte length of the compiled artifact.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Spirv(words) => words.len() * 4,
            Self::Text(text) => text.len(),
        }
    }
}

/// Occupancy and hit/miss counters for [`CompiledKernelCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompiledCacheStats {
    /// Current number of cached artifacts.
    pub entries: usize,
    /// Configured capacity bound.
    pub max_entries: usize,
    /// Cumulative cache hits.
    pub hits: u64,
    /// Cumulative cache misses.
    pub misses: u64,
    /// Cumulative bounded-capacity resets.
    pub evictions: u64,
}

/// Lock-sharded, bounded compiled-kernel cache backed by `moirai_sync::sync::ConcurrentHashMap`.
#[derive(Clone, Debug)]
pub struct CompiledKernelCache {
    entries: Arc<moirai_sync::sync::ConcurrentHashMap<CompiledKernelKey, CompiledArtifact>>,
    order: Arc<Mutex<VecDeque<CompiledKernelKey>>>,
    max_entries: usize,
    entry_count: Arc<AtomicUsize>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
    evictions: Arc<AtomicU64>,
}

impl Default for CompiledKernelCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CompiledKernelCache {
    /// Create a cache with [`DEFAULT_KERNEL_CACHE_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_KERNEL_CACHE_CAPACITY)
    }

    /// Create a cache bounded to at least 1 entry.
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
            evictions: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Look up a cached artifact by `(module.content_hash(), T::TARGET_ID)`.
    #[must_use]
    pub fn get<T: IrTarget>(&self, module: &ComputeModule) -> Option<CompiledArtifact> {
        let key = CompiledKernelKey {
            module_hash: module.content_hash(),
            target_id: T::TARGET_ID,
        };
        let hit = self.entries.get(&key).ok().flatten();
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Compile `module` for zero-sized target `T`, returning a cached `Arc` artifact
    /// on hit or emitting into `ws` and caching on miss.
    ///
    /// # Errors
    /// Returns [`crate::IrError`] if target lowering fails.
    pub fn compile_cached<T: IrTarget>(
        &self,
        module: &ComputeModule,
        ws: &mut EmitWorkspace,
    ) -> Result<CompiledArtifact> {
        let key = CompiledKernelKey {
            module_hash: module.content_hash(),
            target_id: T::TARGET_ID,
        };
        if let Some(hit) = self.entries.get(&key).ok().flatten() {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let artifact = T::emit_artifact(module, ws)?;
        self.insert(key, artifact.clone());
        Ok(artifact)
    }

    /// Insert an artifact with bounded FIFO eviction when `max_entries` is reached.
    pub fn insert(&self, key: CompiledKernelKey, artifact: CompiledArtifact) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(self.entries.get(&key), Ok(Some(_))) {
            let _ = self.entries.insert(key, artifact);
            return;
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
        if let Ok(None) = self.entries.insert(key, artifact) {
            order.push_back(key);
            self.entry_count.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Remove all cached artifacts.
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

    /// Return current occupancy and counter snapshot.
    #[must_use]
    pub fn stats(&self) -> CompiledCacheStats {
        CompiledCacheStats {
            entries: self.entry_count.load(Ordering::Relaxed),
            max_entries: self.max_entries,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}
