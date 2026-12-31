//! Structural keys and ownership for compiled WGPU pipeline caches.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::{any::TypeId, hash::Hash};

/// Default maximum compiled runtime-fusion pipelines retained per [`super::WgpuDevice`].
pub const DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY: usize = 256;

/// Pipeline-cache key: kernel-family discriminator, scalar type, block width.
pub(crate) type PipelineKey = (TypeId, TypeId, u32);
/// Collision-safe key for runtime-generated fusion pipelines.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FusionPipelineKey {
    pub(crate) family: TypeId,
    pub(crate) scalar: TypeId,
    pub(crate) rank: u32,
    pub(crate) input_count: u32,
    pub(crate) expression: Arc<str>,
}
pub(crate) type PipelineCache = Arc<
    moirai_sync::sync::ConcurrentHashMap<PipelineKey, Arc<OnceLock<wgpu::ComputePipeline>>>,
>;

type FusionCell = Arc<OnceLock<std::result::Result<wgpu::ComputePipeline, Arc<str>>>>;

/// Occupancy and hit/miss counters for a device's bounded runtime-fusion pipeline cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusionPipelineCacheStats {
    /// Current number of cached fusion pipeline entries.
    pub entries: usize,
    /// Configured maximum entry capacity.
    pub max_entries: usize,
    /// Cumulative cache hits.
    pub hits: u64,
    /// Cumulative cache misses.
    pub misses: u64,
    /// Cumulative FIFO evictions.
    pub evictions: u64,
}

/// Bounded, lock-sharded FIFO cache for runtime-generated fusion pipelines.
#[derive(Debug)]
pub(crate) struct BoundedFusionPipelineCache {
    entries: moirai_sync::sync::ConcurrentHashMap<FusionPipelineKey, FusionCell>,
    order: Mutex<VecDeque<FusionPipelineKey>>,
    max_entries: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl Default for BoundedFusionPipelineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl BoundedFusionPipelineCache {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_capacity(DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY)
    }

    #[must_use]
    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: moirai_sync::sync::ConcurrentHashMap::new(),
            order: Mutex::new(VecDeque::with_capacity(cap.min(512))),
            max_entries: cap,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub(crate) fn get_or_insert_cell(
        &self,
        key: FusionPipelineKey,
    ) -> std::result::Result<(FusionCell, bool), String> {
        if let Ok(Some(cell)) = self.entries.get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((cell, true));
        }
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Ok(Some(cell)) = self.entries.get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((cell, true));
        }
        while order.len() >= self.max_entries {
            if let Some(oldest) = order.pop_front() {
                let _ = self.entries.remove(&oldest);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
        let cell: FusionCell = Arc::new(OnceLock::new());
        match self.entries.insert(key.clone(), Arc::clone(&cell)) {
            Ok(None) => {
                order.push_back(key);
                self.misses.fetch_add(1, Ordering::Relaxed);
                Ok((cell, false))
            }
            Ok(Some(existing)) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok((existing, true))
            }
            Err(error) => Err(format!("{error:?}")),
        }
    }

    pub(crate) fn clear(&self) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in order.drain(..) {
            let _ = self.entries.remove(&key);
        }
    }

    #[must_use]
    pub(crate) fn stats(&self) -> FusionPipelineCacheStats {
        let entries = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        FusionPipelineCacheStats {
            entries,
            max_entries: self.max_entries,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

pub(crate) type FusionPipelineCache = Arc<BoundedFusionPipelineCache>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_fusion_cache_enforces_fifo_capacity_and_tracks_hits() {
        let cache = BoundedFusionPipelineCache::with_capacity(2);
        let mk = |expr: &str| FusionPipelineKey {
            family: TypeId::of::<()>(),
            scalar: TypeId::of::<f32>(),
            rank: 1,
            input_count: 1,
            expression: Arc::from(expr),
        };
        let (c1, hit1) = cache.get_or_insert_cell(mk("a")).expect("insert a");
        assert!(!hit1);
        let (c1_again, hit1_again) = cache.get_or_insert_cell(mk("a")).expect("hit a");
        assert!(hit1_again);
        assert!(Arc::ptr_eq(&c1, &c1_again));

        let (_, hit2) = cache.get_or_insert_cell(mk("b")).expect("insert b");
        assert!(!hit2);
        let (_, hit3) = cache.get_or_insert_cell(mk("c")).expect("insert c");
        assert!(!hit3);

        let stats = cache.stats();
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.max_entries, 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.evictions, 1);
        // Oldest ("a") was evicted, so reinserting it is a miss.
        let (_, hit_a_evicted) = cache.get_or_insert_cell(mk("a")).expect("reinsert a");
        assert!(!hit_a_evicted);
    }
}
