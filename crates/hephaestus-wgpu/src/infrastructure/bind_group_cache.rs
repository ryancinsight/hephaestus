//! Set-associative per-device cache for dynamic-offset `wgpu::BindGroup`s.
//!
//! Hot compute paths (matmul/GEMV, RMSNorm, RoPE, SwiGLU, Flash-Decoding, and
//! direct elementwise) bind per-dispatch uniform metadata through dynamic
//! offsets into the device's [`BatchUniformArena`](super::device::BatchGuard)
//! buffer. Because only the dynamic offset changes between dispatches that reuse
//! the same storage slab buffers and arena buffer, caching the resulting
//! `wgpu::BindGroup` eliminates per-dispatch `create_bind_group` driver calls
//! while keeping zero `wgpu::Buffer::clone()` overhead on cache hits.
//!
//! Lock discipline: the cache mutex is never held across
//! `wgpu::Device::create_bind_group` or across dropping evicted/racing entries.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::{Mutex, OnceLock};

use super::device::WgpuDevice;

const NUM_SETS: usize = 512;
const NUM_WAYS: usize = 4;
const MAX_SLOTS: usize = 8;
const DYNAMIC_LAYOUT_COUNT: usize = 17;

/// Snapshot of [`WgpuDevice`]'s dynamic-offset bind-group cache telemetry.
///
/// Cached bind groups retain strong `wgpu::Buffer` handles (up to 2,048 entries)
/// so repeated dispatches reusing the same slab and arena buffers avoid
/// `create_bind_group` driver calls. Call
/// [`WgpuDevice::clear_bind_group_cache`] at model or phase boundaries (in
/// addition to automatic clears on pool drains and slab cap evictions) to
/// release retained handles promptly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindGroupCacheStats {
    /// Number of cache lookups that matched an existing bind group.
    pub hits: u64,
    /// Number of cache lookups that missed and had to create a bind group.
    pub misses: u64,
    /// Number of cached entries evicted by clock replacement on full sets.
    pub evictions: u64,
    /// Current number of live cached bind-group entries.
    pub entries: usize,
}

/// Explicit dynamic-uniform `wgpu::BindGroupLayout` descriptors cached once per
/// device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum DynamicLayoutKind {
    /// `[ro, ro, rw, dyn_uniform]` for matmul / GEMV / batched matmul.
    Matmul = 0,
    /// `[dyn_uniform, ro, ro, rw]` for out-of-place RMSNorm.
    RmsNorm = 1,
    /// `[dyn_uniform, rw, ro]` for in-place RMSNorm.
    RmsNormInPlace = 2,
    /// `[dyn_uniform, ro, ro, ro, rw]` for out-of-place RoPE.
    Rope = 3,
    /// `[dyn_uniform, rw, ro, ro]` for in-place RoPE.
    RopeInPlace = 4,
    /// `[dyn_uniform, ro, ro, rw]` for out-of-place SwiGLU.
    SwiGluNone = 5,
    /// `[dyn_uniform, rw, ro]` for SwiGLU aliasing `gate` with `out`.
    SwiGluGate = 6,
    /// `[dyn_uniform, ro, rw]` for SwiGLU aliasing `up` with `out`.
    SwiGluUp = 7,
    /// `[dyn_uniform, rw]` for SwiGLU aliasing both `gate` and `up` with `out`.
    SwiGluBoth = 8,
    /// `[dyn_uniform, ro, ro, ro, rw]` for Flash-Decoding Stage 1 (contiguous).
    FlashDecodeSingle = 9,
    /// `[dyn_uniform, ro, ro, ro, rw, ro]` for Flash-Decoding Stage 1 (paged).
    FlashDecodePaged = 10,
    /// `[dyn_uniform, ro, rw]` for Flash-Decoding Stage 2 merge.
    FlashDecodeMerge = 11,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw]` for fused 2-tier Flash-Decoding.
    FlashDecodeTwoTier = 12,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw, ro]` for fused paged+tail Flash-Decoding.
    FlashDecodePagedTwoTier = 13,
    /// `[dyn_uniform, ro, rw]` for direct unary elementwise (contig and strided).
    ElemUnary = 14,
    /// `[dyn_uniform, ro, ro, rw]` for direct binary elementwise (contig and strided).
    ElemBinary = 15,
    /// `[dyn_uniform, ro, dyn_uniform, rw]` for direct scalar elementwise (contig and strided).
    ElemScalar = 16,
}

#[derive(Clone, Copy)]
enum SlotKind {
    Ro,
    Rw,
    DynUniform,
}

impl DynamicLayoutKind {
    const fn index(self) -> usize {
        self as usize
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Matmul => "hephaestus-bgl-matmul",
            Self::RmsNorm => "hephaestus-bgl-rms-norm",
            Self::RmsNormInPlace => "hephaestus-bgl-rms-norm-inplace",
            Self::Rope => "hephaestus-bgl-rope",
            Self::RopeInPlace => "hephaestus-bgl-rope-inplace",
            Self::SwiGluNone => "hephaestus-bgl-swiglu-none",
            Self::SwiGluGate => "hephaestus-bgl-swiglu-gate",
            Self::SwiGluUp => "hephaestus-bgl-swiglu-up",
            Self::SwiGluBoth => "hephaestus-bgl-swiglu-both",
            Self::FlashDecodeSingle => "hephaestus-bgl-flash-decode-single",
            Self::FlashDecodePaged => "hephaestus-bgl-flash-decode-paged",
            Self::FlashDecodeMerge => "hephaestus-bgl-flash-decode-merge",
            Self::FlashDecodeTwoTier => "hephaestus-bgl-flash-decode-two-tier",
            Self::FlashDecodePagedTwoTier => "hephaestus-bgl-flash-decode-paged-two-tier",
            Self::ElemUnary => "hephaestus-bgl-elem-unary",
            Self::ElemBinary => "hephaestus-bgl-elem-binary",
            Self::ElemScalar => "hephaestus-bgl-elem-scalar",
        }
    }

    const fn schema(self) -> &'static [SlotKind] {
        use SlotKind::{DynUniform, Ro, Rw};
        match self {
            Self::Matmul => &[Ro, Ro, Rw, DynUniform],
            Self::RmsNorm | Self::SwiGluNone | Self::ElemBinary => &[DynUniform, Ro, Ro, Rw],
            Self::RmsNormInPlace | Self::SwiGluGate => &[DynUniform, Rw, Ro],
            Self::Rope | Self::FlashDecodeSingle => &[DynUniform, Ro, Ro, Ro, Rw],
            Self::RopeInPlace => &[DynUniform, Rw, Ro, Ro],
            Self::SwiGluUp | Self::FlashDecodeMerge | Self::ElemUnary => &[DynUniform, Ro, Rw],
            Self::SwiGluBoth => &[DynUniform, Rw],
            Self::FlashDecodePaged => &[DynUniform, Ro, Ro, Ro, Rw, Ro],
            Self::FlashDecodeTwoTier => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw],
            Self::FlashDecodePagedTwoTier => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw, Ro],
            Self::ElemScalar => &[DynUniform, Ro, DynUniform, Rw],
        }
    }
}

fn create_layout(device: &wgpu::Device, kind: DynamicLayoutKind) -> wgpu::BindGroupLayout {
    let schema = kind.schema();
    let mut entries = [wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }; MAX_SLOTS];
    for (idx, slot) in schema.iter().enumerate() {
        let binding = u32::try_from(idx).expect("invariant: schema len <= MAX_SLOTS (8)");
        let ty = match slot {
            SlotKind::Ro => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            SlotKind::Rw => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            SlotKind::DynUniform => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: None,
            },
        };
        entries[idx] = wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(kind.label()),
        entries: &entries[..schema.len()],
    })
}

struct CacheEntry {
    layout: DynamicLayoutKind,
    len: u8,
    slots: [Option<(wgpu::Buffer, u64)>; MAX_SLOTS],
    bind_group: wgpu::BindGroup,
}

impl CacheEntry {
    fn matches(&self, layout: DynamicLayoutKind, key: &[(&wgpu::Buffer, u64)]) -> bool {
        if self.layout != layout || usize::from(self.len) != key.len() {
            return false;
        }
        for (idx, &(buf, size)) in key.iter().enumerate() {
            match &self.slots[idx] {
                Some((cached_buf, cached_size)) if cached_buf == buf && *cached_size == size => {}
                _ => return false,
            }
        }
        true
    }
}

struct BindGroupCacheInner {
    sets: Vec<[Option<CacheEntry>; NUM_WAYS]>,
    cursors: [u8; NUM_SETS],
    ref_bits: [u8; NUM_SETS],
    generation: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    entries: usize,
}

impl Default for BindGroupCacheInner {
    fn default() -> Self {
        let mut sets = Vec::with_capacity(NUM_SETS);
        for _ in 0..NUM_SETS {
            sets.push([const { None }; NUM_WAYS]);
        }
        Self {
            sets,
            cursors: [0; NUM_SETS],
            ref_bits: [0; NUM_SETS],
            generation: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: 0,
        }
    }
}

/// Fixed 512-set × 4-way cache of dynamic-uniform `wgpu::BindGroup`s plus
/// per-device lazily initialized [`DynamicLayoutKind`] layouts.
pub(crate) struct BindGroupCache {
    layouts: [OnceLock<wgpu::BindGroupLayout>; DYNAMIC_LAYOUT_COUNT],
    inner: Mutex<BindGroupCacheInner>,
}

impl core::fmt::Debug for BindGroupCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let stats = self.stats();
        f.debug_struct("BindGroupCache")
            .field("hits", &stats.hits)
            .field("misses", &stats.misses)
            .field("evictions", &stats.evictions)
            .field("entries", &stats.entries)
            .finish_non_exhaustive()
    }
}

impl Default for BindGroupCache {
    fn default() -> Self {
        Self::new()
    }
}

fn hash_key(layout: DynamicLayoutKind, key: &[(&wgpu::Buffer, u64)]) -> u64 {
    let mut hasher = DefaultHasher::new();
    layout.hash(&mut hasher);
    key.len().hash(&mut hasher);
    for &(buf, size) in key {
        buf.hash(&mut hasher);
        size.hash(&mut hasher);
    }
    hasher.finish()
}

fn build_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &'static str,
    entries_key: &[(&wgpu::Buffer, Option<NonZeroU64>)],
) -> wgpu::BindGroup {
    let entries: [wgpu::BindGroupEntry<'_>; MAX_SLOTS] = core::array::from_fn(|idx| {
        let (buffer, size) = if idx < entries_key.len() {
            entries_key[idx]
        } else {
            entries_key[0]
        };
        let binding = u32::try_from(idx).expect("invariant: bind group len <= MAX_SLOTS (8)");
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size,
            }),
        }
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries[..entries_key.len()],
    })
}

impl BindGroupCache {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            layouts: [const { OnceLock::new() }; DYNAMIC_LAYOUT_COUNT],
            inner: Mutex::new(BindGroupCacheInner::default()),
        }
    }

    pub(crate) fn layout(
        &self,
        device: &wgpu::Device,
        kind: DynamicLayoutKind,
    ) -> &wgpu::BindGroupLayout {
        self.layouts[kind.index()].get_or_init(|| create_layout(device, kind))
    }

    pub(crate) fn stats(&self) -> BindGroupCacheStats {
        let inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        BindGroupCacheStats {
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
            entries: inner.entries,
        }
    }

    pub(crate) fn clear(&self) {
        let drained = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut drained = Vec::with_capacity(inner.entries);
            for set in &mut inner.sets {
                for slot in set {
                    if let Some(entry) = slot.take() {
                        drained.push(entry);
                    }
                }
            }
            inner.cursors = [0; NUM_SETS];
            inner.ref_bits = [0; NUM_SETS];
            inner.generation = inner.generation.wrapping_add(1);
            inner.entries = 0;
            drained
        };
        drop(drained);
    }

    pub(crate) fn get_or_create(
        &self,
        device: &wgpu::Device,
        kind: DynamicLayoutKind,
        label: &'static str,
        bindings: &[(&wgpu::Buffer, Option<NonZeroU64>)],
        cacheable: bool,
    ) -> wgpu::BindGroup {
        debug_assert!(!bindings.is_empty() && bindings.len() <= MAX_SLOTS);
        debug_assert_eq!(bindings.len(), kind.schema().len());

        let layout = self.layout(device, kind);
        if !cacheable {
            return build_bind_group(device, layout, label, bindings);
        }

        let mut key_buf: [(&wgpu::Buffer, u64); MAX_SLOTS] = [(bindings[0].0, 0); MAX_SLOTS];
        for (idx, &(buf, size)) in bindings.iter().enumerate() {
            key_buf[idx] = (buf, size.map_or(0, NonZeroU64::get));
        }
        let key = &key_buf[..bindings.len()];
        let h = hash_key(kind, key);
        #[allow(clippy::cast_possible_truncation)]
        let set_idx = ((h ^ (h >> 32)) as usize) & (NUM_SETS - 1);

        let observed_gen = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((way, bg)) =
                inner.sets[set_idx]
                    .iter()
                    .enumerate()
                    .find_map(|(way, slot)| {
                        let entry = slot.as_ref()?;
                        entry
                            .matches(kind, key)
                            .then(|| (way, entry.bind_group.clone()))
                    })
            {
                inner.ref_bits[set_idx] |= 1_u8 << way;
                inner.hits = inner.hits.saturating_add(1);
                return bg;
            }
            inner.misses = inner.misses.saturating_add(1);
            inner.generation
        };

        let bind_group = build_bind_group(device, layout, label, bindings);
        let mut slots = [const { None }; MAX_SLOTS];
        for (idx, &(buf, size)) in key.iter().enumerate() {
            slots[idx] = Some((buf.clone(), size));
        }
        let candidate = CacheEntry {
            layout: kind,
            len: u8::try_from(bindings.len()).expect("invariant: bind group len <= MAX_SLOTS (8)"),
            slots,
            bind_group: bind_group.clone(),
        };

        let (winner, dropped) = {
            let mut inner = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.generation == observed_gen {
                let mut existing = None;
                for (way, entry) in inner.sets[set_idx].iter().enumerate() {
                    if let Some(e) = entry
                        && e.matches(kind, key)
                    {
                        existing = Some((way, e.bind_group.clone()));
                        break;
                    }
                }
                if let Some((way, bg)) = existing {
                    inner.ref_bits[set_idx] |= 1_u8 << way;
                    (bg, Some(candidate))
                } else if let Some(empty_idx) = inner.sets[set_idx].iter().position(Option::is_none)
                {
                    inner.sets[set_idx][empty_idx] = Some(candidate);
                    inner.ref_bits[set_idx] |= 1_u8 << empty_idx;
                    inner.entries = inner.entries.saturating_add(1);
                    (bind_group, None)
                } else {
                    let mut hand = usize::from(inner.cursors[set_idx]);
                    let victim = loop {
                        let bit = 1_u8 << hand;
                        if (inner.ref_bits[set_idx] & bit) == 0 {
                            break hand;
                        }
                        inner.ref_bits[set_idx] &= !bit;
                        hand = (hand + 1) & 3;
                    };
                    inner.cursors[set_idx] =
                        u8::try_from((victim + 1) & 3).expect("invariant: victim < 4");
                    inner.ref_bits[set_idx] |= 1_u8 << victim;
                    inner.evictions = inner.evictions.saturating_add(1);
                    let evicted = inner.sets[set_idx][victim].replace(candidate);
                    (bind_group, evicted)
                }
            } else {
                // If `clear()` ran while we were building the bind group outside
                // the lock, do not re-insert potentially stale/evicted buffer handles.
                (bind_group, Some(candidate))
            }
        };
        drop(dropped);
        winner
    }
}

impl WgpuDevice {
    /// Return the lazily initialized explicit dynamic-uniform layout for `kind`.
    #[inline]
    pub(crate) fn dynamic_bind_group_layout(
        &self,
        kind: DynamicLayoutKind,
    ) -> &wgpu::BindGroupLayout {
        self.bind_group_cache.layout(self.inner(), kind)
    }

    /// Retrieve a cached dynamic-offset `wgpu::BindGroup`, or create one without
    /// caching when `cacheable` is `false` (e.g. unbatched pooled uniforms).
    #[inline]
    pub(crate) fn cached_dynamic_bind_group(
        &self,
        kind: DynamicLayoutKind,
        label: &'static str,
        bindings: &[(&wgpu::Buffer, Option<NonZeroU64>)],
        cacheable: bool,
    ) -> wgpu::BindGroup {
        self.bind_group_cache
            .get_or_create(self.inner(), kind, label, bindings, cacheable)
    }

    /// Snapshot current telemetry counters for the dynamic-offset bind-group cache.
    ///
    /// Note: cached bind groups retain strong `wgpu::Buffer` handles (up to
    /// 2,048 entries). Call [`Self::clear_bind_group_cache`] at model or phase
    /// boundaries to release memory eagerly.
    #[must_use]
    #[inline]
    pub fn bind_group_cache_stats(&self) -> BindGroupCacheStats {
        self.bind_group_cache.stats()
    }

    /// Drop every cached dynamic-offset `wgpu::BindGroup` so retained slab or
    /// arena buffers are released promptly.
    ///
    /// Safe to call at model or phase boundaries; subsequent dispatches rebuild
    /// bind groups lazily on demand. Also invoked automatically by
    /// [`Self::drain_storage_pool`], [`Self::clear_transient_pools`], and when
    /// storage slab recycling evicts idle slabs past the byte cap.
    #[inline]
    pub fn clear_bind_group_cache(&self) {
        self.bind_group_cache.clear();
    }
}
