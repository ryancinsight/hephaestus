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
//! Lock discipline: shard mutexes are never held across
//! `wgpu::Device::create_bind_group` or across dropping evicted/racing/drained entries.

use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::{LockResult, Mutex, MutexGuard, OnceLock};

use smallvec::SmallVec;

use super::device::WgpuDevice;

const NUM_SHARDS: usize = 8;
const SHARD_SHIFT: u32 = NUM_SHARDS.trailing_zeros();
const SETS_PER_SHARD: usize = 128;
const NUM_WAYS: usize = 8;
const MAX_SLOTS: usize = 10;
const CANONICAL_LAYOUT_COUNT: usize = 25;

const _: () = assert!(NUM_SHARDS.is_power_of_two());
const _: () = assert!(SETS_PER_SHARD.is_power_of_two());
const _: () = assert!(NUM_WAYS == 8);

/// Snapshot of [`WgpuDevice`]'s dynamic-offset bind-group cache telemetry.
///
/// Cached bind groups retain strong `wgpu::Buffer` handles (up to 8,192 entries)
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
    /// `[dyn_uniform, ro, ro, ro, rw]` for fused Quest block selection and Stage 1.
    QuestSelectFused = 17,
    /// `[dyn_uniform, ro, rw]` for 2-stage Quest block selection Stage 2.
    QuestSelectStage2 = 18,
    /// `[dyn_uniform, dyn_uniform, rw, ro, rw]` for 1-state stateful updates (e.g. SGD).
    StatefulUpdate1 = 19,
    /// `[dyn_uniform, dyn_uniform, rw, ro, rw, rw]` for 2-state stateful updates (e.g. Adam/AdamW).
    StatefulUpdate2 = 20,
    /// `[dyn_uniform, ro, ro, ro, rw]` for Q4 group-64 quantized matmul / GEMV.
    Q4Matmul = 21,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw]` for fused Q4 Gate+Up+SwiGLU projection.
    Q4GateUpSwiGlu = 22,
    /// `[dyn_uniform, ro, ro, ro, rw, rw]` for out-of-place fused ResidualAdd + RMSNorm.
    RmsNormResidual = 23,
    /// `[dyn_uniform, rw, ro, ro, rw]` for in-place (`out_sum` aliases `x` or `residual`) ResidualAdd + RMSNorm.
    RmsNormResidualInPlace = 24,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw, rw, rw]` for fused QK-Norm + RoPE + KV-cache write.
    QkNormRopeKvWrite = 25,
    /// `[dyn_uniform, ro, ro, ro, ro, rw]` for fused MoH router head-weight generation.
    MohRouterWeights = 26,
    /// `[dyn_uniform, ro, ro, ro, ro, rw, rw]` for fused sparse top-K router.
    SparseRouterTopK = 27,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, ro, rw]` for indexed quantized MoE Gate+Up+SwiGLU.
    MoeGateUpSwiGluIndexed = 28,
    /// `[dyn_uniform, ro3, rw6]` for zero-D2H SparseMoL halting step.
    MolHaltStep = 29,
    /// `[dyn_uniform, ro4, rw3]` for zero-D2H SparseMoD token routing.
    ModRouteTokens = 30,
    /// `[dyn_uniform, ro7, rw]` for bottleneck-MLP MoH router weights.
    MohRouterMlpWeights = 31,
    /// `[dyn_uniform, ro7, rw2]` for bottleneck-MLP sparse top-K router.
    SparseRouterMlpTopK = 32,
    /// `[dyn_uniform, rw5]` for device-side MoL state initialization.
    InitMolState = 33,
    /// `[dyn_uniform, rw, ro3]` for in-place fused Q-RMSNorm + RoPE.
    QNormRopeInPlace = 34,
}

/// Deduplicated canonical binding schemas shared by [`DynamicLayoutKind`] variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
enum CanonicalLayoutKind {
    /// `[ro, ro, rw, dyn_uniform]` — matmul / GEMV / batched matmul.
    Matmul = 0,
    /// `[dyn_uniform, ro, ro, rw]` — RMSNorm, SwiGLU (no alias), binary elementwise.
    DynRoRoRw = 1,
    /// `[dyn_uniform, rw, ro]` — in-place RMSNorm, SwiGLU (gate alias).
    DynRwRo = 2,
    /// `[dyn_uniform, ro, ro, ro, rw]` — RoPE, Flash-Decoding single, Quest fused.
    DynRoRoRoRw = 3,
    /// `[dyn_uniform, rw, ro, ro]` — in-place RoPE.
    DynRwRoRo = 4,
    /// `[dyn_uniform, ro, rw]` — SwiGLU (up alias), Flash-Decoding merge, unary elementwise, Quest stage 2.
    DynRoRw = 5,
    /// `[dyn_uniform, rw]` — SwiGLU (both aliased).
    DynRw = 6,
    /// `[dyn_uniform, ro, ro, ro, rw, ro]` — Flash-Decoding paged single.
    DynRoRoRoRwRo = 7,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw]` — Flash-Decoding two-tier single.
    DynRo5Rw = 8,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw, ro]` — Flash-Decoding paged two-tier single.
    DynRo5RwRo = 9,
    /// `[dyn_uniform, ro, dyn_uniform, rw]` — scalar elementwise.
    DynRoDynRw = 10,
    /// `[dyn_uniform, dyn_uniform, rw, ro, rw]` — 1-state stateful parameter update.
    Dyn2RwRoRw = 11,
    /// `[dyn_uniform, dyn_uniform, rw, ro, rw, rw]` — 2-state stateful parameter update.
    Dyn2RwRoRw2 = 12,
    /// `[dyn_uniform, ro, ro, ro, rw, rw]` — fused out-of-place ResidualAdd + RMSNorm.
    DynRo3Rw2 = 13,
    /// `[dyn_uniform, rw, ro, ro, rw]` — fused in-place ResidualAdd + RMSNorm.
    DynRwRo2Rw = 14,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, rw, rw, rw]` — fused QK-Norm + RoPE + KV-cache write.
    DynRo5Rw3 = 15,
    /// `[dyn_uniform, ro, ro, ro, ro, rw]` — fused MoH router weights.
    DynRo4Rw = 16,
    /// `[dyn_uniform, ro, ro, ro, ro, rw, rw]` — fused sparse top-K router.
    DynRo4Rw2 = 17,
    /// `[dyn_uniform, ro, ro, ro, ro, ro, ro, rw]` — indexed quantized MoE Gate+Up+SwiGLU.
    DynRo6Rw = 18,
    /// `[dyn_uniform, ro3, rw6]` — zero-D2H SparseMoL halting step.
    DynRo3Rw6 = 19,
    /// `[dyn_uniform, ro4, rw3]` — zero-D2H SparseMoD token routing.
    DynRo4Rw3 = 20,
    /// `[dyn_uniform, ro7, rw]` — bottleneck-MLP MoH router weights.
    DynRo7Rw = 21,
    /// `[dyn_uniform, ro7, rw2]` — bottleneck-MLP sparse top-K router.
    DynRo7Rw2 = 22,
    /// `[dyn_uniform, rw5]` — device-side MoL state initialization.
    DynRw5 = 23,
    /// `[dyn_uniform, rw, ro3]` — in-place fused Q-RMSNorm + RoPE.
    DynRwRo3 = 24,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotKind {
    Ro,
    Rw,
    DynUniform,
}

impl CanonicalLayoutKind {
    const fn index(self) -> usize {
        self as usize
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Matmul => "hephaestus-bgl-matmul",
            Self::DynRoRoRw => "hephaestus-bgl-dyn-ro-ro-rw",
            Self::DynRwRo => "hephaestus-bgl-dyn-rw-ro",
            Self::DynRoRoRoRw => "hephaestus-bgl-dyn-ro-ro-ro-rw",
            Self::DynRwRoRo => "hephaestus-bgl-dyn-rw-ro-ro",
            Self::DynRoRw => "hephaestus-bgl-dyn-ro-rw",
            Self::DynRw => "hephaestus-bgl-dyn-rw",
            Self::DynRoRoRoRwRo => "hephaestus-bgl-dyn-ro-ro-ro-rw-ro",
            Self::DynRo5Rw => "hephaestus-bgl-dyn-ro5-rw",
            Self::DynRo5RwRo => "hephaestus-bgl-dyn-ro5-rw-ro",
            Self::DynRoDynRw => "hephaestus-bgl-dyn-ro-dyn-rw",
            Self::Dyn2RwRoRw => "hephaestus-bgl-dyn2-rw-ro-rw",
            Self::Dyn2RwRoRw2 => "hephaestus-bgl-dyn2-rw-ro-rw2",
            Self::DynRo3Rw2 => "hephaestus-bgl-dyn-ro3-rw2",
            Self::DynRwRo2Rw => "hephaestus-bgl-dyn-rw-ro2-rw",
            Self::DynRo5Rw3 => "hephaestus-bgl-dyn-ro5-rw3",
            Self::DynRo4Rw => "hephaestus-bgl-dyn-ro4-rw",
            Self::DynRo4Rw2 => "hephaestus-bgl-dyn-ro4-rw2",
            Self::DynRo6Rw => "hephaestus-bgl-dyn-ro6-rw",
            Self::DynRo3Rw6 => "hephaestus-bgl-dyn-ro3-rw6",
            Self::DynRo4Rw3 => "hephaestus-bgl-dyn-ro4-rw3",
            Self::DynRo7Rw => "hephaestus-bgl-dyn-ro7-rw",
            Self::DynRo7Rw2 => "hephaestus-bgl-dyn-ro7-rw2",
            Self::DynRw5 => "hephaestus-bgl-dyn-rw5",
            Self::DynRwRo3 => "hephaestus-bgl-dyn-rw-ro3",
        }
    }

    const fn schema(self) -> &'static [SlotKind] {
        use SlotKind::{DynUniform, Ro, Rw};
        match self {
            Self::Matmul => &[Ro, Ro, Rw, DynUniform],
            Self::DynRoRoRw => &[DynUniform, Ro, Ro, Rw],
            Self::DynRwRo => &[DynUniform, Rw, Ro],
            Self::DynRoRoRoRw => &[DynUniform, Ro, Ro, Ro, Rw],
            Self::DynRwRoRo => &[DynUniform, Rw, Ro, Ro],
            Self::DynRoRw => &[DynUniform, Ro, Rw],
            Self::DynRw => &[DynUniform, Rw],
            Self::DynRoRoRoRwRo => &[DynUniform, Ro, Ro, Ro, Rw, Ro],
            Self::DynRo5Rw => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw],
            Self::DynRo5RwRo => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw, Ro],
            Self::DynRoDynRw => &[DynUniform, Ro, DynUniform, Rw],
            Self::Dyn2RwRoRw => &[DynUniform, DynUniform, Rw, Ro, Rw],
            Self::Dyn2RwRoRw2 => &[DynUniform, DynUniform, Rw, Ro, Rw, Rw],
            Self::DynRo3Rw2 => &[DynUniform, Ro, Ro, Ro, Rw, Rw],
            Self::DynRwRo2Rw => &[DynUniform, Rw, Ro, Ro, Rw],
            Self::DynRo5Rw3 => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw, Rw, Rw],
            Self::DynRo4Rw => &[DynUniform, Ro, Ro, Ro, Ro, Rw],
            Self::DynRo4Rw2 => &[DynUniform, Ro, Ro, Ro, Ro, Rw, Rw],
            Self::DynRo6Rw => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Ro, Rw],
            Self::DynRo3Rw6 => &[DynUniform, Ro, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw],
            Self::DynRo4Rw3 => &[DynUniform, Ro, Ro, Ro, Ro, Rw, Rw, Rw],
            Self::DynRo7Rw => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Rw],
            Self::DynRo7Rw2 => &[DynUniform, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Rw, Rw],
            Self::DynRw5 => &[DynUniform, Rw, Rw, Rw, Rw, Rw],
            Self::DynRwRo3 => &[DynUniform, Rw, Ro, Ro, Ro],
        }
    }
}

impl DynamicLayoutKind {
    const fn canonical(self) -> CanonicalLayoutKind {
        match self {
            Self::Matmul => CanonicalLayoutKind::Matmul,
            Self::RmsNorm | Self::SwiGluNone | Self::ElemBinary => CanonicalLayoutKind::DynRoRoRw,
            Self::RmsNormInPlace | Self::SwiGluGate => CanonicalLayoutKind::DynRwRo,
            Self::Rope | Self::FlashDecodeSingle | Self::QuestSelectFused | Self::Q4Matmul => {
                CanonicalLayoutKind::DynRoRoRoRw
            }
            Self::RopeInPlace => CanonicalLayoutKind::DynRwRoRo,
            Self::SwiGluUp | Self::FlashDecodeMerge | Self::ElemUnary | Self::QuestSelectStage2 => {
                CanonicalLayoutKind::DynRoRw
            }
            Self::SwiGluBoth => CanonicalLayoutKind::DynRw,
            Self::FlashDecodePaged => CanonicalLayoutKind::DynRoRoRoRwRo,
            Self::FlashDecodeTwoTier | Self::Q4GateUpSwiGlu => CanonicalLayoutKind::DynRo5Rw,
            Self::FlashDecodePagedTwoTier => CanonicalLayoutKind::DynRo5RwRo,
            Self::ElemScalar => CanonicalLayoutKind::DynRoDynRw,
            Self::StatefulUpdate1 => CanonicalLayoutKind::Dyn2RwRoRw,
            Self::StatefulUpdate2 => CanonicalLayoutKind::Dyn2RwRoRw2,
            Self::RmsNormResidual => CanonicalLayoutKind::DynRo3Rw2,
            Self::RmsNormResidualInPlace => CanonicalLayoutKind::DynRwRo2Rw,
            Self::QkNormRopeKvWrite => CanonicalLayoutKind::DynRo5Rw3,
            Self::MohRouterWeights => CanonicalLayoutKind::DynRo4Rw,
            Self::SparseRouterTopK => CanonicalLayoutKind::DynRo4Rw2,
            Self::MoeGateUpSwiGluIndexed => CanonicalLayoutKind::DynRo6Rw,
            Self::MolHaltStep => CanonicalLayoutKind::DynRo3Rw6,
            Self::ModRouteTokens => CanonicalLayoutKind::DynRo4Rw3,
            Self::MohRouterMlpWeights => CanonicalLayoutKind::DynRo7Rw,
            Self::SparseRouterMlpTopK => CanonicalLayoutKind::DynRo7Rw2,
            Self::InitMolState => CanonicalLayoutKind::DynRw5,
            Self::QNormRopeInPlace => CanonicalLayoutKind::DynRwRo3,
        }
    }

    const fn schema(self) -> &'static [SlotKind] {
        self.canonical().schema()
    }
}

fn create_layout(device: &wgpu::Device, kind: CanonicalLayoutKind) -> wgpu::BindGroupLayout {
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
        let binding = u32::try_from(idx).expect("invariant: schema len <= MAX_SLOTS (10)");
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
    key_hash: u64,
    layout: CanonicalLayoutKind,
    len: u8,
    slots: [Option<(wgpu::Buffer, u64)>; MAX_SLOTS],
    bind_group: wgpu::BindGroup,
}

impl CacheEntry {
    #[inline]
    fn matches(
        &self,
        key_hash: u64,
        layout: CanonicalLayoutKind,
        key: &[(&wgpu::Buffer, u64)],
    ) -> bool {
        if self.key_hash != key_hash || self.layout != layout || usize::from(self.len) != key.len()
        {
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

struct BindGroupShard {
    sets: Vec<[Option<CacheEntry>; NUM_WAYS]>,
    /// 128-bit bitmask of sets currently holding at least one entry, letting
    /// `clear` and `evict_buffer_refs` skip empty sets in O(1).
    occupied_sets: [u64; SETS_PER_SHARD / 64],
    /// Per-set 8-bit occupancy mask (bit `way` is 1 iff `sets[set_idx][way]` is `Some`).
    way_occupied: [u8; SETS_PER_SHARD],
    /// Compact 16-bit hash fingerprints per way so lookups reject non-matching
    /// ways without loading 300-byte `CacheEntry` cache lines.
    way_tags: [[u16; NUM_WAYS]; SETS_PER_SHARD],
    cursors: [u8; SETS_PER_SHARD],
    ref_bits: [u8; SETS_PER_SHARD],
    generation: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    entries: usize,
}

impl Default for BindGroupShard {
    fn default() -> Self {
        Self {
            sets: Vec::new(),
            occupied_sets: [0; SETS_PER_SHARD / 64],
            way_occupied: [0; SETS_PER_SHARD],
            way_tags: [[0; NUM_WAYS]; SETS_PER_SHARD],
            cursors: [0; SETS_PER_SHARD],
            ref_bits: [0; SETS_PER_SHARD],
            generation: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: 0,
        }
    }
}

impl BindGroupShard {
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    const fn tag_of(key_hash: u64) -> u16 {
        (key_hash >> 48) as u16
    }

    /// Lazily allocate the shard's set table on first insertion so cold devices
    /// do not pay ~2 MiB up front before any cached bind group is created.
    fn ensure_sets(&mut self) {
        if self.sets.is_empty() {
            let mut sets = Vec::with_capacity(SETS_PER_SHARD);
            for _ in 0..SETS_PER_SHARD {
                sets.push([const { None }; NUM_WAYS]);
            }
            self.sets = sets;
        }
    }

    #[inline]
    fn mark_way_occupied(&mut self, set_idx: usize, way: usize, tag: u16) {
        self.way_occupied[set_idx] |= 1_u8 << way;
        self.way_tags[set_idx][way] = tag;
        self.occupied_sets[set_idx >> 6] |= 1_u64 << (set_idx & 63);
    }

    #[inline]
    fn find_matching_way(
        &self,
        set_idx: usize,
        key_hash: u64,
        canonical: CanonicalLayoutKind,
        key: &[(&wgpu::Buffer, u64)],
    ) -> Option<(usize, wgpu::BindGroup)> {
        let mut occ = self.way_occupied[set_idx];
        if occ == 0 {
            return None;
        }
        let tag = Self::tag_of(key_hash);
        let tags = &self.way_tags[set_idx];
        let set = &self.sets[set_idx];
        while occ != 0 {
            let way = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            if tags[way] == tag
                && let Some(entry) = set[way].as_ref()
                && entry.matches(key_hash, canonical, key)
            {
                return Some((way, entry.bind_group.clone()));
            }
        }
        None
    }

    /// Select a victim way in `set_idx` using 8-way second-chance CLOCK.
    ///
    /// Guaranteed to terminate in at most `NUM_WAYS + 1` (= 9) checks because
    /// every iteration that does not break clears one set bit of `ref_bits`.
    fn clock_select_victim(&mut self, set_idx: usize) -> usize {
        let mut hand = usize::from(self.cursors[set_idx]);
        let victim = loop {
            let bit = 1_u8 << hand;
            if (self.ref_bits[set_idx] & bit) == 0 {
                break hand;
            }
            self.ref_bits[set_idx] &= !bit;
            hand = (hand + 1) & 7;
        };
        self.cursors[set_idx] = u8::try_from((victim + 1) & 7).expect("invariant: victim < 8");
        self.ref_bits[set_idx] |= 1_u8 << victim;
        victim
    }
}

#[inline]
fn hash_to_shard_and_set(h: u64) -> (usize, usize) {
    #[allow(clippy::cast_possible_truncation)]
    let folded = (h ^ (h >> 32)) as usize;
    let shard_idx = folded & (NUM_SHARDS - 1);
    let set_idx = (folded >> SHARD_SHIFT) & (SETS_PER_SHARD - 1);
    (shard_idx, set_idx)
}

#[repr(align(64))]
struct AlignedBindGroupShard(Mutex<BindGroupShard>);

impl AlignedBindGroupShard {
    fn new() -> Self {
        Self(Mutex::new(BindGroupShard::default()))
    }

    #[inline]
    fn lock(&self) -> LockResult<MutexGuard<'_, BindGroupShard>> {
        self.0.lock()
    }
}

/// Fixed 8-shard × 128-set × 8-way (8,192-entry) cache of dynamic-uniform
/// `wgpu::BindGroup`s plus per-device lazily initialized deduplicated
/// [`CanonicalLayoutKind`] layouts.
pub(crate) struct BindGroupCache {
    layouts: [OnceLock<wgpu::BindGroupLayout>; CANONICAL_LAYOUT_COUNT],
    shards: [AlignedBindGroupShard; NUM_SHARDS],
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

struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    const fn new() -> Self {
        Self(0)
    }

    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z ^= z >> 33;
        z = z.wrapping_mul(0xff51_afd7_ed55_8ccd);
        z ^= z >> 33;
        z = z.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        z ^ (z >> 33)
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let (chunk, rest) = bytes.split_at(8);
            let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte slice"));
            self.mix(word);
            bytes = rest;
        }
        if bytes.len() >= 4 {
            let (chunk, rest) = bytes.split_at(4);
            let word = u32::from_ne_bytes(chunk.try_into().expect("4-byte slice"));
            self.mix(u64::from(word));
            bytes = rest;
        }
        if bytes.len() >= 2 {
            let (chunk, rest) = bytes.split_at(2);
            let word = u16::from_ne_bytes(chunk.try_into().expect("2-byte slice"));
            self.mix(u64::from(word));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.mix(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

fn hash_key(layout: CanonicalLayoutKind, key: &[(&wgpu::Buffer, u64)]) -> u64 {
    let mut hasher = FxHasher::new();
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
        let binding = u32::try_from(idx).expect("invariant: bind group len <= MAX_SLOTS (10)");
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
            layouts: [const { OnceLock::new() }; CANONICAL_LAYOUT_COUNT],
            shards: core::array::from_fn(|_| AlignedBindGroupShard::new()),
        }
    }

    pub(crate) fn layout(
        &self,
        device: &wgpu::Device,
        kind: DynamicLayoutKind,
    ) -> &wgpu::BindGroupLayout {
        let canonical = kind.canonical();
        self.layouts[canonical.index()].get_or_init(|| create_layout(device, canonical))
    }

    pub(crate) fn stats(&self) -> BindGroupCacheStats {
        let mut total = BindGroupCacheStats::default();
        for shard in &self.shards {
            let inner = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            total.hits = total.hits.saturating_add(inner.hits);
            total.misses = total.misses.saturating_add(inner.misses);
            total.evictions = total.evictions.saturating_add(inner.evictions);
            total.entries = total.entries.saturating_add(inner.entries);
        }
        total
    }

    pub(crate) fn clear(&self) {
        for shard in &self.shards {
            let drained = {
                let mut inner = shard
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner.generation = inner.generation.wrapping_add(1);
                if inner.entries == 0 {
                    if !inner.sets.is_empty() {
                        inner.cursors = [0; SETS_PER_SHARD];
                        inner.ref_bits = [0; SETS_PER_SHARD];
                    }
                    Vec::new()
                } else {
                    let mut local = Vec::with_capacity(inner.entries);
                    for word_idx in 0..inner.occupied_sets.len() {
                        let mut word = inner.occupied_sets[word_idx];
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let set_idx = (word_idx << 6) + bit;
                            let mut ways = inner.way_occupied[set_idx];
                            inner.way_occupied[set_idx] = 0;
                            while ways != 0 {
                                let way = ways.trailing_zeros() as usize;
                                ways &= ways - 1;
                                if let Some(entry) = inner.sets[set_idx][way].take() {
                                    local.push(entry);
                                }
                            }
                        }
                        inner.occupied_sets[word_idx] = 0;
                    }
                    inner.cursors = [0; SETS_PER_SHARD];
                    inner.ref_bits = [0; SETS_PER_SHARD];
                    inner.entries = 0;
                    local
                }
            };
            drop(drained);
        }
    }

    /// Selectively remove only cached bind groups referencing any buffer in
    /// `victims`, bumping shard generations so concurrent misses cannot
    /// re-insert stale handles to evicted slabs while keeping all unaffected
    /// entries hot.
    pub(crate) fn evict_buffers(&self, victims: &[wgpu::Buffer]) {
        if victims.is_empty() {
            return;
        }
        let refs: SmallVec<[&wgpu::Buffer; 8]> = victims.iter().collect();
        self.evict_buffer_refs(&refs);
    }

    /// Selectively remove only cached bind groups referencing any buffer in
    /// `victims`, bumping shard generations so concurrent misses cannot
    /// re-insert stale handles while keeping all unaffected entries hot.
    pub(crate) fn evict_buffer_refs(&self, victims: &[&wgpu::Buffer]) {
        if victims.is_empty() {
            return;
        }
        for shard in &self.shards {
            let removed = {
                let mut inner = shard
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner.generation = inner.generation.wrapping_add(1);
                if inner.entries == 0 {
                    Vec::new()
                } else {
                    let BindGroupShard {
                        sets,
                        occupied_sets,
                        way_occupied,
                        ref_bits,
                        entries,
                        ..
                    } = &mut *inner;
                    let mut local = Vec::new();
                    for (word_idx, occupied_word) in occupied_sets.iter_mut().enumerate() {
                        let mut word = *occupied_word;
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let set_idx = (word_idx << 6) + bit;
                            let mut ways = way_occupied[set_idx];
                            while ways != 0 {
                                let way = ways.trailing_zeros() as usize;
                                ways &= ways - 1;
                                let slot = &mut sets[set_idx][way];
                                let matches_victim = slot.as_ref().is_some_and(|entry| {
                                    entry.slots[..usize::from(entry.len)]
                                        .iter()
                                        .flatten()
                                        .any(|(buf, _)| victims.contains(&buf))
                                });
                                if matches_victim && let Some(entry) = slot.take() {
                                    ref_bits[set_idx] &= !(1_u8 << way);
                                    way_occupied[set_idx] &= !(1_u8 << way);
                                    *entries = entries.saturating_sub(1);
                                    local.push(entry);
                                }
                            }
                            if way_occupied[set_idx] == 0 {
                                *occupied_word &= !(1_u64 << bit);
                            }
                            if *entries == 0 {
                                break;
                            }
                        }
                        if *entries == 0 {
                            break;
                        }
                    }
                    local
                }
            };
            drop(removed);
        }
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

        let canonical = kind.canonical();
        let layout =
            self.layouts[canonical.index()].get_or_init(|| create_layout(device, canonical));
        if !cacheable {
            return build_bind_group(device, layout, label, bindings);
        }

        let mut key_buf: [(&wgpu::Buffer, u64); MAX_SLOTS] = [(bindings[0].0, 0); MAX_SLOTS];
        for (idx, &(buf, size)) in bindings.iter().enumerate() {
            key_buf[idx] = (buf, size.map_or(0, NonZeroU64::get));
        }
        let key = &key_buf[..bindings.len()];
        let key_hash = hash_key(canonical, key);
        let (shard_idx, set_idx) = hash_to_shard_and_set(key_hash);
        let shard = &self.shards[shard_idx];

        let observed_gen = {
            let mut inner = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((way, bg)) = inner.find_matching_way(set_idx, key_hash, canonical, key) {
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
            key_hash,
            layout: canonical,
            len: u8::try_from(bindings.len()).expect("invariant: bind group len <= MAX_SLOTS (10)"),
            slots,
            bind_group: bind_group.clone(),
        };

        let (winner, dropped) = {
            let mut inner = shard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if inner.generation == observed_gen {
                inner.ensure_sets();
                if let Some((way, bg)) = inner.find_matching_way(set_idx, key_hash, canonical, key)
                {
                    inner.ref_bits[set_idx] |= 1_u8 << way;
                    (bg, Some(candidate))
                } else {
                    let occ = inner.way_occupied[set_idx];
                    let tag = BindGroupShard::tag_of(key_hash);
                    if occ == u8::MAX {
                        let victim = inner.clock_select_victim(set_idx);
                        inner.evictions = inner.evictions.saturating_add(1);
                        inner.way_tags[set_idx][victim] = tag;
                        let evicted = inner.sets[set_idx][victim].replace(candidate);
                        (bind_group, evicted)
                    } else {
                        let empty_idx = (!occ).trailing_zeros() as usize;
                        inner.sets[set_idx][empty_idx] = Some(candidate);
                        inner.mark_way_occupied(set_idx, empty_idx, tag);
                        inner.ref_bits[set_idx] |= 1_u8 << empty_idx;
                        inner.entries = inner.entries.saturating_add(1);
                        (bind_group, None)
                    }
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
    /// 8,192 entries). Call [`Self::clear_bind_group_cache`] at model or phase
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

    /// Selectively evict cached dynamic-offset `wgpu::BindGroup` entries that
    /// reference any buffer in `buffers`, releasing their retained GPU handles
    /// without disturbing unrelated hot cache entries.
    ///
    /// Intended for callers that manage persistent non-pooled GPU workspaces
    /// (such as KV caches or model weight sets) and need to reclaim VRAM
    /// promptly on resize or drop.
    #[inline]
    pub fn evict_bind_group_cache_buffers(&self, buffers: &[&wgpu::Buffer]) {
        self.bind_group_cache.evict_buffer_refs(buffers);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_layout_mapping_matches_every_dynamic_schema() {
        use SlotKind::{DynUniform, Ro, Rw};
        let cases: &[(DynamicLayoutKind, CanonicalLayoutKind, &[SlotKind])] = &[
            (
                DynamicLayoutKind::Matmul,
                CanonicalLayoutKind::Matmul,
                &[Ro, Ro, Rw, DynUniform],
            ),
            (
                DynamicLayoutKind::RmsNorm,
                CanonicalLayoutKind::DynRoRoRw,
                &[DynUniform, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::SwiGluNone,
                CanonicalLayoutKind::DynRoRoRw,
                &[DynUniform, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::ElemBinary,
                CanonicalLayoutKind::DynRoRoRw,
                &[DynUniform, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::RmsNormInPlace,
                CanonicalLayoutKind::DynRwRo,
                &[DynUniform, Rw, Ro],
            ),
            (
                DynamicLayoutKind::SwiGluGate,
                CanonicalLayoutKind::DynRwRo,
                &[DynUniform, Rw, Ro],
            ),
            (
                DynamicLayoutKind::Rope,
                CanonicalLayoutKind::DynRoRoRoRw,
                &[DynUniform, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::FlashDecodeSingle,
                CanonicalLayoutKind::DynRoRoRoRw,
                &[DynUniform, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::RopeInPlace,
                CanonicalLayoutKind::DynRwRoRo,
                &[DynUniform, Rw, Ro, Ro],
            ),
            (
                DynamicLayoutKind::SwiGluUp,
                CanonicalLayoutKind::DynRoRw,
                &[DynUniform, Ro, Rw],
            ),
            (
                DynamicLayoutKind::FlashDecodeMerge,
                CanonicalLayoutKind::DynRoRw,
                &[DynUniform, Ro, Rw],
            ),
            (
                DynamicLayoutKind::ElemUnary,
                CanonicalLayoutKind::DynRoRw,
                &[DynUniform, Ro, Rw],
            ),
            (
                DynamicLayoutKind::SwiGluBoth,
                CanonicalLayoutKind::DynRw,
                &[DynUniform, Rw],
            ),
            (
                DynamicLayoutKind::FlashDecodePaged,
                CanonicalLayoutKind::DynRoRoRoRwRo,
                &[DynUniform, Ro, Ro, Ro, Rw, Ro],
            ),
            (
                DynamicLayoutKind::FlashDecodeTwoTier,
                CanonicalLayoutKind::DynRo5Rw,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::FlashDecodePagedTwoTier,
                CanonicalLayoutKind::DynRo5RwRo,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw, Ro],
            ),
            (
                DynamicLayoutKind::ElemScalar,
                CanonicalLayoutKind::DynRoDynRw,
                &[DynUniform, Ro, DynUniform, Rw],
            ),
            (
                DynamicLayoutKind::QuestSelectFused,
                CanonicalLayoutKind::DynRoRoRoRw,
                &[DynUniform, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::QuestSelectStage2,
                CanonicalLayoutKind::DynRoRw,
                &[DynUniform, Ro, Rw],
            ),
            (
                DynamicLayoutKind::StatefulUpdate1,
                CanonicalLayoutKind::Dyn2RwRoRw,
                &[DynUniform, DynUniform, Rw, Ro, Rw],
            ),
            (
                DynamicLayoutKind::StatefulUpdate2,
                CanonicalLayoutKind::Dyn2RwRoRw2,
                &[DynUniform, DynUniform, Rw, Ro, Rw, Rw],
            ),
            (
                DynamicLayoutKind::Q4Matmul,
                CanonicalLayoutKind::DynRoRoRoRw,
                &[DynUniform, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::Q4GateUpSwiGlu,
                CanonicalLayoutKind::DynRo5Rw,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::RmsNormResidual,
                CanonicalLayoutKind::DynRo3Rw2,
                &[DynUniform, Ro, Ro, Ro, Rw, Rw],
            ),
            (
                DynamicLayoutKind::RmsNormResidualInPlace,
                CanonicalLayoutKind::DynRwRo2Rw,
                &[DynUniform, Rw, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::QkNormRopeKvWrite,
                CanonicalLayoutKind::DynRo5Rw3,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Rw, Rw, Rw],
            ),
            (
                DynamicLayoutKind::MohRouterWeights,
                CanonicalLayoutKind::DynRo4Rw,
                &[DynUniform, Ro, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::SparseRouterTopK,
                CanonicalLayoutKind::DynRo4Rw2,
                &[DynUniform, Ro, Ro, Ro, Ro, Rw, Rw],
            ),
            (
                DynamicLayoutKind::MoeGateUpSwiGluIndexed,
                CanonicalLayoutKind::DynRo6Rw,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::MolHaltStep,
                CanonicalLayoutKind::DynRo3Rw6,
                &[DynUniform, Ro, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw],
            ),
            (
                DynamicLayoutKind::ModRouteTokens,
                CanonicalLayoutKind::DynRo4Rw3,
                &[DynUniform, Ro, Ro, Ro, Ro, Rw, Rw, Rw],
            ),
            (
                DynamicLayoutKind::MohRouterMlpWeights,
                CanonicalLayoutKind::DynRo7Rw,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Rw],
            ),
            (
                DynamicLayoutKind::SparseRouterMlpTopK,
                CanonicalLayoutKind::DynRo7Rw2,
                &[DynUniform, Ro, Ro, Ro, Ro, Ro, Ro, Ro, Rw, Rw],
            ),
            (
                DynamicLayoutKind::InitMolState,
                CanonicalLayoutKind::DynRw5,
                &[DynUniform, Rw, Rw, Rw, Rw, Rw],
            ),
            (
                DynamicLayoutKind::QNormRopeInPlace,
                CanonicalLayoutKind::DynRwRo3,
                &[DynUniform, Rw, Ro, Ro, Ro],
            ),
        ];
        let mut seen = [false; CANONICAL_LAYOUT_COUNT];
        for &(dyn_kind, expected_canon, expected_schema) in cases {
            assert_eq!(dyn_kind.canonical(), expected_canon, "{dyn_kind:?}");
            assert_eq!(dyn_kind.schema(), expected_schema, "{dyn_kind:?}");
            assert_eq!(
                expected_canon.schema(),
                expected_schema,
                "{expected_canon:?}"
            );
            seen[expected_canon.index()] = true;
        }
        assert!(seen.iter().all(|&s| s), "all canonical layouts covered");
    }

    #[test]
    fn clock_eviction_8way_and_clear_resets_all_shards() {
        // Pure 8-way CLOCK verification without requiring GPU driver resources.
        let mut shard = BindGroupShard::default();
        let set_idx = 7_usize;
        // All 8 ways initially unreferenced: hand starts at 0 and picks 0.
        assert_eq!(shard.clock_select_victim(set_idx), 0);
        assert_eq!(shard.cursors[set_idx], 1);
        assert_eq!(shard.ref_bits[set_idx], 0b0000_0001);

        // Set all 8 ways referenced except way 5: hand sweeps 1..4 clearing bits,
        // stops at 5, sets bit 5, and advances cursor to 6.
        shard.ref_bits[set_idx] = 0b1101_1111;
        assert_eq!(shard.clock_select_victim(set_idx), 5);
        assert_eq!(shard.cursors[set_idx], 6);
        assert_eq!(shard.ref_bits[set_idx], 0b1110_0001);

        // All 8 bits set: sweeps all 8 ways, clearing each, and evicts current hand (6).
        shard.ref_bits[set_idx] = 0xFF;
        assert_eq!(shard.clock_select_victim(set_idx), 6);
        assert_eq!(shard.cursors[set_idx], 7);
        assert_eq!(shard.ref_bits[set_idx], 0b0100_0000);

        // Real cache test: 9 colliding keys in one set (8 fit, 9th evicts) and clear()
        // resets all 8 shards & increments generation.
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-bgcache-8way-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let cache = BindGroupCache::new();
        let uniform = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("u"),
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let ro_buf = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ro"),
            size: 65_536,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let rw_buf = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("rw"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let u_size = NonZeroU64::new(256);
        let canonical = DynamicLayoutKind::ElemUnary.canonical();
        // Find 9 distinct binding sizes on `ro_buf` whose keys collide into the
        // exact same (shard, set) — zero driver buffer churn.
        let target_bucket = hash_to_shard_and_set(hash_key(
            canonical,
            &[(&uniform, 256), (&ro_buf, 16), (&rw_buf, 0)],
        ));
        let mut colliding_sizes: Vec<u64> = Vec::with_capacity(9);
        let mut probe_size = 16_u64;
        while colliding_sizes.len() < 9 && probe_size <= 65_536 {
            if hash_to_shard_and_set(hash_key(
                canonical,
                &[(&uniform, 256), (&ro_buf, probe_size), (&rw_buf, 0)],
            )) == target_bucket
            {
                colliding_sizes.push(probe_size);
            }
            probe_size += 4;
        }
        assert_eq!(colliding_sizes.len(), 9, "found 9 colliding keys");

        // First 8 fit with zero evictions.
        for &sz in &colliding_sizes[..8] {
            let _ = cache.get_or_create(
                device.inner(),
                DynamicLayoutKind::ElemUnary,
                "test",
                &[
                    (&uniform, u_size),
                    (&ro_buf, NonZeroU64::new(sz)),
                    (&rw_buf, None),
                ],
                true,
            );
        }
        let st8 = cache.stats();
        assert_eq!(st8.entries, 8);
        assert_eq!(st8.evictions, 0);

        // Clear ref bit on way 2: 9th distinct key must evict non-referenced way 2.
        {
            let mut shard = cache.shards[target_bucket.0].lock().expect("lock");
            shard.ref_bits[target_bucket.1] &= !(1_u8 << 2);
            shard.cursors[target_bucket.1] = 0;
        }
        let _ = cache.get_or_create(
            device.inner(),
            DynamicLayoutKind::ElemUnary,
            "test",
            &[
                (&uniform, u_size),
                (&ro_buf, NonZeroU64::new(colliding_sizes[8])),
                (&rw_buf, None),
            ],
            true,
        );
        let st9 = cache.stats();
        assert_eq!(st9.entries, 8);
        assert_eq!(st9.evictions, 1);
        {
            let shard = cache.shards[target_bucket.0].lock().expect("lock");
            let evicted_slot = shard.sets[target_bucket.1][2]
                .as_ref()
                .expect("way 2 replaced");
            assert_eq!(
                evicted_slot.slots[1].as_ref().map(|(_, s)| *s),
                Some(colliding_sizes[8])
            );
        }

        // Populate at least one entry in EVERY shard (all 8) before testing clear().
        let mut shard_seen = [false; NUM_SHARDS];
        let mut probe_shard_sz = 16_u64;
        while !shard_seen.iter().all(|&s| s) && probe_shard_sz <= 65_536 {
            let (si, _) = hash_to_shard_and_set(hash_key(
                canonical,
                &[(&uniform, 256), (&ro_buf, probe_shard_sz), (&rw_buf, 0)],
            ));
            if !shard_seen[si] {
                let _ = cache.get_or_create(
                    device.inner(),
                    DynamicLayoutKind::ElemUnary,
                    "shard-fill",
                    &[
                        (&uniform, u_size),
                        (&ro_buf, NonZeroU64::new(probe_shard_sz)),
                        (&rw_buf, None),
                    ],
                    true,
                );
                shard_seen[si] = true;
            }
            probe_shard_sz += 4;
        }
        assert!(
            shard_seen.iter().all(|&s| s),
            "every shard populated before clear()"
        );

        // Verify clear() resets all 8 shards, leaves every slot None, and increments generation.
        let gens_before: Vec<u64> = cache
            .shards
            .iter()
            .map(|s| s.lock().expect("lock").generation)
            .collect();
        cache.clear();
        let after_clear = cache.stats();
        assert_eq!(after_clear.entries, 0);
        for (idx, shard) in cache.shards.iter().enumerate() {
            let guard = shard.lock().expect("lock");
            assert_eq!(guard.generation, gens_before[idx].wrapping_add(1));
            assert_eq!(guard.entries, 0);
            assert!(guard.cursors.iter().all(|&c| c == 0));
            assert!(guard.ref_bits.iter().all(|&r| r == 0));
            assert!(guard.sets.iter().all(|set| set.iter().all(Option::is_none)));
        }

        // Verify canonical entry sharing: SwiGluUp and ElemUnary share DynRoRw.
        let _ = cache.get_or_create(
            device.inner(),
            DynamicLayoutKind::ElemUnary,
            "elem",
            &[(&uniform, u_size), (&ro_buf, None), (&rw_buf, None)],
            true,
        );
        let before_shared = cache.stats();
        let _ = cache.get_or_create(
            device.inner(),
            DynamicLayoutKind::SwiGluUp,
            "swiglu-up",
            &[(&uniform, u_size), (&ro_buf, None), (&rw_buf, None)],
            true,
        );
        let after_shared = cache.stats();
        assert_eq!(after_shared.hits, before_shared.hits + 1);
        assert_eq!(after_shared.entries, before_shared.entries);
    }

    #[test]
    fn shards_allocate_sets_lazily_and_empty_clear_bumps_generation() {
        let cache = BindGroupCache::new();
        for shard in &cache.shards {
            let guard = shard.lock().expect("lock");
            assert!(guard.sets.is_empty(), "cold shard must not allocate sets");
            assert_eq!(guard.entries, 0);
            assert_eq!(guard.generation, 0);
        }
        cache.clear();
        for shard in &cache.shards {
            let guard = shard.lock().expect("lock");
            assert!(
                guard.sets.is_empty(),
                "clear on cold shard must stay unallocated"
            );
            assert_eq!(guard.generation, 1);
            assert_eq!(guard.occupied_sets, [0; 2]);
            assert!(guard.way_occupied.iter().all(|&w| w == 0));
        }
    }

    #[test]
    fn occupancy_masks_and_tags_stay_exact_across_selective_eviction_and_clear() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-bgcache-occupancy-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let assert_shard_invariants = |cache: &BindGroupCache| {
            for shard in &cache.shards {
                let guard = shard.lock().expect("lock");
                let mut total_entries = 0_usize;
                for set_idx in 0..SETS_PER_SHARD {
                    let expected_set_bit =
                        (guard.occupied_sets[set_idx >> 6] & (1_u64 << (set_idx & 63))) != 0;
                    let way_mask = guard.way_occupied[set_idx];
                    assert_eq!(expected_set_bit, way_mask != 0);
                    if guard.sets.is_empty() {
                        assert_eq!(way_mask, 0);
                        continue;
                    }
                    for way in 0..NUM_WAYS {
                        let bit_set = (way_mask & (1_u8 << way)) != 0;
                        match guard.sets[set_idx][way].as_ref() {
                            Some(entry) => {
                                assert!(bit_set, "occupied way missing mask bit");
                                assert_eq!(
                                    guard.way_tags[set_idx][way],
                                    BindGroupShard::tag_of(entry.key_hash)
                                );
                                total_entries += 1;
                            }
                            None => assert!(!bit_set, "empty way has stale mask bit"),
                        }
                    }
                }
                assert_eq!(guard.entries, total_entries);
            }
        };

        let cache = BindGroupCache::new();
        let uniform = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("u"),
            size: 256,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let ro_a = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ro-a"),
            size: 1024,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ro_b = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ro-b"),
            size: 1024,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let rw = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("rw"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let u_size = NonZeroU64::new(256);

        for sz in [16_u64, 32, 64, 128] {
            let _ = cache.get_or_create(
                device.inner(),
                DynamicLayoutKind::ElemUnary,
                "a",
                &[
                    (&uniform, u_size),
                    (&ro_a, NonZeroU64::new(sz)),
                    (&rw, None),
                ],
                true,
            );
            let _ = cache.get_or_create(
                device.inner(),
                DynamicLayoutKind::ElemUnary,
                "b",
                &[
                    (&uniform, u_size),
                    (&ro_b, NonZeroU64::new(sz)),
                    (&rw, None),
                ],
                true,
            );
        }
        assert_eq!(cache.stats().entries, 8);
        assert_shard_invariants(&cache);

        // Evict only ro_a entries; ro_b entries must remain live and hittable.
        cache.evict_buffer_refs(&[&ro_a]);
        assert_eq!(cache.stats().entries, 4);
        assert_shard_invariants(&cache);

        let before_hits = cache.stats().hits;
        for sz in [16_u64, 32, 64, 128] {
            let _ = cache.get_or_create(
                device.inner(),
                DynamicLayoutKind::ElemUnary,
                "b-hit",
                &[
                    (&uniform, u_size),
                    (&ro_b, NonZeroU64::new(sz)),
                    (&rw, None),
                ],
                true,
            );
        }
        assert_eq!(cache.stats().hits, before_hits + 4);
        assert_shard_invariants(&cache);

        // Evict ro_b; all occupancy masks must return to zero.
        cache.evict_buffer_refs(&[&ro_b]);
        assert_eq!(cache.stats().entries, 0);
        assert_shard_invariants(&cache);

        cache.clear();
        assert_shard_invariants(&cache);
    }
}
