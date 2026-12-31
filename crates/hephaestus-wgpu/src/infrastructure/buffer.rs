use core::marker::PhantomData;
use hephaestus_core::DeviceBuffer;

use super::device::PipelineCache;

/// A typed device buffer over a `wgpu::Buffer`.
///
/// The element type lives in `PhantomData<T>` so dtype confusion between
/// buffers is a compile error; the raw `wgpu::Buffer` carries no type. The
/// element count is stored explicitly because the underlying allocation is
/// padded to wgpu's copy alignment and may exceed `len * size_of::<T>()`.
///
/// # Cloning
///
/// `Clone` is a GPU handle clone (similar to cloning an `Arc`): both the
/// original and the clone refer to the **same** device allocation. The
/// crate-internal `aliases` check detects aliased pairs before dispatching
/// kernels with output aliasing; `_into` entry points reject aliased
/// outputs with a typed error.
#[derive(Clone, Debug)]
pub struct WgpuBuffer<T> {
    pub(crate) buffer: wgpu::Buffer,
    pub(crate) len: usize,
    pub(crate) tier: themis::MemoryTier,
    pub(crate) owner: PipelineCache,
    pub(crate) marker: PhantomData<T>,
}

impl<T> WgpuBuffer<T> {
    /// Borrow the raw `wgpu::Buffer` for binding into custom pipelines.
    ///
    /// This is the consumer escape hatch: apollo's transform kernels build
    /// their own bind groups over hephaestus-allocated storage.
    #[must_use]
    #[inline]
    pub fn raw(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Borrow the copy-aligned logical prefix of this buffer as a bind-group resource.
    ///
    /// When a buffer is backed by an oversized recycled size-class slab, this
    /// bounds `arrayLength(&...)` in WGSL shaders to `padded_size(self.len)`
    /// rather than exposing the full physical slab capacity. Falls back to an
    /// entire-buffer binding when `self.len == 0` because WebGPU requires a
    /// non-zero explicit binding size.
    #[must_use]
    #[inline]
    pub fn logical_binding(&self) -> wgpu::BindingResource<'_> {
        let logical_bytes =
            u64::try_from(self.len.saturating_mul(core::mem::size_of::<T>())).unwrap_or(u64::MAX);
        let padded_bytes = logical_bytes.saturating_add(wgpu::COPY_BUFFER_ALIGNMENT - 1)
            & !(wgpu::COPY_BUFFER_ALIGNMENT - 1);
        let size = core::num::NonZeroU64::new(padded_bytes.min(self.buffer.size()));
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size,
        })
    }

    #[must_use]
    #[inline]
    pub(crate) fn aliases<U>(&self, other: &WgpuBuffer<U>) -> bool {
        self.buffer == other.buffer
    }

    #[must_use]
    #[inline]
    pub(crate) fn belongs_to(&self, owner: &PipelineCache) -> bool {
        std::sync::Arc::ptr_eq(&self.owner, owner)
    }

    #[must_use]
    #[inline]
    pub(crate) fn owner(&self) -> &PipelineCache {
        &self.owner
    }
}

impl<T> std::ops::Deref for WgpuBuffer<T> {
    type Target = wgpu::Buffer;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl<T> DeviceBuffer<T> for WgpuBuffer<T> {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn tier(&self) -> themis::MemoryTier {
        self.tier
    }
}
