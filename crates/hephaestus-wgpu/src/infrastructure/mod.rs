//! wgpu device acquisition and typed buffer storage.

pub(crate) mod bind_group_cache;
/// Typed device buffers over `wgpu::Buffer`.
pub mod buffer;
/// Device/queue acquisition and the `ComputeDevice` implementation.
pub mod device;
pub(crate) mod pool;
pub(crate) mod storage_pool;
