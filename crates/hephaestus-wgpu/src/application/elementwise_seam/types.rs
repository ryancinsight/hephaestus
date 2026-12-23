use std::marker::PhantomData;
use std::sync::Arc;

use crate::infrastructure::device::PipelineCache;
use crate::infrastructure::pool::PooledBuffer;

/// Provider-owned implementation of
/// [`ElementwiseOps`](hephaestus_core::ElementwiseOps) over wgpu.
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuElementwiseOps;

/// Prepared resources for one elementwise dispatch bound to fixed operands.
pub struct PreparedElementwise {
    pub(crate) owner: PipelineCache,
    pub(crate) pipeline: Option<wgpu::ComputePipeline>,
    pub(crate) bind_group: Option<wgpu::BindGroup>,
    pub(crate) groups_x: u32,
    pub(crate) groups_y: u32,
    pub(crate) _meta_buffer: Option<Arc<PooledBuffer>>,
    pub(crate) _scalar_buffer: Option<Arc<PooledBuffer>>,
}

impl PreparedElementwise {
    pub(crate) fn retained_uniforms(&self) -> impl Iterator<Item = Arc<PooledBuffer>> + '_ {
        self._meta_buffer
            .iter()
            .chain(self._scalar_buffer.iter())
            .cloned()
    }
}

pub(crate) struct SeamUnaryKernel<Op>(PhantomData<Op>);
pub(crate) struct SeamBinaryKernel<Op>(PhantomData<Op>);
pub(crate) struct SeamScalarKernel<Op>(PhantomData<Op>);
