//! CUDA adapter for Core's shared C-family adaptive-pooling launch.

use eunomia::Pod;
use hephaestus_core::domain::accelerator::adaptive_pooling::adaptive_pool_axis_into;
use hephaestus_core::{
    AdaptivePoolingMode, AdaptivePoolingOps, CudaC, DialectScalar, Result, StridedView,
};

use crate::{CudaBuffer, CudaDevice};

/// CUDA device marker implementing [`AdaptivePoolingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaAdaptivePoolingOps;

impl<T> AdaptivePoolingOps<CudaDevice, T> for CudaAdaptivePoolingOps
where
    T: DialectScalar<CudaC> + Pod,
{
    fn adaptive_pool_axis_into(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, 2>,
        axis: usize,
        mode: AdaptivePoolingMode,
        output: StridedView<'_, CudaBuffer<T>, 2>,
    ) -> Result<()> {
        adaptive_pool_axis_into(device, input, axis, mode, output)
    }
}
