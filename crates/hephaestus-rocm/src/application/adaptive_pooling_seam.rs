//! ROCm adapter for Core's shared C-family adaptive-pooling launch.

use eunomia::Pod;
use hephaestus_core::domain::accelerator::adaptive_pooling::adaptive_pool_axis_into;
use hephaestus_core::{
    AdaptivePoolingMode, AdaptivePoolingOps, DialectScalar, HipC, Result, StridedView,
};

use crate::{RocmBuffer, RocmDevice};

/// ROCm device marker implementing [`AdaptivePoolingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmAdaptivePoolingOps;

impl<T> AdaptivePoolingOps<RocmDevice, T> for RocmAdaptivePoolingOps
where
    T: DialectScalar<HipC> + Pod,
{
    fn adaptive_pool_axis_into(
        &self,
        device: &RocmDevice,
        input: StridedView<'_, RocmBuffer<T>, 2>,
        axis: usize,
        mode: AdaptivePoolingMode,
        output: StridedView<'_, RocmBuffer<T>, 2>,
    ) -> Result<()> {
        adaptive_pool_axis_into(device, input, axis, mode, output)
    }
}
