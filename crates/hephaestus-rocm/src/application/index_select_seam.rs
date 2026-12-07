//! Index selection through a broadcast view of the existing index buffer.

use eunomia::Pod;
use hephaestus_core::{
    DeviceBuffer, DialectScalar, HipC, IndexSelectOps, MAX_STRIDED_RANK, Result, StridedView,
    plan_index_select,
};

use crate::application::gather_seam::dispatch_gather;
use crate::{RocmBuffer, RocmDevice};

/// ROCm device marker implementing [`IndexSelectOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmIndexSelectOps;

impl<T> IndexSelectOps<RocmDevice, T> for RocmIndexSelectOps
where
    T: DialectScalar<HipC> + Pod,
{
    fn index_select_into<const N: usize>(
        &self,
        device: &RocmDevice,
        input: StridedView<'_, RocmBuffer<T>, N>,
        dim: usize,
        index: StridedView<'_, RocmBuffer<u32>, 1>,
        output: StridedView<'_, RocmBuffer<T>, N>,
    ) -> Result<()> {
        const {
            assert!(
                N <= MAX_STRIDED_RANK,
                "index_select dispatch supports rank <= 8"
            );
        }
        let index_layout = plan_index_select(
            input.layout.shape(),
            dim,
            index.layout,
            index.buffer.len(),
            output.layout.shape(),
        )?;
        let index = StridedView::new(index.buffer, &index_layout);
        dispatch_gather(device, input, dim, index, output, "index_select")
    }
}
