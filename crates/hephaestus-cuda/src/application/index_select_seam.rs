//! Index selection through a broadcast view of the existing index buffer.

use eunomia::Pod;
use hephaestus_core::{
    CudaC, DeviceBuffer, DialectScalar, IndexSelectOps, MAX_STRIDED_RANK, Result, StridedView,
    plan_index_select,
};

use crate::application::gather_seam::dispatch_gather;
use crate::infrastructure::{buffer::CudaBuffer, device::CudaDevice};

/// CUDA device marker implementing [`IndexSelectOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaIndexSelectOps;

impl<T> IndexSelectOps<CudaDevice, T> for CudaIndexSelectOps
where
    T: DialectScalar<CudaC> + Pod,
{
    fn index_select_into<const N: usize>(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, N>,
        dim: usize,
        index: StridedView<'_, CudaBuffer<u32>, 1>,
        output: StridedView<'_, CudaBuffer<T>, N>,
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
