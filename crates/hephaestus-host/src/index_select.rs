//! Index selection through a broadcast view of the existing index buffer.

use eunomia::Pod;
use hephaestus_core::{DeviceBuffer, IndexSelectOps, Result, StridedView, plan_index_select};

use crate::gather::dispatch_gather;
use crate::{HostBuffer, HostDevice};

/// Direct-loop index selection for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostIndexSelectOps;

impl<T> IndexSelectOps<HostDevice, T> for HostIndexSelectOps
where
    T: Pod,
{
    fn index_select_into<const N: usize>(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, N>,
        dim: usize,
        index: StridedView<'_, HostBuffer<u32>, 1>,
        output: StridedView<'_, HostBuffer<T>, N>,
    ) -> Result<()> {
        let index_layout = plan_index_select(
            input.layout.shape(),
            dim,
            index.layout,
            index.buffer.len(),
            output.layout.shape(),
        )?;
        let index = StridedView::new(index.buffer, &index_layout);
        dispatch_gather(input, dim, index, output, "index_select")
    }
}
