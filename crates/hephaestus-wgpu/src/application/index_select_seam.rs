//! Index selection through a broadcast view of the existing index buffer.

use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, DialectScalar, IndexSelectOps, MAX_STRIDED_RANK, Result, StridedView, Wgsl,
    plan_index_select,
};

use crate::application::gather_seam::dispatch_gather;
use crate::infrastructure::{buffer::WgpuBuffer, device::WgpuDevice};

/// WGPU device marker implementing [`hephaestus_core::IndexSelectOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuIndexSelectOps;

impl<T> IndexSelectOps<WgpuDevice, T> for WgpuIndexSelectOps
where
    T: DialectScalar<Wgsl> + Pod,
{
    fn index_select_into<const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, N>,
        dim: usize,
        index: StridedView<'_, WgpuBuffer<u32>, 1>,
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()> {
        index_select_into::<T, N>(device, input, dim, index, output, BlockWidth::DEFAULT)
    }
}

/// Write `output[i] = input[i with dim := index[i_dim]]` at a
/// caller-selected [`BlockWidth`].
///
/// # Errors
///
/// Returns a typed dispatch error when `dim` is out of range, a non-`dim`
/// dimension disagrees, the output's `dim` extent is not the index length,
/// any index value is out of range for the input's `dim` extent, the
/// output buffer aliases a read operand, a layout is unsupported, or the
/// backend dispatch fails.
pub fn index_select_into<T, const N: usize>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, N>,
    dim: usize,
    index: StridedView<'_, WgpuBuffer<u32>, 1>,
    output: StridedView<'_, WgpuBuffer<T>, N>,
    block_width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod,
{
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
        index.buffer.len,
        output.layout.shape(),
    )?;
    let index = StridedView::new(index.buffer, &index_layout);
    dispatch_gather(
        device,
        input,
        dim,
        index,
        output,
        block_width,
        "index_select",
    )
}
