//! Zero-contraction output handling shared by rank-2 and rank-3 products.

use eunomia::{Pod, Zeroable};
use hephaestus_core::{CommandStream, DeviceBuffer, HephaestusError, KernelDevice, Result};
use leto::Layout;

use super::{GpuMatrixLayout, map_layout_err, to_u32};
use crate::RocmDevice;
use crate::application::strided::StridedOperand;

/// Zero a dense output that covers its entire allocation using HIP memset.
/// Otherwise ensure each strided write has a unique destination.
pub(super) fn try_fill_zero<T: Pod, const R: usize>(
    device: &RocmDevice,
    output: &StridedOperand<'_, T, R>,
) -> Result<bool> {
    if !output.buffer.belongs_to(device) {
        return Err(HephaestusError::DispatchFailed {
            message: "matrix product output belongs to a different ROCm device".to_string(),
        });
    }
    if covers_full_allocation(output.layout, output.buffer.len())? {
        let mut stream = device.stream()?;
        stream.fill_zero(output.buffer)?;
        stream.submit()?;
        return Ok(true);
    }
    if !output.layout.is_injective().map_err(map_layout_err)? {
        return Err(HephaestusError::DispatchFailed {
            message: "matrix product output layout must be non-overlapping".to_string(),
        });
    }
    Ok(false)
}

fn covers_full_allocation<const R: usize>(layout: &Layout<R>, storage_len: usize) -> Result<bool> {
    Ok(layout.offset() == 0
        && layout.is_contiguous()
        && layout.checked_size().map_err(map_layout_err)? == storage_len)
}

/// At K=0 the kernel reads only the factors' shapes. Empty views can carry
/// unused offsets or strides outside the kernel's metadata width.
pub(super) fn empty_factors(
    rows: usize,
    cols: usize,
) -> Result<(GpuMatrixLayout, GpuMatrixLayout)> {
    Ok((
        GpuMatrixLayout {
            shape: [to_u32(rows, "dimension")?, 0],
            ..GpuMatrixLayout::zeroed()
        },
        GpuMatrixLayout {
            shape: [0, to_u32(cols, "dimension")?],
            ..GpuMatrixLayout::zeroed()
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_product_factors_encode_only_the_outer_extents() {
        let (lhs, rhs) = empty_factors(7, 11).expect("representable factors");
        assert_eq!(lhs.shape, [7, 0]);
        assert_eq!(rhs.shape, [0, 11]);
        assert_eq!((lhs.strides, rhs.strides), ([0; 2], [0; 2]));
        assert_eq!((lhs.offset, rhs.offset), (0, 0));
    }

    #[test]
    fn empty_product_bulk_fill_requires_the_entire_allocation() {
        let dense = Layout::c_contiguous([2, 3]).expect("dense matrix");
        let fortran = Layout::try_new([2, 3], [1, 2], 0).expect("column-major matrix");
        let offset = Layout::try_new([2, 3], [3, 1], 1).expect("dense subview");
        let padded = Layout::try_new([2, 3], [4, 1], 0).expect("padded matrix");
        for (layout, len, expected) in [
            (dense, 6, true),
            (fortran, 6, true),
            (dense, 7, false),
            (offset, 7, false),
            (padded, 7, false),
        ] {
            assert_eq!(
                covers_full_allocation(&layout, len).expect("valid layout"),
                expected
            );
        }
    }
}
