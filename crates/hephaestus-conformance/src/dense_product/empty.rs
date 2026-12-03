use eunomia::{NumericElement, Pod};
use hephaestus_core::{ComputeDevice, DenseProductOps, Result, StridedView};
use leto::Layout;

/// Check empty contractions on prefilled dense and padded outputs.
///
/// The batched case broadcasts one factor and uses a negative output stride.
/// Empty output shapes must leave the backing allocation untouched.
///
/// # Errors
///
/// Returns the first allocation, transfer, or dispatch failure.
///
/// # Panics
///
/// Panics if output values or input backing storage violate the contract.
pub fn assert_empty_dense_product_contract<D, P, T>(device: &D, ops: &P) -> Result<()>
where
    D: ComputeDevice,
    P: DenseProductOps<D, T>,
    T: NumericElement + Pod,
{
    let sentinel = T::try_from_count(7).expect("seven fits in every fixture scalar");
    let lhs = device.upload(&[sentinel; 8])?;
    let rhs = device.upload(&[sentinel; 8])?;
    let left = Layout::c_contiguous([2, 0]).expect("empty shared axis");
    let right = Layout::c_contiguous([0, 3]).expect("empty shared axis");
    let dense = Layout::c_contiguous([2, 3]).expect("dense output");
    let padded = Layout::try_new([2, 3], [4, 1], 2).expect("padded output");

    let dense_out = device.upload(&[sentinel; 6])?;
    let padded_out = device.upload(&[sentinel; 12])?;
    for (output, layout) in [(&dense_out, &dense), (&padded_out, &padded)] {
        ops.matmul_into(
            device,
            StridedView::new(&lhs, &left),
            StridedView::new(&rhs, &right),
            StridedView::new(output, layout),
        )?;
    }
    assert_backing(device, &dense_out, [T::ZERO; 6])?;
    let mut expected = [sentinel; 12];
    for i in [2, 3, 4, 6, 7, 8] {
        expected[i] = T::ZERO;
    }
    assert_backing(device, &padded_out, expected)?;

    let left_batch = Layout::c_contiguous([1, 2, 0]).expect("broadcast empty batch");
    let right_batch = Layout::c_contiguous([2, 0, 3]).expect("two empty-k matrices");
    let dense_batch = Layout::c_contiguous([2, 2, 3]).expect("dense batched output");
    let reversed = Layout::try_new([2, 2, 3], [11, 4, -1], 3).expect("padded batched output");
    let dense_out = device.upload(&[sentinel; 12])?;
    let reversed_out = device.upload(&[sentinel; 22])?;
    for (output, layout) in [(&dense_out, &dense_batch), (&reversed_out, &reversed)] {
        ops.batched_matmul_into(
            device,
            StridedView::new(&lhs, &left_batch),
            StridedView::new(&rhs, &right_batch),
            StridedView::new(output, layout),
        )?;
    }
    assert_backing(device, &dense_out, [T::ZERO; 12])?;
    let mut expected = [sentinel; 22];
    for i in [1, 2, 3, 5, 6, 7, 12, 13, 14, 16, 17, 18] {
        expected[i] = T::ZERO;
    }
    assert_backing(device, &reversed_out, expected)?;

    let untouched = device.upload(&[sentinel; 4])?;
    let empty = Layout::c_contiguous([0, 0]).expect("empty matrix");
    ops.matmul_into(
        device,
        StridedView::new(&lhs, &empty),
        StridedView::new(&rhs, &empty),
        StridedView::new(&untouched, &empty),
    )?;
    let empty_batch = Layout::c_contiguous([0, 0, 0]).expect("empty batch");
    ops.batched_matmul_into(
        device,
        StridedView::new(&lhs, &empty_batch),
        StridedView::new(&rhs, &empty_batch),
        StridedView::new(&untouched, &empty_batch),
    )?;
    assert_backing(device, &untouched, [sentinel; 4])?;
    assert_backing(device, &lhs, [sentinel; 8])?;
    assert_backing(device, &rhs, [sentinel; 8])
}

fn assert_backing<D: ComputeDevice, T: NumericElement + Pod, const N: usize>(
    device: &D,
    buffer: &D::Buffer<T>,
    expected: [T; N],
) -> Result<()> {
    let mut actual = [T::ZERO; N];
    device.download(buffer, &mut actual)?;
    assert_eq!(actual, expected, "{}: empty product", device.backend_name());
    Ok(())
}
