use eunomia::{NumericElement, Pod};
use hephaestus_core::{ComputeDevice, DenseProductOps, Result, StridedView};
use leto::Layout;

/// One output view over a sentinel-filled allocation: the view, the
/// allocation length, and the backing cells the view addresses.
struct OutputCase<const R: usize> {
    layout: Layout<R>,
    backing_len: usize,
    addressed: &'static [usize],
}

/// Check that a zero shared extent writes the empty sum.
///
/// Empty inputs are presented both as canonical views and as offset or
/// strided views over live storage. Outputs are dense, padded, and (batched)
/// reversed, each over a sentinel-filled allocation: the addressed cells must
/// become zero, padding must keep its sentinel, and the inputs are never
/// written. Empty output shapes must leave the backing allocation untouched.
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

    let matrix_inputs = [
        (
            Layout::c_contiguous([2, 0]).expect("empty shared axis"),
            Layout::c_contiguous([0, 3]).expect("empty shared axis"),
        ),
        (
            Layout::try_new([2, 0], [3, 1], 1).expect("offset empty row view"),
            Layout::try_new([0, 3], [3, 1], 1).expect("offset empty column view"),
        ),
    ];
    let matrix_outputs = [
        OutputCase {
            layout: Layout::c_contiguous([2, 3]).expect("dense output"),
            backing_len: 6,
            addressed: &[0, 1, 2, 3, 4, 5],
        },
        OutputCase {
            layout: Layout::try_new([2, 3], [4, 1], 2).expect("padded output"),
            backing_len: 12,
            addressed: &[2, 3, 4, 6, 7, 8],
        },
    ];
    for (left, right) in &matrix_inputs {
        for case in &matrix_outputs {
            let output = device.upload(&vec![sentinel; case.backing_len])?;
            ops.matmul_into(
                device,
                StridedView::new(&lhs, left),
                StridedView::new(&rhs, right),
                StridedView::new(&output, &case.layout),
            )?;
            assert_backing(device, &output, &expected(sentinel, case), "matmul")?;
        }
    }

    let batch_inputs = [
        (
            Layout::c_contiguous([1, 2, 0]).expect("broadcast empty batch"),
            Layout::c_contiguous([2, 0, 3]).expect("two empty-k matrices"),
        ),
        (
            Layout::try_new([2, 2, 0], [4, 3, 1], 0).expect("batched empty row view"),
            Layout::try_new([2, 0, 3], [4, 1, 1], 0).expect("batched empty column view"),
        ),
    ];
    let batch_outputs = [
        OutputCase {
            layout: Layout::c_contiguous([2, 2, 3]).expect("dense batched output"),
            backing_len: 12,
            addressed: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        },
        OutputCase {
            layout: Layout::try_new([2, 2, 3], [11, 4, -1], 3).expect("reversed batched output"),
            backing_len: 22,
            addressed: &[1, 2, 3, 5, 6, 7, 12, 13, 14, 16, 17, 18],
        },
    ];
    for (left, right) in &batch_inputs {
        for case in &batch_outputs {
            let output = device.upload(&vec![sentinel; case.backing_len])?;
            ops.batched_matmul_into(
                device,
                StridedView::new(&lhs, left),
                StridedView::new(&rhs, right),
                StridedView::new(&output, &case.layout),
            )?;
            assert_backing(device, &output, &expected(sentinel, case), "batched_matmul")?;
        }
    }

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
    assert_backing(device, &untouched, &[sentinel; 4], "empty output")?;
    assert_backing(device, &lhs, &[sentinel; 8], "lhs backing")?;
    assert_backing(device, &rhs, &[sentinel; 8], "rhs backing")
}

/// Sentinel allocation with the addressed cells replaced by the additive zero.
fn expected<T: NumericElement, const R: usize>(sentinel: T, case: &OutputCase<R>) -> Vec<T> {
    let mut cells = vec![sentinel; case.backing_len];
    for &cell in case.addressed {
        cells[cell] = T::ZERO;
    }
    cells
}

fn assert_backing<D: ComputeDevice, T: NumericElement + Pod>(
    device: &D,
    buffer: &D::Buffer<T>,
    expected: &[T],
    clause: &str,
) -> Result<()> {
    let mut actual = vec![T::ZERO; expected.len()];
    device.download(buffer, &mut actual)?;
    assert_eq!(
        actual,
        expected,
        "{}: empty {clause}",
        device.backend_name()
    );
    Ok(())
}
