use eunomia::layout::cast_slice;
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
/// hold the all-zero bit pattern, which for floats is `+0.0` and rejects
/// `-0.0`, padding must keep its sentinel, and the inputs are never written. Empty output shapes must leave the backing allocation untouched.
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
    let sentinel = T::try_from_count(7).expect("invariant: seven is exact in every fixture scalar");
    let lhs = device.upload(&[sentinel; 8])?;
    let rhs = device.upload(&[sentinel; 8])?;

    let matrix_inputs = [
        (
            Layout::c_contiguous([2, 0])
                .expect("invariant: the empty shared axis layout is representable"),
            Layout::c_contiguous([0, 3])
                .expect("invariant: the empty shared axis layout is representable"),
        ),
        (
            Layout::try_new([2, 0], [3, 1], 1)
                .expect("invariant: the offset empty row view layout is representable"),
            Layout::try_new([0, 3], [3, 1], 1)
                .expect("invariant: the offset empty column view layout is representable"),
        ),
    ];
    let matrix_outputs = [
        OutputCase {
            layout: Layout::c_contiguous([2, 3])
                .expect("invariant: the dense output layout is representable"),
            backing_len: 6,
            addressed: &[0, 1, 2, 3, 4, 5],
        },
        OutputCase {
            layout: Layout::try_new([2, 3], [4, 1], 2)
                .expect("invariant: the padded output layout is representable"),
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
            Layout::c_contiguous([1, 2, 0])
                .expect("invariant: the broadcast empty batch layout is representable"),
            Layout::c_contiguous([2, 0, 3])
                .expect("invariant: the two empty-k matrices layout is representable"),
        ),
        (
            Layout::try_new([2, 2, 0], [4, 3, 1], 0)
                .expect("invariant: the batched empty row view layout is representable"),
            Layout::try_new([2, 0, 3], [4, 1, 1], 0)
                .expect("invariant: the batched empty column view layout is representable"),
        ),
    ];
    let batch_outputs = [
        OutputCase {
            layout: Layout::c_contiguous([2, 2, 3])
                .expect("invariant: the dense batched output layout is representable"),
            backing_len: 12,
            addressed: &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        },
        OutputCase {
            layout: Layout::try_new([2, 2, 3], [11, 4, -1], 3)
                .expect("invariant: the reversed batched output layout is representable"),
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
    let empty =
        Layout::c_contiguous([0, 0]).expect("invariant: the empty matrix layout is representable");
    ops.matmul_into(
        device,
        StridedView::new(&lhs, &empty),
        StridedView::new(&rhs, &empty),
        StridedView::new(&untouched, &empty),
    )?;
    let empty_batch = Layout::c_contiguous([0, 0, 0])
        .expect("invariant: the empty batch layout is representable");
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
    // Bit patterns, not `==`: IEEE equality treats `-0.0` as `+0.0`.
    assert!(
        cast_slice::<T, u8>(&actual) == cast_slice::<T, u8>(expected),
        "{}: empty {clause}: {actual:?} != {expected:?}",
        device.backend_name()
    );
    Ok(())
}
