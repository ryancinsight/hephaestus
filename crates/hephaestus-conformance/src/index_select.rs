//! Contract clauses for the device-neutral [`hephaestus_core::IndexSelectOps`] seam.
//!
//! There is no `leto::index_select` to delegate to, so the host reference
//! carries the direct implementation and these clauses pin its value
//! semantics with hand-computed fixtures: each output element equals the
//! input element at the same position with the `dim` lane replaced by the
//! index there, on every backend, the `torch.index_select` contract
//! `coeus_ops::index_select` documents. Fixtures use small signed integers
//! so every copy is an exact equality, never a tolerance-bounded
//! comparison. Indices are `u32`, matching
//! [`hephaestus_core::EmbeddingOps`].

use hephaestus_core::{ComputeDevice, HephaestusError, IndexSelectOps};
use leto::Layout;

/// Compare index-select and gather on signed-stride views and exact u32
/// indices. Also check that validation leaves aliased or short outputs alone.
///
/// # Panics
///
/// Panics if either operation differs from the coordinate oracle or returns
/// the wrong error class for an invalid call.
pub fn assert_indexed_copy_contract<D, G, I>(device: &D, gather: &G, select: &I)
where
    D: ComputeDevice,
    G: hephaestus_core::GatherOps<D, u32>,
    I: IndexSelectOps<D, u32>,
{
    use hephaestus_core::StridedView;

    const SENTINEL: u32 = u32::MAX;
    const EXACT_VALUE: u32 = 16_777_217;
    let input_layout = Layout::try_new([3, 2], [4, -1], 2).expect("reversed input layout");
    let select_layout = Layout::try_new([4], [-2], 7).expect("reversed index layout");
    let gather_layout = Layout::try_new([4, 2], [-2, 0], 7).expect("broadcast index layout");
    let output_layout = Layout::try_new([4, 2], [5, 2], 1).expect("padded output layout");
    let input = device
        .upload(&[0, 12, EXACT_VALUE, 0, 0, 22, 21, 0, 0, 32, 31])
        .expect("input upload");
    let index_values = [SENTINEL, 1, SENTINEL, 2, SENTINEL, 0, SENTINEL, 2];
    let indices = device.upload(&index_values).expect("index upload");
    let result = device.upload(&[SENTINEL; 20]).expect("output upload");
    let short = device.upload(&[SENTINEL; 18]).expect("short upload");
    let mut alias_values = [SENTINEL; 20];
    alias_values[..index_values.len()].copy_from_slice(&index_values);
    let aliased = device.upload(&alias_values).expect("aliased upload");
    let mut bad_values = index_values;
    bad_values[1] = SENTINEL;
    let bad = device.upload(&bad_values).expect("invalid index upload");
    let mut expected = [SENTINEL; 20];
    for (row, values) in [[31, 32], [EXACT_VALUE, 12], [31, 32], [21, 22]]
        .into_iter()
        .enumerate()
    {
        for (column, value) in values.into_iter().enumerate() {
            expected[output_layout
                .offset_of([row, column])
                .expect("padded offset")] = value;
        }
    }

    let source = StridedView::new(&input, &input_layout);
    for use_select in [false, true] {
        let dispatch = |index, output| {
            let output = StridedView::new(output, &output_layout);
            if use_select {
                select.index_select_into(
                    device,
                    source,
                    0,
                    StridedView::new(index, &select_layout),
                    output,
                )
            } else {
                gather.gather_into(
                    device,
                    source,
                    0,
                    StridedView::new(index, &gather_layout),
                    output,
                )
            }
        };
        device
            .write_buffer(&result, &[SENTINEL; 20])
            .expect("reset output");
        dispatch(&indices, &result).expect("strided indexed copy");
        assert_eq!(device.download_owned(&result).expect("download"), expected);
        let error = dispatch(&indices, &short).expect_err("short output must be rejected");
        assert!(matches!(error, HephaestusError::DispatchFailed { .. }));
        assert_eq!(
            device.download_owned(&short).expect("short download"),
            [SENTINEL; 18]
        );
        let error = dispatch(&aliased, &aliased).expect_err("index alias must be rejected");
        assert!(matches!(error, HephaestusError::DispatchFailed { .. }));
        assert!(
            error
                .to_string()
                .contains("must not alias the index buffer")
        );
        assert_eq!(
            device.download_owned(&aliased).expect("aliased download"),
            alias_values
        );
        let error = dispatch(&bad, &result).expect_err("u32::MAX is out of range");
        assert!(matches!(
            error,
            HephaestusError::InvalidConfiguration { .. }
        ));
    }

    let layout = Layout::c_contiguous([3]).expect("shared read layout");
    let shared = device.upload(&[2_u32, 0, 1]).expect("shared read upload");
    let output = device.alloc_zeroed::<u32>(3).expect("shared read output");
    let read = StridedView::new(&shared, &layout);
    let write = StridedView::new(&output, &layout);
    gather
        .gather_into(device, read, 0, read, write)
        .expect("gather shares read storage");
    assert_eq!(device.download_owned(&output).expect("download"), [1, 2, 0]);
    device.write_buffer(&output, &[0; 3]).expect("reset output");
    select
        .index_select_into(device, read, 0, read, write)
        .expect("index-select shares read storage");
    assert_eq!(device.download_owned(&output).expect("download"), [1, 2, 0]);
}

/// Select along both a middle and a leading dimension against
/// hand-computed fixtures: a 2x4 input with a length-3 index along dim 1,
/// and a 4x2 input with a length-2 index along dim 0.
///
/// # Panics
///
/// Panics with the violated clause when the backend disagrees with the
/// fixture.
pub fn assert_index_select_index_contract<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();

    // Along dim 1: out[i, j] = input[i, index[j]].
    let host: Vec<T> = (0..8i8).map(T::from).collect();
    let in_layout = Layout::c_contiguous([2, 4]).expect("input layout");
    let out_layout = Layout::c_contiguous([2, 3]).expect("output layout");
    let idx_layout = Layout::c_contiguous([3]).expect("index layout");
    let input = device.upload(&host).expect("input upload");
    let index = device.upload(&[3u32, 0, 1]).expect("index upload");
    let output = device.alloc_zeroed::<T>(6).expect("output alloc");

    ops.index_select_into::<2>(
        device,
        hephaestus_core::StridedView::new(&input, &in_layout),
        1,
        hephaestus_core::StridedView::new(&index, &idx_layout),
        hephaestus_core::StridedView::new(&output, &out_layout),
    )
    .expect("index_select dispatch");

    // Row 0 reads input cells 3, 0, 1; row 1 reads cells 7, 4, 5.
    let expected: Vec<T> = [3i8, 0, 1, 7, 4, 5].map(T::from).to_vec();
    let mut got = vec![T::from(0i8); 6];
    device.download(&output, &mut got).expect("download");
    assert_eq!(
        got, expected,
        "{name}: dim-1 index_select must match the hand-computed fixture exactly"
    );

    // Along dim 0: out[i, j] = input[index[i], j].
    let tall: Vec<T> = (0..8i8).map(T::from).collect();
    let tall_layout = Layout::c_contiguous([4, 2]).expect("tall layout");
    let short_layout = Layout::c_contiguous([2, 2]).expect("short layout");
    let short_idx = Layout::c_contiguous([2]).expect("short index layout");
    let tall_input = device.upload(&tall).expect("tall upload");
    let tall_index = device.upload(&[3u32, 1]).expect("tall index upload");
    let tall_output = device.alloc_zeroed::<T>(4).expect("tall output alloc");

    ops.index_select_into::<2>(
        device,
        hephaestus_core::StridedView::new(&tall_input, &tall_layout),
        0,
        hephaestus_core::StridedView::new(&tall_index, &short_idx),
        hephaestus_core::StridedView::new(&tall_output, &short_layout),
    )
    .expect("index_select dispatch");

    // Rows read: input row 3, then input row 1.
    let tall_expected: Vec<T> = [6i8, 7, 2, 3].map(T::from).to_vec();
    let mut tall_got = vec![T::from(0i8); 4];
    device
        .download(&tall_output, &mut tall_got)
        .expect("download");
    assert_eq!(
        tall_got, tall_expected,
        "{name}: dim-0 index_select must match the hand-computed fixture exactly"
    );
}

/// A full-range identity index must reproduce the input exactly: the seam
/// copies, and any zero-copy fast path lives with the caller, as
/// `coeus_ops::index_select` documents.
///
/// # Panics
///
/// Panics when an identity-index selection changes any element.
pub fn assert_index_select_identity_index_is_identity<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let host: Vec<T> = (0..6i8).map(T::from).collect();
    let layout = Layout::c_contiguous([2, 3]).expect("layout");
    let idx_layout = Layout::c_contiguous([3]).expect("index layout");

    let input = device.upload(&host).expect("input upload");
    let index = device.upload(&[0u32, 1, 2]).expect("index upload");
    let output = device.alloc_zeroed::<T>(6).expect("output alloc");

    ops.index_select_into::<2>(
        device,
        hephaestus_core::StridedView::new(&input, &layout),
        1,
        hephaestus_core::StridedView::new(&index, &idx_layout),
        hephaestus_core::StridedView::new(&output, &layout),
    )
    .expect("index_select dispatch");

    let mut got = vec![T::from(0i8); 6];
    device.download(&output, &mut got).expect("download");
    assert_eq!(
        got, host,
        "{name}: identity-index index_select must reproduce the input exactly"
    );
}

/// An empty index selects vacuously: a length-0 index over a `[2, 4]`
/// input dispatches successfully and writes zero cells.
///
/// # Panics
///
/// Panics when the vacuous selection fails to dispatch.
pub fn assert_index_select_of_empty_index_is_vacuous<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let host: Vec<T> = (0..8i8).map(T::from).collect();
    let in_layout = Layout::c_contiguous([2, 4]).expect("input layout");
    let empty_layout = Layout::c_contiguous([2, 0]).expect("empty layout");
    let idx_layout = Layout::c_contiguous([0]).expect("index layout");

    let input = device.upload(&host).expect("input upload");
    let index = device.alloc_zeroed::<u32>(0).expect("index alloc");
    let output = device.alloc_zeroed::<T>(0).expect("output alloc");

    ops.index_select_into::<2>(
        device,
        hephaestus_core::StridedView::new(&input, &in_layout),
        1,
        hephaestus_core::StridedView::new(&index, &idx_layout),
        hephaestus_core::StridedView::new(&output, &empty_layout),
    )
    .expect("vacuous index_select must dispatch");
}

/// Invalid geometry must fail typed: an out-of-range dim, a non-dim shape
/// mismatch, and an output dim extent missing the index length each return
/// [`HephaestusError::InvalidConfiguration`] rather than dispatching.
///
/// # Panics
///
/// Panics when any invalid geometry dispatches or fails with another error.
pub fn assert_index_select_rejects_invalid_geometry<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let in_layout = Layout::c_contiguous([2, 4]).expect("input layout");
    let out_layout = Layout::c_contiguous([2, 3]).expect("output layout");
    let idx_layout = Layout::c_contiguous([3]).expect("index layout");
    let input = device.alloc_zeroed::<T>(8).expect("input alloc");
    let index = device.alloc_zeroed::<u32>(3).expect("index alloc");
    let output = device.alloc_zeroed::<T>(6).expect("output alloc");
    let view = || hephaestus_core::StridedView::new(&input, &in_layout);
    let idx = || hephaestus_core::StridedView::new(&index, &idx_layout);
    let out = || hephaestus_core::StridedView::new(&output, &out_layout);

    let err = ops
        .index_select_into::<2>(device, view(), 2, idx(), out())
        .expect_err("out-of-range dim must fail");
    assert!(
        matches!(err, HephaestusError::InvalidConfiguration { .. }),
        "{name}: out-of-range dim must fail typed, got {err:?}"
    );

    let wide_layout = Layout::c_contiguous([5, 3]).expect("wide layout");
    let wide = device.alloc_zeroed::<T>(15).expect("wide alloc");
    let err = ops
        .index_select_into::<2>(
            device,
            view(),
            1,
            idx(),
            hephaestus_core::StridedView::new(&wide, &wide_layout),
        )
        .expect_err("non-dim mismatch must fail");
    assert!(
        matches!(err, HephaestusError::InvalidConfiguration { .. }),
        "{name}: non-dim mismatch must fail typed, got {err:?}"
    );

    let short_layout = Layout::c_contiguous([2, 2]).expect("short layout");
    let short = device.alloc_zeroed::<T>(4).expect("short alloc");
    let err = ops
        .index_select_into::<2>(
            device,
            view(),
            1,
            idx(),
            hephaestus_core::StridedView::new(&short, &short_layout),
        )
        .expect_err("short output dim must fail");
    assert!(
        matches!(err, HephaestusError::InvalidConfiguration { .. }),
        "{name}: short output dim must fail typed, got {err:?}"
    );
}

/// An output aliasing the input must fail before mutating anything: reads
/// and writes race across threads, so sharing storage is a dispatch error
/// on every backend, not just the device ones.
///
/// # Panics
///
/// Panics when aliased dispatch succeeds or mutates the shared buffer.
pub fn assert_index_select_rejects_aliased_output<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let host: Vec<T> = (0..8i8).map(T::from).collect();
    let in_layout = Layout::c_contiguous([2, 4]).expect("input layout");
    let out_layout = Layout::c_contiguous([2, 3]).expect("output layout");
    let idx_layout = Layout::c_contiguous([3]).expect("index layout");

    // The shared buffer holds all eight input cells, so both the input view
    // and the smaller output view fit its storage: the geometry is fully
    // valid and only the aliasing fails.
    let shared = device.upload(&host).expect("shared upload");
    let index = device.upload(&[0u32, 1, 2]).expect("index upload");

    let before = device
        .download_owned(&shared)
        .expect("alias fixture download");
    let error = ops
        .index_select_into::<2>(
            device,
            hephaestus_core::StridedView::new(&shared, &in_layout),
            1,
            hephaestus_core::StridedView::new(&index, &idx_layout),
            hephaestus_core::StridedView::new(&shared, &out_layout),
        )
        .expect_err("index_select dispatch must reject aliased input/output");
    assert!(
        error.to_string().contains("must not alias"),
        "{name}: unexpected alias error: {error}"
    );
    let after = device
        .download_owned(&shared)
        .expect("alias fixture download");
    assert_eq!(after, before, "{name}: alias rejection mutated input");
}

/// An index value at or past the input's `dim` extent must fail typed with
/// an out-of-range message: a data-dependent fault is surfaced, never
/// clamped or wrapped, on every backend.
///
/// # Panics
///
/// Panics when an out-of-range index dispatches or fails with another error.
pub fn assert_index_select_rejects_out_of_range_index<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let host: Vec<T> = (0..8i8).map(T::from).collect();
    let in_layout = Layout::c_contiguous([2, 4]).expect("input layout");
    let out_layout = Layout::c_contiguous([2, 3]).expect("output layout");
    let idx_layout = Layout::c_contiguous([3]).expect("index layout");

    let input = device.upload(&host).expect("input upload");
    // Index 4 is out of range for the dim-1 extent of 4.
    let index = device.upload(&[0u32, 4, 1]).expect("index upload");
    let output = device.alloc_zeroed::<T>(6).expect("output alloc");

    let error = ops
        .index_select_into::<2>(
            device,
            hephaestus_core::StridedView::new(&input, &in_layout),
            1,
            hephaestus_core::StridedView::new(&index, &idx_layout),
            hephaestus_core::StridedView::new(&output, &out_layout),
        )
        .expect_err("out-of-range index must fail");
    assert!(
        matches!(error, HephaestusError::InvalidConfiguration { .. }),
        "{name}: out-of-range index must fail typed, got {error:?}"
    );
    assert!(
        error.to_string().contains("out of range"),
        "{name}: unexpected out-of-range error: {error}"
    );
}

/// Run every clause in this module against one backend.
///
/// # Panics
///
/// Panics with the first violated clause.
pub fn assert_index_select_contract<D, I, T>(device: &D, ops: &I)
where
    D: ComputeDevice,
    I: IndexSelectOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    assert_index_select_index_contract(device, ops);
    assert_index_select_identity_index_is_identity(device, ops);
    assert_index_select_of_empty_index_is_vacuous(device, ops);
    assert_index_select_rejects_invalid_geometry(device, ops);
    assert_index_select_rejects_aliased_output(device, ops);
    assert_index_select_rejects_out_of_range_index(device, ops);
}
