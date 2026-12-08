//! Contract clauses for the device-neutral [`hephaestus_core::RollOps`] seam.
//!
//! There is no `leto::roll` to delegate to, so the host reference carries
//! the direct implementation and these clauses pin its value semantics
//! with hand-computed fixtures: `output[i] = input[i with the `dim` lane
//! moved back by `shift` modulo the extent]` per `(shift, dim)` pair —
//! the `torch.roll` contract `coeus_ops::roll` documents. Fixtures use
//! small signed integers so every copy is an exact equality, never a
//! tolerance-bounded comparison. Rolls along distinct dims commute and
//! rolls along one dim add, so duplicate dims compose by summation and
//! the pair order is unobservable.

#[cfg(target_pointer_width = "64")]
use hephaestus_core::domain::roll::RollDeviceMeta;
use hephaestus_core::{ComputeDevice, HephaestusError, RollOps};
use leto::Layout;

/// Build a probe from a provider's roll kernel. Record the same indices the
/// production store uses in a small buffer, so the test needs no multi-GiB
/// allocation. Reading the dummy input keeps the shader's bind layout intact.
///
/// # Panics
/// Panics if the source does not contain the roll copy.
#[must_use]
#[cfg(target_pointer_width = "64")]
pub fn roll_address_probe_source(source: &str) -> String {
    let (before, after) = source
        .split_once("out[out_off] = input[in_off];")
        .expect("roll kernel must copy using the computed offsets");
    format!("{before}out[2u * i] = in_off + input[0];\n    out[2u * i + 1u] = out_off;{after}")
}

/// Check the physical indices returned by a provider's roll address probe.
///
/// # Panics
/// Panics if the provider does not return the exact indices for any fixture.
#[cfg(target_pointer_width = "64")]
pub fn assert_roll_address_contract(mut probe: impl FnMut(&RollDeviceMeta) -> [u32; 8]) {
    fn check<const N: usize>(
        probe: &mut impl FnMut(&RollDeviceMeta) -> [u32; 8],
        input: Layout<N>,
        output: Layout<N>,
        shifts: &[isize],
        dims: &[usize],
        expected: &[u32],
    ) {
        let meta = RollDeviceMeta::plan(&input, &output, shifts, dims)
            .expect("unsigned roll layout")
            .expect("nonempty roll");
        assert_eq!(expected.len(), 2 * meta.dispatch_len() as usize);
        assert_eq!(&probe(&meta)[..expected.len()], expected);
    }

    // Fixed arbitrary-precision reference results; no packed-meta oracle.
    check(
        &mut probe,
        Layout::try_new([2, 2], [3, -0x8000_0010], 0x8000_0021).expect("input"),
        Layout::try_new([2, 2], [-0x8000_0000, 7], 0xffff_fff8).expect("output"),
        &[1, 1],
        &[0, 1],
        &[
            0x14,
            0xffff_fff8,
            0x8000_0024,
            0xffff_ffff,
            0x11,
            0x7fff_fff8,
            0x8000_0021,
            0x7fff_ffff,
        ],
    );
    // Rank zero and high base offsets.
    check(
        &mut probe,
        Layout::try_new([], [], 0x8000_0000).expect("scalar input"),
        Layout::try_new([], [], 0xffff_ffff).expect("scalar output"),
        &[],
        &[],
        &[0x8000_0000, 0xffff_ffff],
    );
    // Individually i32-representable stride; product exceeds i32::MAX.
    check(
        &mut probe,
        Layout::try_new([3], [0x6000_0000], 0).expect("input"),
        Layout::try_new([3], [1], 0x7fff_ffff).expect("output"),
        &[1],
        &[0],
        &[
            0xc000_0000,
            0x7fff_ffff,
            0,
            0x8000_0000,
            0x6000_0000,
            0x8000_0001,
        ],
    );
    // Full unsigned stride magnitude and both reversal directions.
    check(
        &mut probe,
        Layout::try_new([2], [-0xffff_ffff], 0xffff_ffff).expect("input"),
        Layout::try_new([2], [0xffff_ffff], 0).expect("output"),
        &[-1],
        &[0],
        &[0, 0, 0xffff_ffff, 0xffff_ffff],
    );
    // Broadcast input, unused extreme singleton strides, duplicate shifts.
    check(
        &mut probe,
        Layout::try_new([1, 4], [isize::MIN, 0], 0x8000_0000).expect("input"),
        Layout::try_new([1, 4], [isize::MAX, -1], 0xffff_ffff).expect("output"),
        &[isize::MIN, isize::MAX],
        &[1, 1],
        &[
            0x8000_0000,
            0xffff_ffff,
            0x8000_0000,
            0xffff_fffe,
            0x8000_0000,
            0xffff_fffd,
            0x8000_0000,
            0xffff_fffc,
        ],
    );
    // Rank eight exercises the first and last mask bits independently.
    check(
        &mut probe,
        Layout::try_new(
            [2, 1, 1, 1, 1, 1, 1, 2],
            [-0x8000_0000, 0, 0, 0, 0, 0, 0, 1],
            0x8000_0000,
        )
        .expect("input"),
        Layout::try_new(
            [2, 1, 1, 1, 1, 1, 1, 2],
            [1, 0, 0, 0, 0, 0, 0, -0x8000_0000],
            0xffff_fffe,
        )
        .expect("output"),
        &[1, -1, 2],
        &[0, 7, 0],
        &[
            1,
            0xffff_fffe,
            0,
            0x7fff_fffe,
            0x8000_0001,
            0xffff_ffff,
            0x8000_0000,
            0x7fff_ffff,
        ],
    );
    check(
        &mut probe,
        Layout::try_new([3], [-0x6000_0000], 0xc000_0000).expect("input"),
        Layout::try_new([3], [1], 0).expect("output"),
        &[],
        &[],
        &[0xc000_0000, 0, 0x6000_0000, 1, 0, 2],
    );
}

/// Construct identical dense or reversed-input fixtures for rank benchmarks.
///
/// The expected permutation is calculated directly from the final logical axis,
/// independently of the production roll planner.
///
/// # Panics
///
/// Panics for an invalid benchmark rank or unrepresentable fixture geometry.
#[cfg(target_pointer_width = "64")]
#[must_use]
pub fn roll_rank_benchmark_fixture<const N: usize>(
    log2_len: usize,
    reversed: bool,
) -> (RollDeviceMeta, Vec<u32>, Vec<u32>) {
    assert!(matches!(N, 1 | 2 | 4 | 8));
    assert!(matches!(log2_len, 8 | 16 | 20));
    let shape: [usize; N] =
        core::array::from_fn(|axis| 1usize << (log2_len / N + usize::from(axis < log2_len % N)));
    let len = shape.iter().product::<usize>();
    let last = shape[N - 1];
    let mut strides = [0_isize; N];
    let mut stride = 1_isize;
    for axis in (0..N).rev() {
        strides[axis] = stride;
        stride *= isize::try_from(shape[axis]).expect("benchmark extent");
    }
    let output = Layout::try_new(shape, strides, 0).expect("dense output");
    let offset = if reversed {
        strides[N - 1] = -1;
        last - 1
    } else {
        0
    };
    let input = Layout::try_new(shape, strides, offset).expect("input layout");
    let meta = RollDeviceMeta::plan(&input, &output, &[1], &[N - 1])
        .expect("plan")
        .expect("nonempty benchmark");
    let host: Vec<u32> = (0..len).map(|i| u32::try_from(i).expect("index")).collect();
    let expected = (0..len)
        .map(|i| {
            let c = (i % last + last - 1) % last;
            let src = if reversed { last - 1 - c } else { c };
            host[i / last * last + src]
        })
        .collect();
    (meta, host, expected)
}

/// Shift against hand-computed fixtures: a 1-D roll by `+1`, `-1`, and a
/// larger-than-extent `+5`, plus a 2-D roll along both axes at once.
///
/// # Panics
///
/// Panics with the violated clause when the backend disagrees with the
/// fixture.
pub fn assert_roll_value_contract<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let layout = Layout::c_contiguous([4]).expect("layout");

    // 1-D rolls: +1, -1, and +5 (which reduces to +1 mod 4).
    for (shift, expected) in [
        (1isize, [3i8, 0, 1, 2]),
        (-1, [1i8, 2, 3, 0]),
        (5, [3i8, 0, 1, 2]),
    ] {
        let host: Vec<T> = (0..4i8).map(T::from).collect();
        let input = device.upload(&host).expect("input upload");
        let output = device.alloc_zeroed::<T>(4).expect("output alloc");
        ops.roll_into::<1>(
            device,
            hephaestus_core::StridedView::new(&input, &layout),
            &[shift],
            &[0],
            hephaestus_core::StridedView::new(&output, &layout),
        )
        .expect("roll dispatch");

        let expected: Vec<T> = expected.map(T::from).to_vec();
        let mut got = vec![T::from(0i8); 4];
        device.download(&output, &mut got).expect("download");
        assert_eq!(
            got, expected,
            "{name}: 1-D roll by {shift} must match the hand-computed fixture exactly"
        );
    }

    // 2-D roll along both axes: rows shift by 1, then columns by 1.
    let square: Vec<T> = [1i8, 2, 3, 4, 5, 6].map(T::from).to_vec();
    let square_layout = Layout::c_contiguous([2, 3]).expect("square layout");
    let square_input = device.upload(&square).expect("square upload");
    let square_output = device.alloc_zeroed::<T>(6).expect("square output alloc");
    ops.roll_into::<2>(
        device,
        hephaestus_core::StridedView::new(&square_input, &square_layout),
        &[1, 1],
        &[0, 1],
        hephaestus_core::StridedView::new(&square_output, &square_layout),
    )
    .expect("roll dispatch");

    // Rows become [[4, 5, 6], [1, 2, 3]], then columns shift to
    // [[6, 4, 5], [3, 1, 2]].
    let square_expected: Vec<T> = [6i8, 4, 5, 3, 1, 2].map(T::from).to_vec();
    let mut square_got = vec![T::from(0i8); 6];
    device
        .download(&square_output, &mut square_got)
        .expect("download");
    assert_eq!(
        square_got, square_expected,
        "{name}: 2-D roll must match the hand-computed fixture exactly"
    );
}

/// The identity rolls reproduce the input exactly: an empty shift list, a
/// zero shift, a whole-extent shift, cancelling duplicate dims, and a
/// shift along a size-1 dim.
///
/// # Panics
///
/// Panics when any identity roll changes any element.
pub fn assert_roll_identity_cases<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let host: Vec<T> = (0..4i8).map(T::from).collect();
    let layout = Layout::c_contiguous([4]).expect("layout");
    let input = device.upload(&host).expect("input upload");

    // (shifts, dims) pairs that must all act as the identity.
    let cases: [(&[isize], &[usize]); 4] =
        [(&[], &[]), (&[0], &[0]), (&[4], &[0]), (&[1, -1], &[0, 0])];
    for (shifts, dims) in cases {
        let output = device.alloc_zeroed::<T>(4).expect("output alloc");
        ops.roll_into::<1>(
            device,
            hephaestus_core::StridedView::new(&input, &layout),
            shifts,
            dims,
            hephaestus_core::StridedView::new(&output, &layout),
        )
        .expect("identity roll must dispatch");
        let mut got = vec![T::from(0i8); 4];
        device.download(&output, &mut got).expect("download");
        assert_eq!(
            got, host,
            "{name}: identity roll {shifts:?}/{dims:?} must reproduce the input exactly"
        );
    }

    // A shift along a size-1 dim is an identity however large.
    let single: Vec<T> = [1i8, 2, 3].map(T::from).to_vec();
    let single_layout = Layout::c_contiguous([1, 3]).expect("single layout");
    let single_input = device.upload(&single).expect("single upload");
    let single_output = device.alloc_zeroed::<T>(3).expect("single output alloc");
    ops.roll_into::<2>(
        device,
        hephaestus_core::StridedView::new(&single_input, &single_layout),
        &[7],
        &[0],
        hephaestus_core::StridedView::new(&single_output, &single_layout),
    )
    .expect("size-1 roll must dispatch");
    let mut single_got = vec![T::from(0i8); 3];
    device
        .download(&single_output, &mut single_got)
        .expect("download");
    assert_eq!(
        single_got, single,
        "{name}: a roll along a size-1 dim must reproduce the input exactly"
    );
}

/// An empty shape rolls vacuously: matching `[2, 0]` shapes dispatch
/// successfully and write zero cells. No shift normalizes against a zero
/// extent — there is no modulo by zero on any backend.
///
/// # Panics
///
/// Panics when the vacuous roll fails to dispatch.
pub fn assert_roll_of_empty_is_vacuous<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let layout = Layout::c_contiguous([2, 0]).expect("empty layout");
    let input = device.alloc_zeroed::<T>(0).expect("input alloc");
    let output = device.alloc_zeroed::<T>(0).expect("output alloc");

    ops.roll_into::<2>(
        device,
        hephaestus_core::StridedView::new(&input, &layout),
        &[3, -2],
        &[0, 1],
        hephaestus_core::StridedView::new(&output, &layout),
    )
    .expect("vacuous roll must dispatch");
}

/// Invalid geometry must fail typed: a shift/dim length mismatch, an
/// out-of-range dim, and an output shape that is not the input shape each
/// return [`HephaestusError::InvalidConfiguration`] rather than
/// dispatching.
///
/// # Panics
///
/// Panics when any invalid geometry dispatches or fails with another error.
pub fn assert_roll_rejects_invalid_geometry<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let layout = Layout::c_contiguous([2, 4]).expect("layout");
    let input = device.alloc_zeroed::<T>(8).expect("input alloc");
    let output = device.alloc_zeroed::<T>(8).expect("output alloc");
    let view = || hephaestus_core::StridedView::new(&input, &layout);
    let out = || hephaestus_core::StridedView::new(&output, &layout);

    let err = ops
        .roll_into::<2>(device, view(), &[1, 2], &[1], out())
        .expect_err("length mismatch must fail");
    assert!(
        matches!(err, HephaestusError::InvalidConfiguration { .. }),
        "{name}: length mismatch must fail typed, got {err:?}"
    );

    let err = ops
        .roll_into::<2>(device, view(), &[1], &[2], out())
        .expect_err("out-of-range dim must fail");
    assert!(
        matches!(err, HephaestusError::InvalidConfiguration { .. }),
        "{name}: out-of-range dim must fail typed, got {err:?}"
    );

    let wide_layout = Layout::c_contiguous([2, 5]).expect("wide layout");
    let wide = device.alloc_zeroed::<T>(10).expect("wide alloc");
    let err = ops
        .roll_into::<2>(
            device,
            view(),
            &[1],
            &[1],
            hephaestus_core::StridedView::new(&wide, &wide_layout),
        )
        .expect_err("output mismatch must fail");
    assert!(
        matches!(err, HephaestusError::InvalidConfiguration { .. }),
        "{name}: output mismatch must fail typed, got {err:?}"
    );
}

/// An output aliasing the input must fail before mutating anything: reads
/// and writes race across threads, so sharing storage is a dispatch error
/// on every backend, not just the device ones.
///
/// # Panics
///
/// Panics when aliased dispatch succeeds or mutates the shared buffer.
pub fn assert_roll_rejects_aliased_output<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let host: Vec<T> = (0..8i8).map(T::from).collect();
    let layout = Layout::c_contiguous([2, 4]).expect("layout");

    // Both views fit the shared buffer's storage: the geometry is fully
    // valid and only the aliasing fails.
    let shared = device.upload(&host).expect("shared upload");

    let before = device
        .download_owned(&shared)
        .expect("alias fixture download");
    let error = ops
        .roll_into::<2>(
            device,
            hephaestus_core::StridedView::new(&shared, &layout),
            &[1],
            &[1],
            hephaestus_core::StridedView::new(&shared, &layout),
        )
        .expect_err("roll dispatch must reject aliased input/output");
    assert!(
        error.to_string().contains("must not alias"),
        "{name}: unexpected alias error: {error}"
    );
    let after = device
        .download_owned(&shared)
        .expect("alias fixture download");
    assert_eq!(after, before, "{name}: alias rejection mutated input");
}

/// Offset/stride views roll through their logical shape: a `[2, 3]` view
/// with strides `[1, 3]` at offset 1 over
/// `[0, 10, 20, 0, 30, 40, 0, 50, 60]` reads the logical matrix
/// `[[10, 30, 50], [20, 40, 60]]`, and shifting axis 1 by 1 writes
/// `[[50, 10, 30], [60, 20, 40]]` back through the same view. Comparing
/// the full backing proves the untouched cells (0, 3, 6) are never
/// written.
///
/// # Panics
///
/// Panics when the backend disagrees with the fixture.
pub fn assert_roll_strided_contract<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let name = device.backend_name();
    let layout = Layout::try_new([2, 3], [1, 3], 1).expect("strided layout");
    let host: Vec<T> = [0i8, 10, 20, 0, 30, 40, 0, 50, 60].map(T::from).to_vec();
    let input = device.upload(&host).expect("strided upload");
    let output = device.alloc_zeroed::<T>(9).expect("strided output alloc");
    // Pre-fill the output backing with the input image: cells outside the
    // view must survive dispatch untouched.
    device
        .write_buffer(&output, &host)
        .expect("strided output prefill");
    ops.roll_into::<2>(
        device,
        hephaestus_core::StridedView::new(&input, &layout),
        &[isize::MAX, isize::MIN, 2],
        &[1, 1, 1],
        hephaestus_core::StridedView::new(&output, &layout),
    )
    .expect("strided roll dispatch");
    let expected: Vec<T> = [0i8, 50, 60, 0, 10, 20, 0, 30, 40].map(T::from).to_vec();
    let got = device.download_owned(&output).expect("strided download");
    assert_eq!(
        got, expected,
        "{name}: strided roll must match the hand-computed fixture exactly"
    );
}

fn assert_roll_of_reversed_view_with_extreme_shifts<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    let input = device
        .upload(&[9, 0, 1, 2, 3, 9].map(T::from))
        .expect("input");
    let output = device.upload(&[T::from(9); 6]).expect("output");
    let reversed = Layout::try_new([4], [-1], 4).expect("reversed view");
    let dense = Layout::try_new([4], [1], 1).expect("offset output");
    ops.roll_into(
        device,
        hephaestus_core::StridedView::new(&input, &reversed),
        &[isize::MIN, isize::MAX],
        &[0, 0],
        hephaestus_core::StridedView::new(&output, &dense),
    )
    .expect("extreme shifts reduce to -1");
    let mut actual = [T::from(0); 6];
    device.download(&output, &mut actual).expect("download");
    assert_eq!(
        actual,
        [9, 2, 1, 0, 3, 9].map(T::from),
        "{}: reversed roll",
        device.backend_name()
    );
}

/// Run every clause in this module against one backend.
///
/// # Panics
///
/// Panics with the first violated clause.
pub fn assert_roll_contract<D, R, T>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RollOps<D, T>,
    T: leto_ops::Scalar + From<i8> + eunomia::Pod,
{
    assert_roll_value_contract(device, ops);
    assert_roll_identity_cases(device, ops);
    assert_roll_of_empty_is_vacuous(device, ops);
    assert_roll_rejects_invalid_geometry(device, ops);
    assert_roll_rejects_aliased_output(device, ops);
    assert_roll_strided_contract(device, ops);
    assert_roll_of_reversed_view_with_extreme_shifts(device, ops);
}
