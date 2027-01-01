//! Exact synthetic factor from the native Metal regression. No factorization
//! or backend-specific expected bits: the original shader is the byte oracle.
use super::{GpuQrDecomposition, QTestRoute, compare_host_q, equal_bits, gram, run_q};
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::ComputeDevice;

pub(super) fn verify(device: &WgpuDevice) {
    let bytes = include_bytes!("metal-255x9-factor.bin");
    let (m, n) = (255usize, 9usize);
    assert_eq!(&bytes[..8], b"HEPHQF01");
    for (field, expected) in [m, n, m * n, n, n].into_iter().enumerate() {
        let start = 8 + 8 * field;
        let actual = u64::from_le_bytes(
            bytes[start..start + 8]
                .try_into()
                .expect("exact factor receipt field width"),
        );
        assert_eq!(actual, expected as u64);
    }
    assert_eq!(bytes.len(), 48 + 4 * (m * n + 2 * n));
    let mut words = bytes[48..].chunks_exact(4).map(|word| {
        f32::from_bits(u32::from_le_bytes(
            word.try_into().expect("exact factor element width"),
        ))
    });
    let packed = words.by_ref().take(m * n).collect::<Vec<_>>();
    let heads = words.by_ref().take(n).collect::<Vec<_>>();
    let betas = words.by_ref().take(n).collect::<Vec<_>>();
    assert!(words.next().is_none());

    let decomp = GpuQrDecomposition {
        inner: leto_ops::QrDecomposition::from_raw_parts(packed, heads, betas, m, n),
        r: device
            .alloc_zeroed::<f32>(m * n)
            .expect("allocate frozen reflector fixture storage"),
        rows: m,
        cols: n,
    };
    let old = run_q(device, &decomp, QTestRoute::Historical);
    let selected = run_q(device, &decomp, QTestRoute::Selected);
    let new = run_q(device, &decomp, QTestRoute::FourColumn);
    equal_bits(&old, &selected);
    equal_bits(&old, &new);
    let host = decomp.inner().q();
    compare_host_q(&new, leto::Storage::as_slice(host.storage()), m, n);
    gram(&new, m, n);
    // Independent f64 Householder witness for the retained exact factors.
    // This is additive; it never substitutes for the all-element bit gate.
    let expected = 0.000_500_089_293_926_255_3f64;
    let error = (f64::from(new[3]) - expected).abs();
    // Same independent absolute scale used for the Gram/reconstruction
    // regressions; do not choose a tolerance from the observed discrepancy.
    let bound = 8.0 * f64::from(f32::EPSILON) * n as f64;
    eprintln!("qr-tile frozen-255x9 Q[3] f64 absolute error={error:e}, bound={bound:e}");
    assert!(error <= bound);
}
