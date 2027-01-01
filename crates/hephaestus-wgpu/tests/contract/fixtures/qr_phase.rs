use crate::contract_trace::contract_progress;
use hephaestus_wgpu::ComputeDevice;

// Test-only phase traces preserve both QR routes and the asynchronous boundary.
fn qr_phase_begin(m: usize, n: usize, phase: &str) -> std::time::Instant {
    contract_progress(format_args!("wgpu-contract qr-q {m}x{n} begin {phase}"));
    std::time::Instant::now()
}

fn qr_phase_end(m: usize, n: usize, phase: &str, start: std::time::Instant) {
    contract_progress(format_args!(
        "wgpu-contract qr-q {m}x{n} end {phase} elapsed_ms={}",
        start.elapsed().as_millis()
    ));
}

pub(crate) fn qr_accumulated_q_contract_at_shape(
    device: &hephaestus_wgpu::WgpuDevice,
    m: usize,
    n: usize,
    blocked_route: bool,
) {
    use hephaestus_wgpu::{StridedOperand, qr_decompose_blocked};
    use leto::Layout;

    assert_eq!(
        n.div_ceil(32) > 4 && m >= 2048,
        blocked_route,
        "fixture [{m}, {n}] must land in the intended routing regime"
    );

    let mut matrix_host = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            matrix_host[row * n + col] = if row == col {
                5.0
            } else {
                0.01 / (1.0 + row.abs_diff(col) as f32)
            };
        }
    }
    let matrix = device.upload(&matrix_host).unwrap();
    let layout = Layout::c_contiguous([m, n]).unwrap();
    let start = qr_phase_begin(m, n, "factor");
    let decomp = qr_decompose_blocked(
        device,
        StridedOperand {
            buffer: &matrix,
            layout: &layout,
        },
    )
    .unwrap();

    qr_phase_end(m, n, "factor", start);
    let start = qr_phase_begin(m, n, "submit-q");
    let q_buffer = decomp.accumulate_q(device).unwrap();
    qr_phase_end(m, n, "submit-q", start);
    // Compute the independent host reference while the submitted GPU work
    // is in flight. No extra thread, queue submission or device wait.
    let start = qr_phase_begin(m, n, "host-q");
    let q_host_array = decomp.inner().q();
    qr_phase_end(m, n, "host-q", start);
    assert_eq!(q_host_array.shape(), [m, m]);
    let q_host = leto::Storage::as_slice(q_host_array.storage());

    let mut q_gpu = vec![0.0f32; m * m];
    // This measures only the remaining queue wait and readback. The host
    // phase above can overlap device execution, especially on hardware.
    let start = qr_phase_begin(m, n, "wait-and-download-q");
    device.download(&q_buffer, &mut q_gpu).unwrap();
    qr_phase_end(m, n, "wait-and-download-q", start);

    // Both apply the same min(m, n) reflectors to the same identity and differ
    // only in how each dot product vᵀ·q is summed — the host sequentially, the
    // device as a 256-way tree. Accumulating a product of computed Householder
    // reflectors is backward stable with ‖Q̂ − Q‖ ≤ c(m, n)·ε, c(m, n) ≤
    // m·min(m, n) (Higham, *Accuracy and Stability*, ch. 19): each reflector is
    // orthogonal, so earlier rounding is transported rather than amplified, and
    // Q's columns are unit-norm, so the ‖v‖₂‖q‖₂ factors are O(1). The tree
    // reduction's own bound is the smaller of the two (depth log₂256 + m/256
    // against the host's m), so the sum of both bounds covers their difference.
    let start = qr_phase_begin(m, n, "compare-q");
    let tolerance = 2.0 * (m * n.min(m)) as f32 * f32::EPSILON;
    for row in 0..m {
        for col in 0..m {
            let index = row * m + col;
            let delta = (q_gpu[index] - q_host[index]).abs();
            assert!(
                delta <= tolerance,
                "device Q disagrees with the host reference at Q[{row}, {col}] for [{m}, {n}]: device {}, host {}, delta {delta} exceeds {tolerance}",
                q_gpu[index],
                q_host[index]
            );
        }
    }

    qr_phase_end(m, n, "compare-q", start);

    // Orthogonality (QᵀQ against I, order-independent) lives in the
    // `qr::tests::blocked_schedule_accumulates_orthogonal_q` unit test, which
    // drives the shared schedule directly at 160×129: five panels exercise
    // the multi-panel walk while the m×m Gram stays cheap. Repeating it here
    // would pay a 2048³ Gram for the same schedule property.
}
