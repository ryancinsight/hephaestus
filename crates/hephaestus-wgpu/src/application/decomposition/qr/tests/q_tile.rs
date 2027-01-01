//! Explicit same-adapter historical/tiled Q qualification; not the aggregate contract.
use super::super::accumulate::{QAccumulateKernel, QKernel};
use super::super::api::qr_decompose_blocked;
use super::super::panel::GpuQrDecomposition;
use crate::application::strided::StridedOperand;
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::ComputeDevice;
use std::time::Instant;

mod factor_receipt;
mod frozen_factor;

struct HistoricalQ;

impl QKernel for HistoricalQ {
    const COLUMNS_PER_GROUP: u32 = 1;

    fn shader_source() -> String {
        include_str!("q_tile_portable/q_accumulate_baseline.wgsl").to_owned()
    }
}

fn device() -> WgpuDevice {
    let device = WgpuDevice::try_default("qr-tile-qualification").expect("mandatory adapter");
    let info = device.adapter_info().expect("adapter identity");
    match std::env::consts::OS {
        "linux" => {
            assert_eq!(info.backend, wgpu::Backend::Vulkan);
            assert_eq!(info.device_type, wgpu::DeviceType::Cpu);
            assert!(info.name.to_ascii_lowercase().contains("llvmpipe"));
        }
        "macos" => {
            assert_eq!(info.backend, wgpu::Backend::Metal);
            assert!(matches!(
                info.device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
            ));
        }
        os => panic!("unsupported qualification lane: {os}"),
    }
    eprintln!("qr-tile adapter={info:?}");
    device
}

fn factor(device: &WgpuDevice, m: usize, n: usize) -> (Vec<f32>, GpuQrDecomposition) {
    let a = (0..m * n)
        .map(|i| {
            let (row, col) = (i / n, i % n);
            if row == col {
                5.0
            } else {
                0.01 / (1.0 + row.abs_diff(col) as f32)
            }
        })
        .collect::<Vec<_>>();
    let matrix = device.upload(&a).expect("upload QR fixture matrix");
    let layout = leto::Layout::c_contiguous([m, n]).expect("valid QR fixture layout");
    let start = Instant::now();
    let decomp = qr_decompose_blocked(
        device,
        StridedOperand {
            buffer: &matrix,
            layout: &layout,
        },
    )
    .expect("factor QR fixture on mandatory adapter");
    eprintln!(
        "qr-tile shape={m}x{n} phase=factor ns={}",
        start.elapsed().as_nanos()
    );
    factor_receipt::record(&decomp);
    (a, decomp)
}

fn run_q(
    device: &WgpuDevice,
    decomp: &GpuQrDecomposition,
    historical: bool,
) -> (Vec<f32>, u128, u128, u64) {
    let (m, _) = decomp.shape();
    let mut out = vec![0.0; m * m];
    let before = device.storage_pool_stats();
    let start = Instant::now();
    let q = if historical {
        decomp
            .accumulate_q_with::<HistoricalQ>(device)
            .expect("accumulate historical Q on device")
    } else {
        decomp
            .accumulate_q(device)
            .expect("accumulate tiled Q on device")
    };
    let submit = start.elapsed().as_nanos();
    let start = Instant::now();
    device
        .download(&q, &mut out)
        .expect("read back accumulated Q");
    let wait = start.elapsed().as_nanos();
    let after = device.storage_pool_stats();
    // Slab requests are observable, not full backend allocator accounting.
    let requests = after.hits - before.hits + after.misses - before.misses;
    eprintln!("qr-tile storage before={before:?} after={after:?}");
    (out, submit, wait, requests)
}

fn equal_bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(x.is_finite() && y.is_finite());
        assert_eq!(x.to_bits(), y.to_bits(), "Q[{i}] {x} != {y}");
    }
}

fn compare_host_q(q: &[f32], expected: &[f32], m: usize, n: usize) {
    assert_eq!(q.len(), m * m, "device Q length");
    assert_eq!(expected.len(), m * m, "host Q length");
    // Host reference is sequential per reflector; the GPU reduction is a tree.
    let tolerance = 2.0 * (m * n.min(m)) as f32 * f32::EPSILON;
    for (&x, &y) in q.iter().zip(expected) {
        assert!((x - y).abs() <= tolerance);
    }
}

fn source_contract_controls() {
    use std::any::TypeId;
    assert_ne!(
        TypeId::of::<HistoricalQ>(),
        TypeId::of::<QAccumulateKernel>()
    );
    assert_eq!(HistoricalQ::COLUMNS_PER_GROUP, 1);
    assert_eq!(QAccumulateKernel::COLUMNS_PER_GROUP, 4);
    for m in 0..300u32 {
        let old_groups = m.div_ceil(HistoricalQ::COLUMNS_PER_GROUP);
        let new_groups = m.div_ceil(QAccumulateKernel::COLUMNS_PER_GROUP);
        assert_eq!(old_groups, m);
        assert_eq!(new_groups, m.div_ceil(4));
        if m > 0 {
            assert!((new_groups - 1) * 4 < m && new_groups * 4 >= m);
        }
    }
    // A zip-only oracle would accept this truncated host result, even if
    // every available pair matches. Require exact lengths first.
    compare_host_q(&[1.0, 0.0, 0.0, 1.0], &[1.0, 0.0, 0.0, 1.0], 2, 2);
    assert!(
        std::panic::catch_unwind(|| {
            compare_host_q(&[1.0, 0.0, 0.0, 1.0], &[1.0], 2, 2);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            compare_host_q(&[1.0], &[1.0, 0.0, 0.0, 1.0], 2, 2);
        })
        .is_err()
    );
}

fn numerical(a: &[f32], decomp: &GpuQrDecomposition, q: &[f32]) {
    let (m, n) = decomp.shape();
    let start = Instant::now();
    let host = decomp.inner().q();
    let expected = leto::Storage::as_slice(host.storage());
    eprintln!(
        "qr-tile shape={m}x{n} phase=host-q ns={}",
        start.elapsed().as_nanos()
    );
    let start = Instant::now();
    compare_host_q(q, expected, m, n);

    // Independent f64 reconstruction uses the actual stored triangular R.
    let r = decomp.inner().r();
    let r = leto::Storage::as_slice(r.storage());
    let mut squared_error = 0.0;
    let mut squared_norm = 0.0;
    for row in 0..m {
        for col in 0..n {
            let mut reconstructed = 0.0;
            for k in 0..=col {
                reconstructed += f64::from(q[row * m + k]) * f64::from(r[k * n + col]);
            }
            let orig = f64::from(a[row * n + col]);
            squared_error += (reconstructed - orig).powi(2);
            squared_norm += orig.powi(2);
        }
    }
    let bound = 8.0 * f64::from(f32::EPSILON) * n.max(1) as f64;
    if squared_norm > 0.0 {
        assert!((squared_error / squared_norm).sqrt() <= bound);
    }
    // At the target use selected cross-tile columns, not an expensive m^3
    // duplicate of the existing full Gram schedule test.
    let columns = [0, 1, 3, 4, 63, 64, 65, 127, 128, m.saturating_sub(1)];
    for &i in columns.iter().filter(|&&i| i < m) {
        for &j in columns.iter().filter(|&&j| j < m) {
            let dot = (0..m)
                .map(|k| f64::from(q[k * m + i]) * f64::from(q[k * m + j]))
                .sum::<f64>();
            assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() <= bound);
        }
    }
    eprintln!(
        "qr-tile shape={m}x{n} phase=compare ns={}",
        start.elapsed().as_nanos()
    );
}

#[test]
#[ignore = "explicit mandatory GPU qualification, independent of the original aggregate"]
fn q_tile_same_adapter_bytes_and_reconstruction() {
    source_contract_controls();
    let device = device();
    for (m, n) in [
        (0, 0),
        (3, 0),
        (1, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (63, 7),
        (64, 7),
        (65, 7),
        (255, 9),
        (256, 9),
        (257, 9),
        (70, 35),
        (2048, 129),
    ] {
        let (a, decomp) = factor(&device, m, n);
        let (old, _, _, old_requests) = run_q(&device, &decomp, true);
        let (new, _, _, new_requests) = run_q(&device, &decomp, false);
        equal_bits(&old, &new);
        assert_eq!(old_requests, new_requests, "shape={m}x{n}");
        numerical(&a, &decomp, &new);
    }

    frozen_factor::verify(&device);

    // Raw packed reflector contract: wide shape and zero-beta signed-zero
    // update are not accepted by the public tall-matrix factorization entry.
    let (m, n) = (5, 7);
    let mut packed = vec![0.0f32; m * n];
    packed[n] = -0.0;
    packed[2 * n] = 0.25;
    let decomp = GpuQrDecomposition {
        inner: leto_ops::QrDecomposition::from_raw_parts(
            packed,
            vec![1.0; m],
            vec![0.0, 2.0, 2.0, 2.0, 2.0],
            m,
            n,
        ),
        r: device
            .alloc_zeroed::<f32>(m * n)
            .expect("allocate synthetic triangular storage"),
        rows: m,
        cols: n,
    };
    factor_receipt::record(&decomp);
    let old = run_q(&device, &decomp, true).0;
    let new = run_q(&device, &decomp, false).0;
    equal_bits(&old, &new);
    for row in 0..m {
        for col in 0..m {
            let expected = if row != col {
                0.0
            } else if row == 0 {
                1.0
            } else {
                -1.0
            };
            assert_eq!(new[row * m + col], expected);
        }
    }
}

#[test]
#[ignore = "explicit paired native benchmark, not the original aggregate"]
fn q_tile_same_adapter_paired_phases() {
    for (m, n) in [(70, 35), (2048, 129)] {
        let device = device();
        let (_, decomp) = factor(&device, m, n);
        let (old, old_submit, old_wait, old_requests) = run_q(&device, &decomp, true);
        let (new, new_submit, new_wait, new_requests) = run_q(&device, &decomp, false);
        equal_bits(&old, &new);
        assert_eq!(old_requests, new_requests);
        eprintln!(
            "qr-tile shape={m}x{n} cold A submit={old_submit} wait={old_wait} B submit={new_submit} wait={new_wait}"
        );
        let repetitions = if m < 100 { 64 } else { 1 };
        let mut ratios = [0.0f64; 4];
        let mut totals = [0.0f64; 4];
        for (pair, order) in [[true, false], [false, true], [false, true], [true, false]]
            .into_iter()
            .enumerate()
        {
            let mut submit = [0u128; 2];
            let mut wait = [0u128; 2];
            for historical in order {
                let role = usize::from(!historical);
                for sample in 0..repetitions {
                    let (q, s, w, requests) = run_q(&device, &decomp, historical);
                    equal_bits(&old, &q);
                    assert_eq!(requests, old_requests);
                    eprintln!(
                        "qr-tile shape={m}x{n} pair={pair} role={role} sample={sample} submit_ns={s} wait_ns={w} requests={requests}"
                    );
                    submit[role] += s;
                    wait[role] += w;
                }
            }
            assert!(
                wait[0] >= 5_000_000 && wait[1] >= 5_000_000,
                "insufficient measurement window"
            );
            ratios[pair] = wait[1] as f64 / wait[0] as f64;
            totals[pair] = (submit[1] + wait[1]) as f64 / (submit[0] + wait[0]) as f64;
        }
        ratios.sort_by(f64::total_cmp);
        totals.sort_by(f64::total_cmp);
        let ratio = (ratios[1] + ratios[2]) * 0.5;
        let total = (totals[1] + totals[2]) * 0.5;
        let bound = if m >= 2048 { 0.90 } else { 1.05 };
        eprintln!("qr-tile shape={m}x{n} median wait_ratio={ratio} total_ratio={total}");
        assert!(ratio <= bound && total <= 1.05);
    }
}

#[test]
#[ignore = "explicit native WGPU buffer request accounting, outside timed pairs"]
fn q_tile_same_adapter_buffer_requests() {
    use crate::infrastructure::device::qualification_allocations::{BufferRequests, measure};
    for (m, n) in [(70, 35), (2048, 129)] {
        let device = device();
        let (_, decomp) = factor(&device, m, n);
        // Separate cold allocation observations from warmed roles.
        let ((old, _, _, _), old_cold) = measure(|| run_q(&device, &decomp, true));
        let ((new, _, _, _), new_cold) = measure(|| run_q(&device, &decomp, false));
        equal_bits(&old, &new);
        eprintln!("qr-tile shape={m}x{n} cold-buffer-requests A={old_cold:?} B={new_cold:?}");
        let lower_bound = u64::try_from(4 * m * m + 4 * m * n + 8 * n)
            .expect("fixture allocation bound fits u64");
        // Identity output, packed factor, and reflector buffer cannot vanish
        // from this allocation instrument; staging/uniform cache reuse varies.
        for order in [[true, false], [false, true]] {
            let mut requests = [BufferRequests::default(); 2];
            for historical in order {
                let ((q, _, _, _), counts) = measure(|| run_q(&device, &decomp, historical));
                equal_bits(&old, &q);
                assert!(counts.count >= 3 && counts.bytes >= lower_bound);
                requests[usize::from(!historical)] = counts;
            }
            eprintln!(
                "qr-tile shape={m}x{n} warm-buffer-requests order={order:?} A={:?} B={:?}",
                requests[0], requests[1]
            );
            assert_eq!(requests[0], requests[1]);
        }
    }
}
