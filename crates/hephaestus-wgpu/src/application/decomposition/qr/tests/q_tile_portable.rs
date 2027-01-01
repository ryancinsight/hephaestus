//! Same-device correctness for selected and forced four-column accumulation.
//! The original shader asset is shared; captured synthetic factors are test-only.

use super::super::accumulate::{
    QAccumulateKernel, QKernel, SingleColumnQKernel, use_single_column_q,
};
use super::super::api::qr_decompose_blocked;
use super::super::panel::GpuQrDecomposition;
use crate::application::strided::StridedOperand;
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::ComputeDevice;

mod frozen_factor;

struct HistoricalQ;

impl QKernel for HistoricalQ {
    const COLUMNS_PER_GROUP: u32 = 1;

    fn shader_source() -> String {
        include_str!("../q_accumulate_single.wgsl").to_owned()
    }
}

fn device() -> WgpuDevice {
    // The hosted steps declare the intended lane. An explicitly selected
    // local device is also useful for portable checks, but is not fleet CI.
    let lane = std::env::var("HEPHAESTUS_Q_TILE_REQUIRE_LANE")
        .expect("declare software-vulkan, metal, or selected qualification lane");
    let device = match lane.as_str() {
        "metal" => WgpuDevice::try_metal("qr-tile-portable"),
        "software-vulkan" | "selected" => WgpuDevice::try_default("qr-tile-portable"),
        _ => panic!("unknown QR regression lane: {lane}"),
    }
    .expect("real QR regression adapter required");
    let info = device.adapter_info().expect("actual adapter identity");
    match lane.as_str() {
        "software-vulkan" => {
            assert_eq!(info.backend, wgpu::Backend::Vulkan);
            assert_eq!(info.device_type, wgpu::DeviceType::Cpu);
            assert!(info.name.starts_with("llvmpipe ("));
            assert_eq!(info.driver, "llvmpipe");
            assert!(info.driver_info.starts_with("Mesa "));
        }
        "metal" => {
            assert_eq!(info.backend, wgpu::Backend::Metal);
            assert!(matches!(
                info.device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
            ));
        }
        "selected" => {}
        _ => panic!("unknown QR regression lane: {lane}"),
    }
    eprintln!("qr-tile portable adapter={info:?}");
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
    let decomp = qr_decompose_blocked(
        device,
        StridedOperand {
            buffer: &matrix,
            layout: &layout,
        },
    )
    .expect("factor QR fixture on mandatory adapter");
    (a, decomp)
}

#[derive(Clone, Copy)]
enum QTestRoute {
    Historical,
    Selected,
    FourColumn,
}

fn run_q(device: &WgpuDevice, decomp: &GpuQrDecomposition, route: QTestRoute) -> Vec<f32> {
    let (m, _) = decomp.shape();
    let mut out = vec![0.0; m * m];
    let q = match route {
        QTestRoute::Historical => decomp.accumulate_q_with::<HistoricalQ>(device),
        QTestRoute::Selected => decomp.accumulate_q(device),
        QTestRoute::FourColumn => decomp.accumulate_q_with::<QAccumulateKernel>(device),
    }
    .expect("accumulate actual Q");
    device.download(&q, &mut out).expect("read actual Q");
    out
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
    assert_ne!(
        TypeId::of::<HistoricalQ>(),
        TypeId::of::<SingleColumnQKernel>()
    );
    assert_ne!(
        TypeId::of::<SingleColumnQKernel>(),
        TypeId::of::<QAccumulateKernel>()
    );
    assert_eq!(HistoricalQ::COLUMNS_PER_GROUP, 1);
    assert_eq!(SingleColumnQKernel::COLUMNS_PER_GROUP, 1);
    assert_eq!(QAccumulateKernel::COLUMNS_PER_GROUP, 4);
    assert_eq!(
        SingleColumnQKernel::shader_source(),
        HistoricalQ::shader_source()
    );
    assert_ne!(
        SingleColumnQKernel::shader_source(),
        QAccumulateKernel::shader_source()
    );
    assert!(use_single_column_q(0));
    assert!(use_single_column_q(255));
    assert!(use_single_column_q(256));
    assert!(!use_single_column_q(257));
    assert!(!use_single_column_q(usize::MAX));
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

fn kernel_cell<K: QKernel>(
    device: &WgpuDevice,
) -> Option<std::sync::Arc<std::sync::OnceLock<wgpu::ComputePipeline>>> {
    let key = (
        std::any::TypeId::of::<K>(),
        std::any::TypeId::of::<f32>(),
        256,
    );
    device.pipeline_cache.get(&key).expect("QR cache access")
}

fn numerical(a: &[f32], decomp: &GpuQrDecomposition, q: &[f32]) {
    let (m, n) = decomp.shape();
    let host = decomp.inner().q();
    let expected = leto::Storage::as_slice(host.storage());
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
    gram(q, m, n);
}

fn gram(q: &[f32], m: usize, n: usize) {
    assert_eq!(q.len(), m * m);
    let bound = 8.0 * f64::from(f32::EPSILON) * n.max(1) as f64;
    // Exhaust all small/tail column pairs; selected cross-tile columns
    // suffice at large shapes without duplicating the full schedule Gram.
    let boundary_columns = [0, 1, 3, 4, 63, 64, 65, 127, 128, m.saturating_sub(1)];
    let selected = |column: &usize| m <= 70 || boundary_columns.contains(column);
    for i in (0..m).filter(selected) {
        for j in (0..m).filter(selected) {
            let dot = (0..m)
                .map(|k| f64::from(q[k * m + i]) * f64::from(q[k * m + j]))
                .sum::<f64>();
            assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() <= bound);
        }
    }
}

#[test]
#[ignore = "explicit selected-device correctness qualification, separate from the original aggregate"]
fn tiled_q_preserves_historical_bits_and_numerical_contract() {
    source_contract_controls();
    let device = device();
    // Fresh device: neither production strategy nor the distinct test-only
    // baseline may have been compiled before its first nonempty QR call.
    assert!(kernel_cell::<HistoricalQ>(&device).is_none());
    assert!(kernel_cell::<SingleColumnQKernel>(&device).is_none());
    assert!(kernel_cell::<QAccumulateKernel>(&device).is_none());
    let mut single_cell = None;
    let mut tiled_cell = None;
    for (m, n) in [
        // Selected tall boundary first, before any forced tiled call may
        // populate the cache. An all-single routing defect must fail here.
        (257, 1),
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
        (255, 1),
        (256, 1),
        (255, 35),
        (256, 35),
        (257, 35),
        (70, 35),
        (2048, 129),
    ] {
        let (a, decomp) = factor(&device, m, n);
        let old = run_q(&device, &decomp, QTestRoute::Historical);
        let new = run_q(&device, &decomp, QTestRoute::Selected);
        equal_bits(&old, &new);
        numerical(&a, &decomp, &new);
        if !use_single_column_q(m) && tiled_cell.is_none() {
            assert!(kernel_cell::<SingleColumnQKernel>(&device).is_none());
            let tiled = kernel_cell::<QAccumulateKernel>(&device)
                .expect("selected tall-shape pipeline before any forced tiled call");
            let historical = kernel_cell::<HistoricalQ>(&device).expect("baseline pipeline");
            assert!(!std::sync::Arc::ptr_eq(&tiled, &historical));
            tiled_cell = Some(tiled);
        }
        // The short production path must not hide a defect in the tiled
        // shader. Preserve every prior tiled numerical/bitwise witness.
        if use_single_column_q(m) && m.min(n) != 0 {
            let single =
                kernel_cell::<SingleColumnQKernel>(&device).expect("selected short-shape pipeline");
            if let Some(ref previous) = single_cell {
                assert!(std::sync::Arc::ptr_eq(previous, &single));
            } else {
                let tiled = tiled_cell.as_ref().expect("tall shape precedes short");
                let historical = kernel_cell::<HistoricalQ>(&device).expect("baseline pipeline");
                assert!(!std::sync::Arc::ptr_eq(&single, tiled));
                assert!(!std::sync::Arc::ptr_eq(&single, &historical));
                single_cell = Some(single);
            }
            let tiled = run_q(&device, &decomp, QTestRoute::FourColumn);
            equal_bits(&old, &tiled);
            numerical(&a, &decomp, &tiled);
        }
        if m.min(n) != 0 {
            let tiled = kernel_cell::<QAccumulateKernel>(&device)
                .expect("selected or forced tiled pipeline");
            let previous = tiled_cell.as_ref().expect("selected tall-shape pipeline");
            assert!(std::sync::Arc::ptr_eq(previous, &tiled));
        }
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
    let old = run_q(&device, &decomp, QTestRoute::Historical);
    let new = run_q(&device, &decomp, QTestRoute::Selected);
    equal_bits(&old, &new);
    let tiled = run_q(&device, &decomp, QTestRoute::FourColumn);
    equal_bits(&old, &tiled);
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
