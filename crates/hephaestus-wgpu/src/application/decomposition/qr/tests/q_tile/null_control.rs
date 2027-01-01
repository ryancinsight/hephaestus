//! Read-only null timing controls, not a candidate performance gate.
use super::{HistoricalQ, QKernel, QRoute, WgpuDevice, device, equal_bits, factor, run_q_route};
use crate::application::decomposition::qr::accumulate::{SingleColumnQKernel, use_single_column_q};
use std::any::TypeId;
use std::sync::{Arc, OnceLock};

pub(super) struct HistoricalAlias;

impl QKernel for HistoricalAlias {
    const COLUMNS_PER_GROUP: u32 = 1;

    fn shader_source() -> String {
        HistoricalQ::shader_source()
    }
}

const MODES: [(&str, [QRoute; 2]); 4] = [
    ("old-same", [QRoute::Historical, QRoute::Historical]),
    ("selected-same", [QRoute::Selected, QRoute::Selected]),
    ("old-distinct", [QRoute::Historical, QRoute::Alias]),
    ("selected-distinct", [QRoute::Selected, QRoute::Alias]),
];

type PipelineCell = Arc<OnceLock<wgpu::ComputePipeline>>;

fn cell<K: QKernel>(device: &WgpuDevice) -> Option<PipelineCell> {
    device
        .pipeline_cache
        .get(&(TypeId::of::<K>(), TypeId::of::<f32>(), 256))
        .expect("QR cache access")
}

fn initialized<K: QKernel>(device: &WgpuDevice) -> PipelineCell {
    let cell = cell::<K>(device).expect("warmed QR cache entry");
    assert!(cell.get().is_some());
    cell
}

pub(super) fn qualify() {
    // Exact failed #729 workloads and original repetition counts.
    for (m, n, repetitions) in [(70, 35, 64), (255, 9, 16), (256, 9, 16)] {
        qualify_shape(m, n, repetitions);
    }
}

fn qualify_shape(m: usize, n: usize, repetitions: usize) {
    // One actual device and packed factor per shape; all four conditions
    // share that factor, never a dynamically selected runtime strategy.
    assert!(use_single_column_q(m));
    assert_eq!(HistoricalQ::COLUMNS_PER_GROUP, 1);
    assert_eq!(SingleColumnQKernel::COLUMNS_PER_GROUP, 1);
    assert_eq!(HistoricalAlias::COLUMNS_PER_GROUP, 1);
    assert_eq!(
        SingleColumnQKernel::shader_source(),
        HistoricalQ::shader_source()
    );
    assert_eq!(
        HistoricalAlias::shader_source(),
        HistoricalQ::shader_source()
    );
    let device = device();
    let (_, decomposition) = factor(&device, m, n);
    assert!(cell::<HistoricalQ>(&device).is_none());
    assert!(cell::<SingleColumnQKernel>(&device).is_none());
    assert!(cell::<HistoricalAlias>(&device).is_none());

    let (reference, old_submit, old_wait, requests) =
        run_q_route(&device, &decomposition, QRoute::Historical);
    let (selected, selected_submit, selected_wait, selected_requests) =
        run_q_route(&device, &decomposition, QRoute::Selected);
    let (alias, alias_submit, alias_wait, alias_requests) =
        run_q_route(&device, &decomposition, QRoute::Alias);
    equal_bits(&reference, &selected);
    equal_bits(&reference, &alias);
    assert_eq!(requests, selected_requests);
    assert_eq!(requests, alias_requests);

    let old = initialized::<HistoricalQ>(&device);
    let selected = initialized::<SingleColumnQKernel>(&device);
    let alias = initialized::<HistoricalAlias>(&device);
    assert!(!Arc::ptr_eq(&old, &selected));
    assert!(!Arc::ptr_eq(&old, &alias));
    assert!(!Arc::ptr_eq(&selected, &alias));
    eprintln!("qr-null shape={m}x{n} cache=three-distinct-initialized-cells");

    for (route, submit, wait, count) in [
        ("historical", old_submit, old_wait, requests),
        ("selected", selected_submit, selected_wait, selected_requests),
        ("alias", alias_submit, alias_wait, alias_requests),
    ] {
        eprintln!("qr-null shape={m}x{n} cold={route} submit_ns={submit} wait_ns={wait} requests={count}");
    }

    // Preserve #729 AB/BA/BA/AB role order and sample counts. A Williams
    // square balances positions and all 12 directed adjacent mode pairs.
    let sequences = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    for (pair, order) in [[0, 1], [1, 0], [1, 0], [0, 1]].into_iter().enumerate() {
        for mode_index in sequences[pair] {
            let (mode, handles) = MODES[mode_index];
            let mut wait_totals = [0u128; 2];
            for role in order {
                for sample in 0..repetitions {
                    let (q, submit, wait, observed) =
                        run_q_route(&device, &decomposition, handles[role]);
                    equal_bits(&reference, &q);
                    assert_eq!(observed, requests);
                    wait_totals[role] += wait;
                    let route = match handles[role] {
                        QRoute::Historical => "historical",
                        QRoute::Selected => "selected",
                        QRoute::Alias => "alias",
                    };
                    eprintln!(
                        "qr-null shape={m}x{n} control={mode} pair={pair} role={role} route={route} sample={sample} submit_ns={submit} wait_ns={wait} requests={observed}"
                    );
                }
            }
            assert!(
                wait_totals.into_iter().all(|ns| ns >= 5_000_000),
                "insufficient control measurement window"
            );
        }
    }
    assert!(Arc::ptr_eq(&old, &initialized::<HistoricalQ>(&device)));
    assert!(Arc::ptr_eq(
        &selected,
        &initialized::<SingleColumnQKernel>(&device)
    ));
    assert!(Arc::ptr_eq(
        &alias,
        &initialized::<HistoricalAlias>(&device)
    ));
    eprintln!("qr-null shape={m}x{n} cache=three-original-cells-retained");
}
