//! Shared test-only progress and failure aggregation, also exercised by the
//! synthetic nextest timeout controls without a GPU or workspace dependencies.

use std::{
    fmt,
    io::{self, Write},
    time::{Duration, Instant},
};

// Write to the process stderr (not libtest's thread-local capture), so nextest
// retains completed lines even if it terminates this test before it returns.
pub(crate) fn contract_progress(args: fmt::Arguments<'_>) {
    let mut stderr = io::stderr().lock();
    writeln!(stderr, "{args}").expect("write WGPU contract progress");
    stderr.flush().expect("flush WGPU contract progress");
}

pub(crate) fn report_unavailable_adapter(error: &impl fmt::Display, require_metal: bool) {
    if require_metal || std::env::var_os("HEPHAESTUS_WGPU_REQUIRE_DEVICE").is_some() {
        panic!("WGPU adapter required, but acquisition failed: {error}");
    }
    eprintln!("skipping WGPU integration contracts: adapter unavailable");
}

// The bounded ranking is exercised directly by the existing success fixture.
pub(crate) fn record_slowest<'a>(
    slowest: &mut [(&'a str, Duration); 10],
    recorded: &mut usize,
    name: &'a str,
    elapsed: Duration,
) {
    let rank = slowest[..*recorded]
        .iter()
        .position(|&(_, previous)| elapsed > previous)
        .unwrap_or(*recorded);
    if rank < slowest.len() {
        let last = (*recorded).min(slowest.len() - 1);
        slowest[rank..=last].rotate_right(1);
        slowest[rank] = (name, elapsed);
        *recorded = (*recorded + 1).min(slowest.len());
    }
}

pub(crate) fn run_contract_cases(cases: &[(&str, fn())]) {
    let verbose = std::env::var_os("HEPHAESTUS_CONTRACT_TIMING").is_some_and(|v| v == "1");
    let suite_start = Instant::now();
    // Only the ten longest cases are reported; keep them in rank order on the
    // stack instead of accumulating an allocation for the entire inventory.
    let mut slowest = [("", Duration::ZERO); 10];
    let mut recorded = 0;
    let mut failures = Vec::new();
    for (index, &(name, case)) in cases.iter().enumerate() {
        let ordinal = index + 1;
        // The ordered machine trace supplies all start/end evidence, including
        // the former verbose and >=2s status messages, without a second log.
        contract_progress(format_args!(
            "wgpu-contract {ordinal}/{} begin {name}",
            cases.len()
        ));
        let start = Instant::now();
        let failed = std::panic::catch_unwind(case).is_err();
        let elapsed = start.elapsed();
        contract_progress(format_args!(
            "wgpu-contract {ordinal}/{} end {name} elapsed_ms={} failed={failed}",
            cases.len(),
            elapsed.as_millis()
        ));
        if failed {
            failures.push(name);
        }
        record_slowest(&mut slowest, &mut recorded, name, elapsed);
    }

    // Preserve the owner-provided optional/slow-suite summary in the shared
    // trace implementation; timeout evidence remains in completed lines.
    let total = suite_start.elapsed();
    if verbose || total >= Duration::from_secs(15) {
        contract_progress(format_args!(
            "[contract summary] {} cases in {:.2} s; top 10 slowest:",
            cases.len(),
            total.as_secs_f64()
        ));
        for &(name, elapsed) in &slowest[..recorded] {
            contract_progress(format_args!(
                "  {:>8.1} ms  {name}",
                elapsed.as_secs_f64() * 1_000.0
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "integration contract cases failed: {}",
        failures.join(", ")
    );
}
