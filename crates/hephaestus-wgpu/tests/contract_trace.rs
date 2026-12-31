//! Shared test-only progress and failure aggregation, also exercised by the
//! synthetic nextest timeout controls without a GPU or workspace dependencies.

use std::{
    fmt,
    io::{self, Write},
    time::Instant,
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

pub(crate) fn run_contract_cases(cases: &[(&str, fn())]) {
    let failures = cases
        .iter()
        .enumerate()
        .filter_map(|(index, (name, case))| {
            let ordinal = index + 1;
            contract_progress(format_args!(
                "wgpu-contract {ordinal}/{} begin {name}",
                cases.len()
            ));
            let start = Instant::now();
            let failed = std::panic::catch_unwind(case).is_err();
            contract_progress(format_args!(
                "wgpu-contract {ordinal}/{} end {name} elapsed_ms={} failed={failed}",
                cases.len(),
                start.elapsed().as_millis()
            ));
            failed.then_some(*name)
        })
        .collect::<Vec<_>>();

    assert!(
        failures.is_empty(),
        "integration contract cases failed: {}",
        failures.join(", ")
    );
}
