//! Standalone test binary, copied into a temporary dependency-free Cargo
//! workspace by the CI control. It intentionally fails in the negative modes.

mod contract_trace;
use contract_trace::{
    contract_progress, record_slowest, report_unavailable_adapter, run_contract_cases,
};
use std::time::Duration;

fn completed() {}

fn timed_out() {
    // Longer than the existing nextest 60-second termination threshold, but
    // finite even if that threshold is accidentally disabled.
    std::thread::sleep(Duration::from_secs(70));
    panic!("nextest timeout was not enforced");
}

fn caught_panic() {
    panic!("synthetic contract panic");
}

#[test]
fn integration_contract_cases_share_process_devices() {
    match std::env::var("WGPU_CONTRACT_PROGRESS_CONTROL").unwrap().as_str() {
        "success" => {
            let mut slowest = [("", Duration::ZERO); 10];
            let mut recorded = 0;
            let values = [
                ("zero", 0),
                ("first-tie", 8),
                ("small", 1),
                ("large", 20),
                ("second-tie", 8),
                ("middle", 9),
                ("four", 4),
                ("five", 5),
                ("six", 6),
                ("seven", 7),
                ("second-largest", 19),
                ("eleven", 11),
            ];
            for (name, ms) in values {
                record_slowest(&mut slowest, &mut recorded, name, Duration::from_millis(ms));
            }
            assert_eq!(recorded, 10);
            assert_eq!(
                slowest.map(|(name, _)| name),
                [
                    "large", "second-largest", "eleven", "middle", "first-tie", "second-tie",
                    "seven", "six", "five", "four",
                ]
            );
            run_contract_cases(&[("completed", completed)]);
        }
        "timeout" => run_contract_cases(&[("completed", completed), ("timed_out", timed_out)]),
        "panic" => run_contract_cases(&[("caught_panic", caught_panic), ("continued", completed)]),
        "adapter" => {
            contract_progress(format_args!("wgpu-contract device begin"));
            report_unavailable_adapter(&"synthetic unsupported adapter", false);
            contract_progress(format_args!("wgpu-contract device end"));
        }
        other => panic!("unknown progress control: {other}"),
    }
}
