//! Adjacent old/selected production path comparisons on one exact device.
use super::{device, equal_bits, factor, run_q};

pub(super) fn qualify(shapes: &[(usize, usize, usize)]) {
    let mut qualified = true;
    for &(m, n, repetitions) in shapes {
        let device = device();
        let (_, decomp) = factor(&device, m, n);
        let (old, old_submit, old_wait, old_requests) = run_q(&device, &decomp, true);
        let (new, new_submit, new_wait, new_requests) = run_q(&device, &decomp, false);
        equal_bits(&old, &new);
        assert_eq!(old_requests, new_requests);
        eprintln!(
            "qr-tile shape={m}x{n} cold A submit={old_submit} wait={old_wait} B submit={new_submit} wait={new_wait}"
        );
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
        // Preserve every predeclared gate, but gather the next independent
        // shape even if this one regresses. The test still fails as a whole.
        qualified &= ratio <= bound && total <= 1.05;
    }
    assert!(qualified, "one or more paired performance criteria failed");
}
