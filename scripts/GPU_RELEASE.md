# WGPU and Metal release qualification

The automatic publisher uses literal Atlas cohorts. Keep the cohort versions in
`.github/workflows/rust-release.yml` synchronized with the Cargo manifests.
Core can publish first, then Host, CUDA, ROCm and IR. Neither call is allowed to
select WGPU or Metal. WGPU additionally requires the read-only GPU gate, and
Metal requires that gate and the WGPU publisher. Atlas owns version selection,
SemVer, registry packaging, trusted publishing and release tags.

For a master push or scheduled release, both backend workflows must have a
unique successful first push run on that exact master SHA. The gate checks the
repository, path, event, branch, attempt, completed job, and mandatory steps.
It waits up to 80 minutes of polling intervals for missing or unfinished work.
A failed job is terminal. Missing, stale, retried, cancelled, duplicate and
partial results fail closed. Expired Actions history requires fresh
qualification on a new master revision. No earlier revision, PR or index
entry can substitute for a qualifying push. Only the release workflow has
publish permissions. The gate receives only read access to contents and runs.

Legacy crate-prefixed WGPU and Metal releases require immutable tags because
the pinned shared workflow checks out the tag again. Mutable GPU tags are
rejected. The regular automatic publisher uses the triggering commit directly.
Other crate tags keep the existing validation and SemVer path. Manual dispatch
is validation only. This change does not implement cross-revision reuse of
archive receipts (Atlas #1012), a fleet-wide update sweep (#1014), or the
separate provider cohort migration (#703).

## Evidence

The backend shell exits on the first failed command. Both jobs run the existing
full suite, require the isolated QR case, then run the aggregate again in a
fresh process. Metal also retains the minimal suite. Every pass is mandatory,
including all 241 default and 192 minimal cases, at the existing 30/60 second
thresholds. The verifier checks matching adapter descriptions, case ordering,
complete phase markers, and passing nextest records. The Linux synthetic
controls intentionally include failures and run outside these real-device logs.

Host Q runs after queue submission and before download. The readback interval
includes only the remaining device work and transfer. Compare total QR case
times across this change. Never interpret that interval as total GPU time.

Run `python3 scripts/test_gpu_release.py -v` with PyYAML to exercise the
offline controls and check the actual workflow graph.
