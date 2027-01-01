# Prospective native trace producer, #709

The R1–R4 parser alone was not connected to CI. The prospective R5/R6
candidate adds typed test-only F64 markers and a draft-only, read-only
inventory-discovery workflow. Neither is connected to a release workflow or
Atlas trusted adapter registry. The proposed draft workflow (not run here)
would collect native diagnostic artifacts using one pinned upload action,
not request tokens, publish, change permissions or authorize production.
The initial discovery stage deliberately cannot manufacture a reviewed
inventory or a trusted receipt.

## Current exact master witness

Base `f4f49c847de08d46895ac9887a332dce8be64c0c` (tree
`c380fe8a03e770842faa578a379aea8b1c80fa7f`). Registration file is byte-identical
to #713; 192 unconditional, 44 decomposition-only, two sparse-only, three
either-feature cases. #718 added an isolated QR test as well; its function is
still called within the full aggregate. Distinguish the inner consolidated
contract and the entire nextest invocation:

| Mode | Native job | Inner cases / seconds | Outer passed / skipped / seconds |
|---|---|---|---|
| Linux Vulkan software default | 164353085127 | 241 / 33.891 | 203 / 5 / 81.824 |
| macOS Metal no-default | 164353084767 | 192 / 25.902 | 192 / 4 / 138.479 |
| macOS Metal default | 164353084767 | 241 / 37.136 | 310 / 5 / 148.401 |
| Separate QR (both shapes) Vulkan | 164353085127 | not aggregate | 1 / 33 / 13.851 |
| Separate QR (both shapes) Metal | 164353084767 | not aggregate | 1 / 33 / 11.428 |

Actual mandatory adapters were Mesa llvmpipe CPU Vulkan and Apple Paravirtual
integrated Metal. The selected aggregate, not the entire outer suite, remains
subject to the original nextest 30-second warning / second period termination.
All three actual aggregate invocations completed the exact registered cases
under 60 seconds. No claim is made for the unrelated #721 experimental shader.

The existing jobs contain no uploaded qualification artifacts. A local parser
replay of the historical official logs separated invocations and recovered
all registered inner cases and QR phase records. It derived outer passed names
from the logs **for diagnostic replay only**; the logs do not expose complete
skipped identities. No actual list, source/toolchain/attempt artifact or
independently reviewed outer inventory is available. The synthetic controls
exercise the parser but are not native evidence.

## Prospective draft inventory workflow (no trusted producer yet)

The dedicated workflow `.github/workflows/native-receipt-draft.yml` is
conditionally runnable only on the same-repository draft
`codex/native-receipt-pilot-709` against exact base master
`f4f49c847de08d46895ac9887a332dce8be64c0c`. It has no push, release,
dispatch, schedule or privileged event trigger; contents:read only, no
release environment, OIDC, API token, or publication route. Checkout
credentials are not persisted; native subprocesses receive a limited
environment, private job Cargo home and distinct build/target roots. All
registered graph identities are unchanged (256 locked packages, official
crates.io registry only outside the workspace, no Apollo). Only the
previously reviewed source paths may differ from the pinned base.
Exact source and locked inputs are checked before and after every role.

Each Linux/macOS lane observes the current modes in original order,
retaining default and no-default features and native adapter requirements.
A fresh private `cargo test --no-run --message-format json` identifies
actual compiler features/profile/source and prebuilt native test binaries.
Each full nextest list before and after its corresponding original run
must match, with regular executable identity, private target/build
location, package source, digest and inode unchanged. Native commands
use the pinned Atlas process-tree supervisor and strict checkout provider;
no local native command was executed for this source candidate.
The raw list, compiler output, process outcomes, hashes, separate trace,
typed observations and projected full candidate inventory are preserved.
Observed inventories are explicitly marked independently_reviewed=false;
self-derived observations do not authorize release qualification. Discovery
and reviewed-list paths use one selection validator: the pinned ignored-only
QR expression has no profile default filter, so any default-filter mismatch
or skipped-default-filter binary fails both paths. Pinned nextest 0.9.140
test_filter.rs checks run-ignored before the exact expression, so nonignored
cases must mismatch as ignored, other ignored cases as expression, and
only the selected ignored QR case may match.

R5 test-only shared F64 helper preserves the exact three original numerical
assertions and acquisition labels/features. It reports typed actual
per-case adapter identity, separately observed adapter-advertised and
logical-device-enabled F64 feature, and exactly one feature-unavailable or
numeric-complete terminal marker; acquisition error/missing identity is
separate and fails the mandatory route rather than silently returning. An
advertised/enabled mismatch is a device contract failure, never treated as
unsupported hardware.
The prospective trace parser requires all three typed results and same
strict actual lane adapter, rejects legacy/silent/foreign/contradictory
results; it does not use archived no-notice behavior to establish success.

Draft artifacts are explicitly named `draft-native-inventory-...`, not
`atlas-qualification-...`, contain no `evidence.json` and set
release_eligible=false. The event context records candidate head, reported PR merge/workflow SHA and
run/attempt/job key without an API token. GitHub documents the pull_request
event SHA as its test merge commit and the workflow SHA as the file's commit.
For this one direct workflow on the PR merge ref the reported merge/workflow
SHA must agree (and agree with the event test-merge SHA if present). If that
exact merge object already exists in the head checkout, verify its exact
ordered parents (base, head), candidate tree, and workflow blob without
checking it out or fetching another object. If absent, label both observed
values unverified; no fallback provenance or lazy fetch. Even valid local
object evidence is not official completed-run proof. Its actual numeric
Actions job ID/attempt/step proof must be authenticated independently
from official completed-run metadata after hosting; candidate payload cannot
supply proof authority. Verify the actual event/ref/list JSON/compiled artifact
shapes through the read-only hosted draft before relying on any of them.
If base advances, the draft guard intentionally fails and a new exact review
is required. No candidate or historical trace proves qualification for a
landed release.

## Subsequent prospective producer requirements

A separately reviewed exact-master manual job should first reproduce the
existing mode setup/actions, locked registry requirements and mandatory
device environment. Preserve the pinned toolchain1.95, nextest0.9.140,
default test profile, original full cases, config and 60-second limit.
Existing independent no-default and default Metal tests remain distinct.
Do not use the synthetic progress controls as native trace input.

For each lane: bind actual repository ID 1265425270, immutable default
master head/ref and exact Actions workflow/run/attempt/job identity using
the shared Atlas completed-run/attempt reference implementation. Verify
registration, config, workspace manifests, lock, workflow and exact toolchain
host, source and binary identity using canonical Atlas strict checkout from
the approved pin, private external build and target roots, actual official
registry source bytes, and the pinned Atlas bounded process supervisor.
Do not allow a user-selected helper, ambient overrides, alternate branch
or candidate data to choose the expected policy. Exact future review must
exclude held dependencies, especially any Apollo lookup. Do not obtain
native results or resolve the graph in this source-only task.

Capture full `cargo +1.95.0 nextest list --message-format json` on each
exact package/feature/profile selection, including the ignored-only QR
selection with the current exact -E expression. Bind this list to verified
Cargo metadata package IDs, actual binary paths and hashes, lock, target
and command identity; confirm the real pinned command schema by an actual
read-only hosted run. Independently review each complete normalized inventory,
including ignored names with mismatch reasons, binary inventory and
explicitly skipped binary status. Do not construct that expected list from
the candidate run being admitted. `inventory.parse_listing` projects the
pinned source-documented test-list schema and compares every reviewed name,
reason and status. Its current type is only a caller-side test seam, not
an authorization. The actual native full-list shape is not yet observed.

Run each existing native command without variation and record separate
bounded raw output per invocation alongside a raw full-list file. Reuse
the previously reviewed strict wgpu-types30.0.2 AdapterInfo helper; if #721
lands first, move it to one canonical location with both consumers importing
it, not duplicate the helper. The parser sees exact ordered registered
inner cases, strict software/native adapter, every selected outer test
and expected skip count, original numerical QR case and phases, exact
isolated ignored selection. It rejects malformed trace pairs, duplicate
markers, wrong adapter, substituted or skipped names and deadline failure.
Nextest Starting binary and skip counts and the selected libtest filtered
count must match the reviewed full listing. Decimal consistency checks bound
serial durations, device acquisition and cases to enclosing libtest/wrapper
time, and QR phases to their exact named case. Integer millisecond truncation
and printed two-/three-decimal rounding are accounted for explicitly, not
inferred from top-ten diagnostic values. The one canonical UUIDv4/default-
profile header precedes the exact Starting row; Summary is the final event.
Dynamic 30-second SLOW rows must correspond to the next serial passing
identity, its reported duration within print precision, and summary count.
Unknown status, retry, abort or trailing events fail closed. The three
source-owned optional-F64 capability notices are accepted only inside their
respective cases; this does not turn a mandatory-adapter skip into a pass.
The observation output enumerates names and count of reported unavailable
cases separately from completed control-flow cases and explicitly marks
numeric execution unverified by this trace, even if no notice is present.

### Optional F64 scope (not a capability admission policy)

Both actual Metal modes report all three registered
`*_contract_f64` cases in
`dense_vector_contracts::wgpu_satisfies_the_dense_vector_contract_f64`,
`dot_contracts::wgpu_satisfies_the_dot_contract_f64`, and
`retained_reduction_contracts::wgpu_satisfies_the_retained_reduction_contract_f64`
as unavailable. Vulkan reports none. That means Metal's 192/241 registered
case closures include three explicit optional capability returns (not numeric
F64 executions); it does not prove every other case executed numerics.
Vulkan's zero notices do not prove any of these three numerically executed
either: the exact source helpers use `.ok()?` on fallible acquisition before
the ShaderF64 check, allowing a silent return on acquisition error. Each F64
helper acquires its own optional-feature device; the mandatory aggregate
adapter observation is not sufficient proof of that per-case device.

Independent review of the prospective policy must explicitly recognize only
these three named optional notices, their source-owned capability scope,
and the actual per-mode native device/feature evidence; do not permit an
unrelated test skip, a mandatory device skip, or an acquisition error as
an optional capability outcome. Require dedicated per-case typed acquisition
success/feature-unavailable/error markers and a positive numeric completion
witness before claiming F64 execution or using such a capability decision
for a production receipt. If no notice is present, keep the named scope
unconfirmed rather than inferring success. The historical Metal3/Vulkan0
observation is not a hardcoded rule for future hardware or a gate to admit
production. No additional native run or admission is performed here.
Require actual process success and full exact source/lock/binary validation
before and after each mode; parser success is no substitute for that.

The future producer must use the existing pinned Atlas qualification
receipt schema rather than mint a second format. Per successful job:
flat exact filenames such as `domain.json`, `wgpu-default.list.json`,
`wgpu-default.trace.log`, `qr-isolated.list.json`, `qr-isolated.trace.log`
(Metal also carries separate no-default/default pairs); `evidence.json`
contains schema1, exact repository numeric ID, branch/source/workflow/run/
attempt/job IDs and SHA-256 of each raw file. Domain inputs additionally
bind the immutable reviewed command/config/registration/toolchain/actual
Cargo metadata and binary identities. The observer must independently
recompute all digests and contract identities; it never trusts domain
self-reported counts or derives approved test lists from that run.

Use the Atlas existing exact upload action pin and artifact naming
`atlas-qualification-{workflow_id}-{run_id}-{attempt}-{job_id}`, with the
adjacent successful marker step printing the actual upload artifact ID and
SHA-256 as specified by the shared verifier. This transport permits only
diagnostic evidence files; no release asset, environment, write permission,
crates.io token or OIDC. Keep production policy and evidence adapter maps
empty. Independently review, then qualify this actual future transport
on both real lanes and exact completed-run verifier. No trusted producer or adapter is supplied here because complete reviewed
full-list contracts and current exact workflow/job/step identities are not
established. First retain actual draft diagnostic artifacts and have a
separate reviewer compare the complete candidate test/ignored names against
the registered source, exact feature graph, and prior native case coverage.
Only then prepare an immutable review policy and separate read-only
Atlas-format transport on an approved landed revision. Draft diagnostics can
never be promoted into a landed release receipt.

## Local source controls

Run `python3 -B -m unittest scripts.native_receipt.test_pilot`.
These deliberately synthetic, dependency-free tests construct current
cardinalities but not real outer test names. They reject target/backend,
missed/duplicated/failed inner or outer names, fabricated or missing skip
identity, bad result/timeout, altered phases, wrong source package
identity and malformed JSON. Local historical replay used exact official
job-log data, but never a synthetic/native label switch into production. A
separate local replay mutated fifteen actual archived Vulkan mode/isolated
traces (wrong wrapper/summary/start counts and order, malformed/extra markers,
misplaced QR, oversized device/case/phase intervals, and wrong filtered count);
all rejected. Seventeen further actual-log mutations (missing/duplicate or
malformed UUID, wrong profile, false/missing/duplicate/late warning, wrong
threshold, unpaired status, retry/abort/trailing events and misplaced capability
notice) also reject. All five original archived mode traces still replay, diagnostic
only. The parser is not a completed/native production qualification.

## Additional source controls for the draft candidate

Use `python3 -B -m unittest scripts.native_receipt.test_pilot scripts.native_receipt.test_capture`.
The typed F64 cases reject absent positive markers, a missing capability result,
acquisition failure, adapter disagreement, duplicate result or contradictory
feature result. The independent R4 historic parser stays separate. Draft
controls exercise exact command selection, one-stream nextest output, full
compiler source/features/profile, private test artifact and hash, draft
repository/ref/head/base/run and workflow scope. Source-only tests do not
prove actual Rust builds, warning-denied lint, provider installation, GitHub
workflow resolution, full nextest list schema or native device results.
