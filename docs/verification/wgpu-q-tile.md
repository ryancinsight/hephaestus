# WGPU QR four-column accumulation qualification

**Scope:** source candidate only. The baseline is exact draft #713 head
`4699218c4671be6bd30d17131bdba392a120f01c` (tree
`76ea5666eadb8f47bdec6c42835369ad5f08a903`). The baseline shader in the
test directory must be byte-identical to that revision's old WGSL. No
publication, release change, provider update, hardware CUDA claim or
change to owner #718's maintenance backport.

## Required native evidence (not yet run)

The original WGPU default aggregate (241 cases, 60 seconds) and Metal
no-default/default aggregates (192/241) remain unchanged. No tightening
or relaxation of their numerical policy or timeout, no extra synchronization
or benchmark inside those aggregates. The explicit new ignored tests are
qualification-only; they must not be counted as executed unless actually run.

Use the existing unprivileged hosted Linux software Vulkan and macOS Metal
lanes, same pinned Rust 1.95.0 and locked dependencies, same
`CARGO_INCREMENTAL=0` and `CARGO_PROFILE_TEST_DEBUG=0` as the current gates.
For each lane run the three exact ignored libtest identities in both the
ordinary test profile and the release profile; fail on zero/multiple tests,
nonzero exit, missing adapter, timeout, missing evidence or any assertion.
Use existing Atlas bounded process/receipt provider where applicable. Each
command must receive a distinct, fresh private absolute factor-artifact directory
(`HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR`); a reused artifact path fails closed.
No registry upload or credential/environment step in this qualification.

```sh
# Set WGPU_BACKEND=vulkan (Ubuntu, llvmpipe CPU) or metal (macOS GPU).
# HEPHAESTUS_WGPU_REQUIRE_DEVICE=1; HEPHAESTUS_METAL_REQUIRE_DEVICE=1 on Metal.
export HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR="$(mktemp -d)"
cargo +1.95.0 test -p hephaestus-wgpu --locked --lib \
  application::decomposition::qr::tests::q_tile::q_tile_same_adapter_bytes_and_reconstruction \
  -- --exact --ignored --nocapture
# Retain the previous artifact directory and its logged hashes.
export HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR="$(mktemp -d)"
cargo +1.95.0 test -p hephaestus-wgpu --locked --lib \
  application::decomposition::qr::tests::q_tile::q_tile_same_adapter_paired_phases \
  -- --exact --ignored --nocapture
# Retain the previous artifact directory and its logged hashes.
export HEPHAESTUS_Q_TILE_FACTOR_ARTIFACT_DIR="$(mktemp -d)"
cargo +1.95.0 test -p hephaestus-wgpu --locked --lib \
  application::decomposition::qr::tests::q_tile::q_tile_same_adapter_buffer_requests \
  -- --exact --ignored --nocapture
# Repeat all three with --release and distinct fresh artifact directories.
```

Verify actual compiled test identity and binary digest per profile, checkout/
merge SHA, baseline and new WGSL SHA-256, lock hash, compiler identity and
actual adapter/driver. The two kernels execute on the same real device
against one immutable packed factor/heads/betas object with identical
identity, packed, reflector, metadata, buffer, bind and submission paths.
The old shader exists only under cfg(test), with a distinct pipeline cache
key. Each private strategy supplies both its shader and its group geometry;
callers cannot combine a cached marker with another shader or tile width.
No alternate production kernel or runtime feature selector.

Each shape writes a synthetic factor receipt before timing: magic HEPHQF01,
five little-endian u64 fields (m,n,packed length,heads length,betas length),
then exact IEEE f32 bits in packed/head/beta order, little endian. Creation is
exclusive; missing path, failure or a preexisting file fails the test. Python
standard SHA-256 hashes the actual artifact, logs digest and byte count; verify
all artifact hashes independently before accepting evidence. Retain the
receipts separately per native profile and exact test. The shared immutable
factor object binds both shader roles even where differing adapters or
profiles independently produce different factors.

Each parity test demands exact output bits (including signed zero), plus
independent sequential host-Q comparison, f64 reconstruction, selected
cross-tile Gram products and an analytic raw wide/zero-beta witness.
The existing full small Gram test and original target contract remain
required. Exact host and device lengths are checked before comparing values; truncated
reference negative controls must reject. Compilation/contraction changes that alter bytes are a hold,
even if the numerical error is small. Empty and ragged, row tails 255–257,
70×35 and 2048×129 explicit cases.

The paired Q benchmark factors once per shape, uses a fresh device for each
shape, records first-use pipeline timings separately (shared identity pipeline
can already be warm for the second role) and then runs four adjacent
AB/BA/BA/AB warm pairs. Both roles use the exact same factor object, same
host output shape and same launch path. Each pair at 70×35 uses 64 repetitions;
2048×129 uses one. Every raw sample reports submit and wait/readback separately,
with byte parity outside the timing window. Reject a pair with <5ms total
wait per role. Predeclared median paired wait ratios ≤0.90 target, ≤1.05
small; median submit+wait ≤1.05 at both. No inferred shader-only timing:
the outstanding kernel and transfer are jointly timed. The parity route logs
factor, host-Q and comparison separately; the original aggregate continues
to log the same phases. Preserve all logs, run/attempt/job/adapter and exact
source identifiers; do not retry to green.

The two kernels use identical global output, packed-factor, reflector and
metadata sizes. Shared scratch is 256×f32 = 1024 bytes and workgroup size is
256, unchanged. No new global buffer, staging or synchronization is requested.
The native tests compare observed storage-pool request counts (hits+misses)
and record each pool snapshot. Ordinary QR storage uses the non-slab path,
so a zero slab count alone is not an allocation result. The separate
accounting test records actual WGPU create_buffer request count and requested
descriptor bytes at the shared synchronous request boundary, including a
retry. Its test-only thread-local scope is inactive in timing pairs (and
absent from production builds), tests both AB and BA after warming, requires
positive counts/bytes at least sufficient for output/packed/reflectors and
exact old/new parity. Cold snapshots are reported separately because the
second role can reuse shared staging/identity setup. This is not driver
physical or host allocator accounting. Host-side launch allocation and output are the same shared code.
Before release, independently measure actual host allocation count/bytes and
native global buffer creation/retention with the existing shared counting
provider or a separately reviewed instrumentation route, with no added
allocations per Q call and no additional global bytes; distinguish pool
retention from process/device peak. No unmeasured peak claim.

Run the original exact baseline and candidate production binaries in
separate clean role roots (same immutable release lock/source inputs, same
adapter and profile, no shared build artifacts) to corroborate same-binary
shader isolation with the unchanged aggregate phase traces. Record raw
phase and total timing, not a predicted speedup. Release remains forbidden
until exact landed WGPU/Metal receipt/cutoff requirements are fulfilled.

## Draft-only workflow

`qr-tile-qualification.yml` runs only on the dedicated same-repository draft
branch, never default-branch pushes, tags or release events. It uses actual
hosted Vulkan and Metal, pinned Python 3.11, Rust 1.95.0 and nextest 0.9.140.
The workflow cannot upload a crate. Its only upload is the synthetic test
evidence artifact. Each baseline/candidate mode and candidate test/release
libtest gets its own fresh private artifact, build and target roots. Both
role clones are checked before and after every role by the landed Atlas
strict checkout provider at immutable pin
`8ca6434e3627879b75ddefe9ea76d02091716078`, rejecting hidden index flags,
mutated tracked bytes, ignored inputs, redirected history and foreign
origins. The exact Git-committed provider bytes are loaded without a second
module lookup or stale import/bytecode. That pin also supplies bounded
process supervision and output limits. AdapterInfo uses the previously
reviewed quote-aware schema, requiring actual Mesa llvmpipe CPU Vulkan or
Metal GPU; original/explicit role identities must match. Cargo metadata
and compiler artifacts must name the exact committed workspace library,
native host target, default feature set, and requested test/release
profiles. Cargo 1.95 reports test executables within the distinct role-owned
build directory (`build/<host>/<debug|release>/deps/<binary>-<hash>`),
not its final-artifact target directory. Require that exact executable
location, canonical roots, regular single-link file, and hash/inode before
and after running; the nextest inventory must still name the exact separate
target directory. Duplicate and nonfinite JSON is rejected. The
original full aggregate is separately run in both baseline and candidate;
on Metal both no-default and default scopes run unchanged. Nextest's actual
binary inventory and SHA-256, source/tree/lock, toolchain and raw logs are
verified before and after. A baseline timeout is retained as a failure,
not discarded or retried, and does not prevent independent candidate work.
The dedicated exact ignored tests run directly from their freshly built and
hashed native libtest binaries on both profiles, rejecting missing or wrong
test identities, artifacts, factor digests, adapter, paired samples and
request counts. The main release remains held even if all these draft-only
checks pass: host allocation measurements and exact landed cutoff receipts
are separate mandatory requirements.

## Metal register-fold correction

Run 53077943662 attempt 1, Metal job 164360629482, reproduced the same
one-ULP mismatch in test and release profiles at 255×9 Q[3]: historical
973281388, register-fold tiled 973281387 (as binary32 bits). All four
original Metal aggregate invocations passed. The explicit byte gate did not,
so there was no paired or allocation claim for that Metal candidate.
The exact synthetic captured factor (SHA-256
`5571a1ffd05aa7d351078426f6e3c98154ec373defa54a1eaa88a940c425a720`)
is retained as an additive test-only witness, independent of refactorings
to the factorization. All original cases and exact bit comparison remain.

Independent binary32 models with the captured factor reproduce historical
bits under the correctly grouped fused-update model and the observed
tiled bits under either reassociation of the four-term first fold. This
supports, but does not prove, fast-math register reassociation in Metal.
The locked wgpu-hal 30.0.2 [Metal compiler setup](https://github.com/gfx-rs/wgpu/blob/v30.0.2/wgpu-hal/src/metal/device.rs)
sets language version and preserveInvariance, not a restrictive math
mode. Apple's [fastMathEnabled](https://developer.apple.com/documentation/metal/mtlcompileoptions/fastmathenabled)
defaults to true; preserveInvariance concerns vertex position.

The correction keeps 256 threads, four adjacent columns, 1024 bytes shared
scratch and the same global buffers. For each half of 64 logical row lanes,
the physical lower/upper halves produce the two old width-128 operands in
parallel. A rotated logical slot forces both operands of each sum to be read
from distinct other invocations after a shared barrier, and another barrier
prevents reuse before all reads. The two width-128 pair results are separately
stored in shared memory; a different rotated reader loads both and performs
the old width-64 sum. Each final logical row has exactly one owner and writes
its combined value to its own permuted slot. The remaining shared reduction
widths 32 through 1, reverse reflector order, per-lane multiply-add and
per-cell update expressions remain unchanged. No divergent branch contains
a barrier, including inactive tail columns. There are 22 group barriers per
reflector rather than the old 12 (or the rejected register-fold candidate's
10); the number of groups remains quarter-scale. This is a structural
rounding boundary, not a native bitwise or performance guarantee. The
symbolic mapping test compares exact ordered reduction trees and covers
ragged tails; the frozen factor repeats the full old/new bit and independent
f64 witness on actual adapters. Fresh native byte, numerical, performance and
allocation gates must still pass without relaxed tolerance or timeout.
