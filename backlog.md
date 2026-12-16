# Backlog — hephaestus

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

<a id="hephaestus-stable-qualification"></a>
## HEPHAESTUS-STABLE-QUALIFICATION — hephaestus stable-release qualification [patch] — todo
- priority: verification; milestone: M-backend-parity; basis: `92cc0ad2b62d`.
- Outcome: deliver the device contracts that Atlas consumers exercise and qualify each advertised backend, release artifact, and downstream integration through 1.0.0. Follow the [release scope](docs/adr/0088-release-scope-1-0.md), [milestone exits](backlog/milestones.md), and [release checklist](docs/release/checklist.md).
- [x] Verify the published Core, WGPU, CUDA, Metal, and ROCm 0.32.0 archives and record the shared Core identity in external consumers. [Publication and integration evidence](gap_audit.md#incremental-release-baseline).
- [ ] Begin with the v0.32.1 Metal sparse acceptance case and the fresh Host/provider graph.
- [ ] Qualify and freeze the critical surface and hardware claims before beta. Attach exact-source release evidence in the checklist.

- Sprint plan: [versioned sprints](docs/release/sprints.md) for every Rust and Python package line through 1.0.0.

<a id="heph-eunomia-010-cohort"></a>
## HEPH-EUNOMIA-010-COHORT — restore provider compatibility [minor] — blocked

- Priority: correctness.
- milestone: M-compute-contracts.
- Outcome: Hephaestus 0.22 consumes one Eunomia 0.10/Leto 0.46 provider identity without Rust implementation changes.
- Scope: workspace/internal and provider versions, canonical lock, pre-1.0 migration and backend CI's exact source graph. Existing macOS/kernel work retains its owner.
- Acceptance: strict workspace Clippy, complete host and available Metal value/rejection tests, docs/doctests, API comparisons and applicable hosted backend CI on the exact candidate.
- Dependency: Moirai #623 and Leto #363 are merged at `44a962f0` and `8b4ab407`; the refreshed lock selects all eight provider defaults. Preserve master #494 (`b91180aa`) as a merge parent. All 204 registry records and every Rust source remain identical to that base.
- Integration record: [PR #493](https://github.com/ryancinsight/hephaestus/pull/493) owns final-head native, portable/Linux-SDK API, hosted backend, fresh-consumer and publication evidence. Merge follows all applicable checks and Leto 0.46 registry receipts; automatic publication is authorized. Manual NVIDIA/AMD hardware execution remains unverified.
- Blocker/receipts (folded from the retired checklist): record the final-head fresh-consumer run, hosted acceptance, and the six 0.22.0 registry receipts on PR #493; the macOS verification checklist (docs/verification/macos/checklist.md) retains its hardware and kernel scope.

<a id="heph-macos-metal-conformance-1"></a>

## HEPH-MACOS-METAL-CONFORMANCE-1 — Canonical Metal provider verification [patch] — todo
- Priority: correctness.
- milestone: M-backend-parity.
- Remaining acceptance: exact-head hosted Metal and required provider gates,
  followed by the authorized provider merge.
- Outcome: macOS CI triggers on WGPU, core, conformance, facade, and test-policy
  changes; it runs minimal/default WGPU and existing Metal contracts with Metal
  acquisition and both required-device flags. Existing public APIs remain stable.
- Design: ADR 0047 makes Metal an adapter of WGPU. FFT, fusion, triangular
  masking, cross product, arg-reduction/top-k, interpolation, and adaptive
  pooling therefore use the existing WGPU implementations on Metal.
- History: the resolved `HEPH-MACOS-METAL-CONFORMANCE-1` entry in `gap_audit.md` holds the evidence and the publication, conversion, calibration, Python link and CUDA portability findings; the scoped [design note](docs/verification/macos/design.md) holds the design.

<a id="heph-shape-ops-provider-1"></a>

## HEPH-SHAPE-OPS-PROVIDER-1 — Device-neutral shape/indexing seam [minor] [arch] — todo
- Current review: Reinventory the operations at `92cc0ad2b62d` before adding a seam. The v0.33 sprint rows cover the current implementations and the Coeus acceptance needed for each family.
- Priority: feature.
- milestone: M-backend-parity. Exit check: its host and WGPU legs run in the M-compute-contracts host
  and WGPU exits, its Metal leg in `HEPH-MACOS-METAL-CONFORMANCE-1`; none exercises CUDA/ROCm (next ladder revision).
- Status: split one op at a time (per ADR 0062's precedent), not one
  `ShapeOps` seam. Delivered: `PadOps` (ADR 0062), `RollOps` (ADR 0069),
  `TriangularOps` (ADR 0070, tril/triu) — all host + wgpu.
- Triangular residual: CUDA and ROCm implement `TriangularOps` (ADR 0070) with contracts in
  `crates/hephaestus-{cuda,rocm}/tests/triangular_contracts.rs`; their required-device runs belong to
  `HEPH-ROLL-F64-GPU-1` and the `assert_backend_contract` fold to `HEPH-BACKEND-CONTRACT-FOLD-1`.
  The canonical WGPU implementation also passes the required-device Metal lane (ADR 0047).
- Outcome: cat, split, stack, gather, scatter, index_select, index_put,
  masked_fill, tile, where, sort, and nonzero remain, implemented
  natively on every accelerator backend (no host round-trip), split into
  their own items as each is taken up.
- Scope: per-op core domain seam + wgpu/cuda/rocm application modules;
  Metal uses WGPU per ADR 0047. Conformance clauses compare against Leto per op.
- Driver: coeus's accelerator bridge has no path for this family today and
  falls back to host execution for every one of these ops (relayed consumer
  audit, 2026-09-26).
- Dependencies: upstream ownership (standards: backend hierarchies) — lands
  here first, generic accelerator layer plus per-vendor device impls only;
  coeus binds afterward.
- Verification: per-op conformance clause across backends, boundary/empty
  cases, strict Clippy, independent review.
- Last-update: 2026-10-12.

<a id="heph-topk-argminmax-provider-1"></a>

## HEPH-TOPK-ARGMINMAX-PROVIDER-1 — CUDA/ROCm for topk/argmax/argmin [minor] — todo
- Priority: feature.
- milestone: M-backend-parity. Exit check: its Metal leg is `HEPH-MACOS-METAL-CONFORMANCE-1`; none
  exercises its CUDA/ROCm outcome, which the next ladder revision decides.
- Status: `ArgReduceOps` (argmax/argmin, ADR 0063) and `TopKOps` (topk, ADR
  0066) both delivered — host + wgpu, differential-tested including tie-break
  cases. Narrowed to the remaining backends and the `assert_backend_contract`
  aggregate fold (deferred until a seam has every provider implementation).
- Outcome: `ArgReduceOps`/`TopKOps` implemented for cuda/rocm. The canonical
  WGPU implementations pass on Metal under HEPH-MACOS-METAL-CONFORMANCE-1.
- Scope: per-backend implementors following the existing wgpu kernels'
  algorithms (host/wgpu already agree on tie-break by construction — matching
  algorithm, not just contract); conformance already covers the shared
  clauses, so this item is implementation-only.
- Driver: coeus consumer audit, 2026-09-26.
- Verification: existing differential + boundary (ties) tests per backend,
  strict Clippy, independent review.
- Last-update: 2026-09-26.

<a id="heph-embedding-gather-provider-1"></a>

## HEPH-EMBEDDING-GATHER-PROVIDER-1 — Embedding-gather gradient (scatter-add) [minor] — todo
- Current review: CUDA and ROCm have gather/scatter-add conformance entry points. v0.33.4 owns exact-source native and Coeus results. The aggregate coverage work runs in v0.35.7.
- Priority: feature.
- milestone: M-backend-parity. Exit check: its Metal leg is `HEPH-MACOS-METAL-CONFORMANCE-1`; none
  exercises its CUDA/ROCm outcome, which the next ladder revision decides.
- Status: `EmbeddingOps::scatter_add_into` delivered per ADR 0087 — host +
  wgpu (two-pass range-check + output-parallel accumulate), ascending
  position-order contract with an order-sensitive conformance fixture, plus
  rejection clauses incl. the empty-table edge. Narrowed to the cuda/rocm
  implementors and the `assert_backend_contract` aggregate fold (deferred
  until a seam has every provider implementation).
- Outcome: `scatter_add_into` implemented for cuda/rocm. The canonical WGPU
  implementation passes on Metal under HEPH-MACOS-METAL-CONFORMANCE-1.
- Scope: per-backend implementors following the existing wgpu kernels'
  algorithms (ascending position order, matching algorithm, not just
  contract); conformance already covers the shared clauses, so this item is
  implementation-only.
- Driver: coeus consumer audit — needed for the embedding-lookup layer's
  training path.
- Verification: existing differential + repeated-index accumulation (incl.
  the order-sensitive fixture) + out-of-range rejection tests per backend,
  strict Clippy, independent review.
- Last-update: 2026-10-20.

<a id="heph-interpolation-provider-1"></a>

## HEPH-INTERPOLATION-PROVIDER-1 — CUDA/ROCm for interpolation [minor] — todo
- Priority: feature.
- milestone: M-backend-parity. Exit check: its Metal leg is `HEPH-MACOS-METAL-CONFORMANCE-1`; none
  exercises its CUDA/ROCm outcome, which the next ladder revision decides.
- Status: `InterpolationOps` (nearest/linear, ADR 0067) delivered — host +
  wgpu, align-corners convention, differential-tested including the
  `in_len == 1` and `out_len == 1` degenerate cases. Bilinear is not a
  separate mode: on a regular grid it composes as two calls to
  `interpolate_axis_into` (documented in the ADR), so it needs no distinct
  binding. Narrowed to the remaining backends and the
  `assert_backend_contract` aggregate fold (deferred until a seam has every
  provider implementation).
- Outcome: `InterpolationOps` implemented for cuda/rocm. The canonical WGPU
  implementation passes on Metal under HEPH-MACOS-METAL-CONFORMANCE-1.
- Scope: per-backend implementors following the existing wgpu kernel's
  algorithm (host/wgpu already agree on the align-corners mapping and the
  nearest-mode tie rule by construction); conformance already covers the
  shared clause, so this item is implementation-only.
- Driver: coeus consumer audit, 2026-09-26.
- Verification: existing differential + boundary (degenerate extents) tests
  per backend, strict Clippy, independent review.
- Last-update: 2026-09-27.

<a id="heph-adaptive-pooling-provider-1"></a>

## HEPH-ADAPTIVE-POOLING-PROVIDER-1 — CUDA/ROCm for adaptive pooling [minor] — todo
- Priority: feature.
- milestone: M-backend-parity. Exit check: its Metal leg is `HEPH-MACOS-METAL-CONFORMANCE-1`; none
  exercises its CUDA/ROCm outcome, which the next ladder revision decides.
- Status: `AdaptivePoolingOps` (avg/max, ADR 0068) delivered — host + wgpu,
  differential-tested including the non-divisible-extent case (windows can
  overlap, matching the reference algorithm) and the `out_len == 1`/
  `out_len == in_len` degenerate cases. 2D pooling is not a separate mode:
  it composes as two calls to `adaptive_pool_axis_into` (documented in the
  ADR). Narrowed to the remaining backends and the `assert_backend_contract`
  aggregate fold (deferred until a seam has every provider
  implementations).
- Outcome: `AdaptivePoolingOps` implemented for cuda/rocm. The canonical WGPU
  implementation passes on Metal under HEPH-MACOS-METAL-CONFORMANCE-1.
- Scope: per-backend implementors following the existing wgpu kernel's
  window-derivation formula; conformance already covers the shared clause,
  so this item is implementation-only.
- Driver: coeus consumer audit, 2026-09-26.
- Verification: existing differential + boundary (non-divisible extents)
  tests per backend, strict Clippy, independent review.
- Last-update: 2026-09-27.

<a id="heph-device-dot-cross-provider-1"></a>

## HEPH-DEVICE-DOT-CROSS-PROVIDER-1 — Device-resident cross product; coeus dot-binding gap [patch] — todo
- Priority: feature.
- milestone: M-backend-parity. Exit check: its Metal leg is `HEPH-MACOS-METAL-CONFORMANCE-1`; none
  exercises its CUDA/ROCm outcome, which the next ladder revision decides.
- Status: audited (ADR 0064). `DenseVectorOps::dot`/`norm_l2`/`norm_l1`/
  `norm_max` already dispatch entirely on-device on wgpu (only the reduced
  scalar downloads) — the reported "coeus copies full operands to host"
  symptom for `dot` is a coeus-side integration gap (not calling the
  existing seam), not a hephaestus provider gap; report back to coeus rather
  than duplicate. `CrossProductOps<D, T>` (host + wgpu) delivered for the
  half that had no seam at all.
- Outcome: cross-product batched over flat `(x, y, z)` triples, on-device.
- Scope: `hephaestus-core`/`hephaestus-host`/`hephaestus-wgpu` delivered;
  cuda/rocm implementors remain, plus the `assert_backend_contract` aggregate
  fold once every provider implements it. The canonical WGPU implementation
  also passes on Metal under HEPH-MACOS-METAL-CONFORMANCE-1.
- Driver: coeus consumer audit, 2026-09-26.
- Verification: differential vs the standard basis identities (host +
  real-device wgpu), strict Clippy, independent review.
- Last-update: 2026-09-26.

<a id="heph-fused-expr-rocm-metal-1"></a>

## HEPH-FUSED-EXPR-ROCM-METAL-1 — Fused-expression dispatch on ROCm [minor] [arch] — todo
- Current review: ROCm already instantiates f32 and f64 fusion contracts. Verify the claimed widths on native AMD and qualify the Coeus path in v0.35.2.
- Priority: feature.
- milestone: M-backend-parity. Exit check: `HEPH-MACOS-METAL-CONFORMANCE-1` (Metal fusion contracts run in that lane).
- Status: `RocmFusionOps` landed; the C-dialect generator, scalar
  vocabulary, layout record, and pipeline key are now owned once in
  `hephaestus_core::fusion` (ADR 0055 rev. 2026-10-20) with CUDA/HIP
  byte-identity pinned by tests, and the per-backend twins deleted.
  Remaining: the canonical WGPU expression dispatch passes on Metal under
  HEPH-MACOS-METAL-CONFORMANCE-1.
- Outcome: Metal leg of fusion conformance verified.
- Scope: execution evidence only; no further fusion code is planned here.
- Driver: coeus consumer audit — coeus cannot rely on fusion outside
  wgpu/cuda today.
- Verification: Metal fusion contracts green in hosted backend CI, strict
  Clippy, independent review.
- Last-update: 2026-10-20.

<a id="heph-rocm-windows-hip-runtime-1"></a>

## HEPH-ROCM-WINDOWS-HIP-RUNTIME-1 — Support the validated Windows HIP substrate [minor] — todo
- Priority: feature.
- milestone: M-backend-parity. No exit check fails without this item (the ladder has no ROCm exit); the next ladder revision decides.
- Outcome: split the current Linux-only ROCm runtime boundary so the Windows
  HIP SDK path is enabled only after its runtime compiler, device discovery,
  buffer, stream, and convolution/attention contracts pass on supported AMD
  hardware.
- Scope: `crates/hephaestus-rocm` infrastructure, pipeline, and device
  contracts; retain the Linux path's semantics and typed unavailable-device
  errors until the Windows path is verified.
- Evidence: AMD documents Windows HIP SDK support but calls it a subset of
  ROCm; this crate currently rejects every non-Linux `rocm` build in `lib.rs`.
- Verification: supported Windows HIP device conformance for attention and
  convolution, strict Clippy, source-generated-kernel review, and independent review.

<a id="hephaestus-scan-leto-001"></a>

## HEPHAESTUS-SCAN-LETO-001 — Share the Leto scan clause across scalar types — review
- milestone: M-compute-contracts.
- Outcome: One scalar-generic long-line Leto differential validates every backend's scan path.
- Scope: conformance clause, exports, composite caller, five backend scan tests and this item; no kernel changes.
- Acceptance: Replace the type-specific helper with one generic clause, instantiate it for i32 and f32 on each backend, preserve signed inputs and exact Leto equality, and keep type_suffixed_fns at or below baseline.
- Depends on: [Atlas pin reconciliation ATLAS-GITLINK-DRIFT-056](../../backlog.md#ATLAS-GITLINK-DRIFT-056).
- Integrator: /root; regions: crates/hephaestus-conformance/src/scan.rs, src/lib.rs, src/assert_backend.rs, backend tests/scan_contracts.rs, backlog.md.
- Verification: fmt; host nextest 58/58; CUDA scan 1/1 on RTX 5080; WGPU contracts 8/8 with a required adapter; strict Clippy for conformance, host, CUDA, and WGPU; doctests; conformance reports zero regressions. Atlas overlay required unlocked local Cargo runs; standalone lock resolution remains covered by PR CI.
- Last-update: 2026-09-22.

<a id="heph-cuda-elementwise-scalar-declarations"></a>

<a id="heph-lockfile-queue-latency"></a>

## HEPH-LOCKFILE-QUEUE-LATENCY: Bound hosted guard queue latency [patch] - todo
- milestone: M-compute-contracts.
- Outcome: the lockfile guard receives a hosted runner within its five-minute runtime target.
- Scope: shared guard scheduling and duplicate trigger load; preserve the guard and current required verification.
- Acceptance: record runner-assignment delay below five minutes on the next comparable PR/default-branch deliveries; exact locked guard still passes.
- Dependency: Atlas shared `.github/workflows/lockfile-guard.yml`, pinned in this repo's caller workflow; diagnose account hosted capacity before changing routing.
- Evidence: PR #285 job `101619278287` queues 24m09s, then passes in 19s; earlier identical jobs queue 9m30s and 23m51s, then pass in 18s and 15s.
- Limits: `ubuntu-latest` works for other jobs; no configuration fault, billing failure, or platform-wide outage is established.
- Verification: `python scripts/lockfile.py --check` passes at `7a3a9ec` with 49 first-party Git sources; local execution preserves the guard while hosted delivery is delayed.
- Last-update: 2026-09-07; driver: [PR #285](https://github.com/ryancinsight/hephaestus/pull/285).

## HEPH-STAGGERED-3D-ROCM — ROCm kernels for the staggered pair [minor] — todo <a id="heph-staggered-3d-rocm"></a>

- Current review: `RocmStaggered3DOps` is exercised by the ROCm contract source. v0.34.6 owns required-device evidence and checks CUDA/HIP source ownership.
- milestone: M-backend-parity. No exit check fails without this item (the ladder has no ROCm exit); the next ladder revision decides.
- **Outcome:** `RocmStaggered3DOps` implementing `Staggered3DOps<RocmDevice>`,
  judged by the same conformance clauses the WGPU and CUDA backends pass.
- **Consolidation requirement, not a copy:** the staggered kernel source is
  plain CUDA/HIP C with no vendor intrinsics, so the ROCm implementation would
  be byte-identical to the CUDA one. It is the second consumer, which is where
  consolidation fires: the source moves to a shared home both backends compile
  — not pasted into a second crate. Choosing that home is part of this item;
  the existing per-backend Laplacian sources are the precedent to avoid, not to
  follow.
- **Blocker:** no AMD device on the development host, so the differential
  against the CPU pair — the only oracle that makes the gathered transpose
  trustworthy — cannot run here. Landing an unverifiable copy of a kernel whose
  wall closure was hand-derived is what the CUDA increment's mutation check
  exists to prevent.
- **Re-open trigger:** an AMD device reachable from a development host or a CI
  runner, or a ROCm emulation path the conformance clauses can drive.
- **Last-update:** 2026-09-06.

## HEPH-CUDA-LAUNCH-DRAIN-REEVAL — original item (superseded 2026-09-01)

- Owner: unclaimed.
- Outcome: remove — or re-justify against current evidence — the Windows
  per-launch `cuCtxSynchronize` drain in
  `crates/hephaestus-cuda/src/application/pipeline.rs:250-260`.
- Evidence (audit 2026-08-27): the drain's justification cites managed-memory
  faults, but the backend now allocates only `cuMemAlloc_v2`
  (infrastructure/device.rs `alloc_bytes`, :381) and the managed path was
  removed (KS-8 closure). The drain serializes every launch and blocks CU-P1
  stream overlap (KS-7).
- Scope: the pipeline launch path only; allocation strategy is
  HEPH-CUDA-STREAM-ORDERED-ALLOC's concern.
- Acceptance: drain removed with kernel correctness and stress tests green on
  a Windows CUDA host, or a re-derived justification recorded at the drain
  site; either way the decision cites the run evidence.
- Dependencies: a Windows host with a runtime CUDA device — the current
  development machine compile-gates CUDA only, so removal cannot be validated
  here.

## HEPH-CUDA-STREAM-ORDERED-ALLOC — original item (superseded 2026-09-01)

- Owner: unclaimed.
- Outcome: device-buffer pooling or stream-ordered allocation for the CUDA
  backend so per-op alloc/free traffic stops serializing the device.
- Evidence (audit 2026-08-27): every op allocates `cuMemAlloc_v2` and frees
  `cuMemFree_v2` fresh (application/elementwise/unary.rs:99;
  application/reduction.rs:92, :121 — a fresh buffer per reduction pass);
  each free is an implicit device-wide synchronization.
- Direction: `cuMemAllocAsync`/`cuMemFreeAsync` on the legacy stream, or a
  sharded pool mirroring the wgpu backend's.
- Constraint (soundness): free-is-implicit-sync is currently the argument for
  dropping buffers referenced by in-flight kernels
  (application/pipeline.rs:206-213 with infrastructure/buffer.rs:82-98). Any
  move to async frees must first make that invariant API-contractual
  (event-ordered frees), not incidental.
- Acceptance: alloc/free no longer device-wide syncs on hot paths, drop
  soundness argument recorded at the free site, differential and stress tests
  green on a CUDA host.

## HEPH-CUDA-OXIDE-MEMCPY2D-ABI [patch] — in-progress

- Incorporated into [HEPH-CUDA-DRIVER-BOUNDARY](#heph-cuda-driver-boundary); provider-owned ABI replaces the upstream dependency and per-row workaround.

## HEPH-FFT-PROVIDER-1 [minor] [arch] [perf] — in progress

- milestone: M-compute-contracts. Exit check: its core planner and WGPU FFT tests run in the core and WGPU exits;
  the Apollo and Kwavers cutover lies outside every exit.
- Owner: Codex session `01a0253c-6013-7552-99cc-36bbbcf77f6d`; provider
  readback correction is on `perf/wgpu-readback-completion-pool` and consumer
  closure is in Apollo/Kwavers.
- Lease: none. The retained-parameter candidate on
  `feat/wgpu-bound-parameters` adds a device-provenance-checked mutable
  uniform update while preserving fixed bindings and launch geometry.
  Warning-denied all-target Clippy, WGPU Nextest (28/28 in 31.381 seconds),
  Rustdoc, rustfmt, and diff checks pass. `cargo-semver-checks` did not reach
  API comparison because its local baseline clone failed on an oversized
  packed-object entry. Independent exact-candidate review of `e6218da` is
  GREEN; exact-lock hosted gates and merge remain.
  Readback PR #232 merged as `b4e170e` from exact reviewed head
  `cf0907e`. Provider PR #230 merged as `48bb731`; device-preflight PR #231
  merged as `1636301`.
  The candidate replaces the per-readback completion channel with eight fixed
  slots acquired before submission. Reader/callback ownership quarantines
  pending state through poll errors, callback delay/cancellation, and unwind;
  capacity overflow allocates before submission. Deterministic tests hold all
  retained slots, force capacity plus one, distinguish terminal outcomes, and
  prove bounded release/reuse. A one-slot Loom model checks every interleaving
  of concurrent reader/callback release, callback completion or cancellation,
  and racing reacquisition (1/1 in 0.671 seconds). Warning-denied all-target
  Clippy, exact-candidate WGPU nextest (28/28 in 25.096 seconds), doctests (2/2),
  and rustdoc pass. Independent exact-head review is GREEN; hosted lockfile and
  host verification pass. CUDA, ROCm, Metal, and WGPU hosted checks were still
  running when the PR merged and remain a collection watchpoint. Apollo and
  Kwavers consumer closure remains.
- Outcome: Hephaestus becomes the single accelerator owner of dense complex FFT
  execution, exposes one prepared device-neutral contract for ranks one through
  three, and provides the WGPU implementation needed by Kwavers. Kwavers then
  selects `Leto` (Apollo CPU FFT over Leto arrays) or `Hephaestus` at the
  operation boundary without fallback.
- Scope: provider-neutral split-complex operands, shape/direction/normalization
  validation, prepared caller-owned device dispatch, WGPU radix and Bluestein
  execution, 1-D/2-D/3-D conformance, warm-allocation and device-residency
  evidence, and the dependent Apollo/Kwavers cutover that deletes their
  superseded WGPU FFT implementations.
- Non-goals: moving FFT arithmetic into Leto; a Leto-to-Hephaestus dependency;
  hidden accelerator-to-host fallback; real-to-complex packing; vendor-specific
  consumer APIs; or a performance claim before matched end-to-end evidence.
- Acceptance: ADR 0053 is accepted; the core contract validates ranks 1..=3,
  nonzero checked shapes, dense split-complex storage, non-aliasing components,
  and fixed forward/inverse normalization before mutation; prepared WGPU plans
  execute power-of-two and non-power-of-two axes with no allocation, pipeline
  compilation, host transfer, or capability probe in repeated dispatch; one
  generic conformance suite covers 1-D/2-D/3-D analytical spectra, Apollo/Leto
  differential results, inverse round trips, invalid shapes/layouts/aliases,
  and unchanged outputs on preparation rejection; Kwavers exposes closed
  `Leto`/`Hephaestus` selection and its PSTD path uses Hephaestus; Apollo and
  Kwavers retain no consumer-owned WGPU FFT shader or plan after cutover.
- Verification plan: warning-denied core/WGPU checks, configured Nextest,
  doctests, SemVer checks for the additive provider surface, real-device WGPU
  conformance, allocation instrumentation after plan preparation, codegen/source
  residue scans, matched rank/shape benchmarks, independent architecture review,
  and exact-head hosted provider plus Kwavers consumer CI.
- Dependencies: Kwavers PR #663 already delivers closed `Leto | Hephaestus`
  selection and direct Hephaestus WGPU execution. Apollo WGPU deletion waits
  for native-f16 provider parity; CUDA remains a later provider slice because
  Apollo's CUDA execution is not yet redundant.
- Local evidence: the core FFT planner and operation seam are warning-clean;
  configured Nextest passes 106/106 `hephaestus-core` tests in 0.683 seconds,
  including ranks one through three plus rank/layout/alias/address rejection;
  warning-denied core rustdoc passes. Commands ran standalone against the
  committed lockfile to avoid the Atlas development overlay rewriting Git
  sources as local paths. The WGPU implementation now runs one rank-generic
  axis plan for ranks one through three, prebinding pipelines, immutable
  parameter buffers, bind groups, and dispatch grids at preparation. Direct-DFT
  and inverse-round-trip device tests pass for radix and Bluestein shapes at all
  three ranks; a sparse impulse at prime length 262,147 checks selected bins
  against the closed form after range-reduced Bluestein phase preparation.
  Prepared forward and inverse plans encode into one provider-neutral command
  stream, cross-device dispatch is rejected, and the planner rejects dispatch
  grids beyond the acquired device's actual workgroup limit. All 10 FFT tests
  pass in an exact post-review 3.404 seconds; the full required-device WGPU
  package passes 230/230 with no skips in 61.075 seconds before the final
  composition-test strengthening. Warning-denied all-target Clippy and rustdoc
  pass. Core and WGPU SemVer checks each pass all
  196 applicable minor checks against the clean `b9ace296` baseline. The
  required-device bounded benchmark smoke passes 1D 1,024, 1D 1,000 Bluestein,
  1D 65,536, 2D 256x256, 3D 64x64x64, and 3D 32x32x33 Bluestein. The benchmark
  calls the provider-neutral composition seam, checks independent forward DFT
  bins under a depth-derived `gamma(k)` bound, and bounds submission, readback,
  and CI process time. Independent blocker-only re-review is clean after
  correction of benchmark-oracle, bounded-wait, provider-neutral composition,
  and fallible host-allocation findings.
  A consumer integration audit then exposed two warm-path costs hidden by the
  first prepared shape: cloned operand handles now make plans independently
  storable, pack/unpack binds those fixed buffers directly, and the two duplicate
  full-volume allocations plus four per-transform copies are gone. The exact
  static reductions are `8N` prepared bytes and `16N` warm-copy bytes; 11/11
  focused and 231/231 full real-device WGPU tests pass, including dropped
  source handles and in-pass consumer composition. Warning-denied all-target
  WGPU Clippy and rustdoc pass; the minor-policy SemVer check passes 196/196.
  Provider PR #222 merged as `cfadc373`. The pre-cutover Kwavers WGPU PSTD
  baseline is 10.09 ms/step for 50 steps on a 256x128x128 lossless grid. The
  initial matched Hephaestus workload took 13.810 ms median for the six transform
  pairs, falsifying direct staged-plan cutover. A device-qualified fused radix
  strategy reduces the same workload to 7.9974 ms median (42.1%), one dispatch
  per active axis, and no full-volume workspace; at this shape the forward and
  inverse plans remove 64 MiB of workspace and retain only two 4 KiB root tables.
  Direct-oracle rank tests and singleton-axis/no-workspace tests pass. The full
  required-device WGPU package passes 233/233 with no skips in 62.109 seconds;
  this preserves coverage but confirms the separately tracked 26-binary device
  acquisition/topology defect. Complete step timing remains the consumer cutover
  gate before the old shader is deleted. The current increment instantiates this
  same rank-generic plan, strategy, and WGSL family for `f32` and native
  `eunomia::F16`; binary16 rejects a device without `ShaderF16` before plan
  allocation or operand mutation and has no host or wider-scalar fallback. One
  generic real-device conformance body covers both scalars across ranks one
  through three, fused/staged radix, Bluestein, singleton axes, analytical bins,
  and inverse round trips. The first independent review found wider shader-side
  trigonometry, weak scale-relative assertions, and incomplete rank/special-value
  coverage. The correction precomputes roots and reciprocal scales directly in
  the selected scalar, uses normwise relative oracles that reject all-zero
  output, and adds both scalar widths across ranks one through three, nontrivial
  staged Fourier modes, and NaN/infinity/zero cases. Those tests exposed and
  fixed staged twiddle angle halving, `u32` index-product overflow, and a
  radix-four second-half-circle lookup. Focused FFT Nextest now passes 22/22 in
  17.081 seconds, and the complete bounded benchmark smoke passes every 1-D,
  2-D, 3-D, Bluestein, PSTD, and scalar-width case in 9.198 seconds. The scalar
  benchmark validates sampled forward bins against an independent direct DFT
  before inverse dispatch and proves that identity output fails the oracle.
  Warning-denied core/WGPU all-target Clippy and Windows AArch64 compilation,
  doctests, rustdoc, and core/WGPU SemVer checks (196/196 each) pass.
  Independent architecture/performance review is green. The canonical
  standalone lock resolves under `--locked` with 33 first-party Git sources.
  Linux AArch64 execution is not claimed: the local
  cross build stops in the `alloca` build script because
  `aarch64-linux-gnu-gcc` is absent, before project code is compiled. Grouped
  warm-dispatch tests preserve prepared command-slice and workspace-buffer
  identities; source inspection establishes no Hephaestus-owned allocation,
  pipeline or bind-group construction, transfer, or copy on that path, but does
  not observe opaque driver allocations. On an RTX 5080 through Vulkan, paired
  forward/inverse Criterion regression-slope time estimates (95% confidence
  intervals) are 162.71 microseconds [161.25, 164.67] for binary32 and 171.31
  [168.20, 174.41] for binary16 at 65,536 elements; at 64 cubed they are
  221.64 [219.22, 225.42] and 215.52 [212.69, 218.68] microseconds. The result
  does not support a universal
  binary16 speed claim. The selected-axis correction validates and executes
  only a nonempty unique in-range axis set, normalizes inverse transforms by
  active extents, and preserves the all-axis convenience. Direct-DFT and inverse
  row oracles cover `[3, 8]` and `[3, 5]`; invalid selections reject before
  mutation. Retained grouped binding moves consumer pipeline, uniform, bind
  group, and dispatch-grid preparation out of warm encoding while preserving
  fixed-resource and per-encode sequence-device provenance. Parameter size is
  checked against enabled limits, and scoped WGPU failures preserve causal
  precedence: allocation, internal, validation, then host binding. Focused
  real-device Nextest passes 14/14 in 15.486 seconds; warning-denied all-target
  Clippy, formatting, doctests, rustdoc, core/WGPU SemVer (196/196 each), and
  two independent static reviews are green at `90572d3`. Apollo/Leto
  differential coverage, consumer deletion, and exact-head hosted verification
  remain open.

## HEPH-BOOK-REGROUND-1 [patch] [docs] — in progress

- milestone: M-compute-contracts.
- Owner: current Atlas session on `fix/hephaestus-book-reground-1`; the dirty
  primary checkout remains outside this scope.
- Outcome: every `docs/book/` chapter describes the API this repository ships,
  and the book gate cannot pass over a fabricated chapter.
- Scope: `docs/book/{compute_device,capabilities,device_buffer,elementwise_ops,`
  `dense_reductions,decomposition_seam,wgpu_backend,cuda_rocm,stack_position}.md`,
  the affected executable examples, and this provider PM record.
- Non-goals: new chapters for uncovered seams, Rust source changes, or
  `SUMMARY.md` restructuring.
- Acceptance: every named identifier resolves in the source or a named
  dependency; executable fences compile or are explicitly `rust,no_run` for
  device-only paths; `mdbook test docs/book` passes; and the Pages workflow
  runs that gate.
- Verification plan: exact-source API audit, `cargo fmt --all -- --check`,
  locked package build, `mdbook build`, strict link check, and hosted exact-head
  book verification. The shared Atlas target may make local mdBook dependency
  discovery non-representative; hosted clean-run evidence remains authoritative.
- Local evidence: the affected chapters are source-rewritten; formatting,
  warning-denied `hephaestus-host` Clippy, locked package build, host Nextest
  `2/2`, mdBook HTML build, and `mdbook-linkcheck2 --standalone` pass. Local
  `mdbook test` reaches the executable chapters but cannot be counted because
  the shared Windows target contains multiple historical `hephaestus-core` and
  `themis` rlibs and does not stage Windows proc-macro DLLs; the clean Linux
  hosted job remains the acceptance oracle. The parallel `host_backend.md`
  cleanup is intentionally outside this lane.

## HEPH-BOOK-TEST-2026-08-20 [patch] — in progress

- milestone: M-compute-contracts.
- PR #214 exposed a real mdBook 0.5.4 contract defect after the package build
  passed: the included HostDevice and capabilities examples lacked explicit
  extern crate declarations for their staged provider crates.
- The bounded fix adds the declarations to both included examples and repins
  the shared Atlas workflow to a hash-preserving staging revision.
- Local formatting, mdBook build, strict links, and diff checks pass. Hosted
  exact-head rerun remains required; local locked Cargo verification remains
  subject to the shared Atlas overlay lock-form mismatch.

## HEPH-FDTD-PROVIDER-1 [minor] [arch] — in progress

- milestone: M-compute-contracts. Exit check: its core contract and WGPU dispatch tests run in the core and WGPU
  exits; the Kwavers cutover lies outside every exit.
- Owner: Codex on `codex/hephaestus-fdtd-107`; scope: the device-neutral
  collocated 3D FDTD contract, WGPU implementation, provider value contract,
  and owner-keyed PM/ADR records. Kwavers consumer cutover is a dependent
  increment.
- Outcome: make Hephaestus the single owner of typed FDTD buffers, geometry,
  stencil dispatch, and provider execution ordering.
- Non-goals: CPU solver ownership, source injection, medium construction,
  consumer comparison policy, CUDA/ROCm kernels, or runtime performance claims.
- Acceptance: validated f32 `Fdtd3dParams`, `FdtdMedium`, and `FdtdVelocity`
  types; one `Fdtd3dOps` seam; WGPU velocity-then-pressure dispatch with
  spacing-aware central differences; invalid-storage rejection; and a
  provider-versus-independent-one-step contract test. Hosted provider CI and
  the Kwavers integration sweep remain required for closure.
- Verification: local formatting, core/WGPU compilation, focused Nextest, and
  a device-required hosted WGPU contract run at the exact implementation head.

<a id="heph-moirai-package-1"></a>

## HEPH-MOIRAI-PACKAGE-1 [patch] — blocked

- milestone: M-compute-contracts.
- Owner: Codex `/root`; scope: root dependency package identities and registry
  versions, clean lockfile, focused WGPU resolution gate, and release records.
- Acceptance: the `moirai` Rust import resolves package `moirai-runtime` from
  Moirai's default branch without compatibility code, and all six publishable
  packages pass exact-source crates.io dry runs.
- Blocked by: the moirai-0.9 provider advance (moirai-sync `^0.8.2` no longer
  resolves against Moirai HEAD 0.9.2); this branch carries that advance.
  Re-open if 0.9 resolution regresses.

## HEPH-STATEFUL-ZERO-LR-1 [patch] — in-progress

- Current review: Core constructor tests cover zero learning rate for the five rules at f32 and f64. Verify the relevant runtime consequences at v0.32.4.
- milestone: M-compute-contracts.
- Owner: Codex on `codex/hephaestus-zero-learning-rate`; scope: stateful-update
  parameter validation, focused contracts, and release records.
- Outcome: every stateful-update parameter contract accepts a finite zero
  learning rate while retaining strict positive epsilon and finite-domain
  checks.
- Acceptance: all five rules construct at zero learning rate, negative and
  non-finite rates remain rejected, focused Nextest and warning-denied Clippy
  pass, and exact-head hosted checks pass before merge.
- Status: implementation and focused local verification complete; hosted
  verification pending.

- Composition note (2026-07-31 late, session-2026-07-30-board-ssot): the
  sparse-seam commit on this lane also carries the rocm-pivot frontier's
  in-flight snapshot (board files + wgpu linalg identity-contract work) —
  an over-broad `git add -A` from the shared tree. Nothing altered or
  lost; the sparse-seam content is disjoint.

Strategic roadmap; tags `[patch]`/`[minor]`/`[major]`/`[arch]` per SemVer class.
Source decision: [Atlas ADR 0001](../../docs/adr/0001-gpu-accelerator-substrate.md).

## HEPH-ATTENTION-PROVIDER-1 [minor] [arch] — provider side complete; Coeus cutover open

- milestone: M-backend-parity. Exit check: its host and WGPU legs run in the M-compute-contracts host
  and WGPU exits, its Metal leg in `HEPH-MACOS-METAL-CONFORMANCE-1`; none exercises CUDA/ROCm or the Coeus cutover.
- Composition note (2026-07-31, session-2026-07-30-board-ssot): commit
  `a23ee9b` on this lane bundles the attention frontier's uncommitted
  snapshot (56 files; it compiled and the cuda suite passed 142/142 at that
  revision) together with a disjoint cuda strided-meta refactor that was
  being committed from the shared tree at the moment the tree switched to
  this branch. The refactor is extracted to master as `fdb6980`; identical
  content merges cleanly when this lane lands. Attention work is otherwise
  untouched.
- Owner: Codex on `codex/hephaestus-attention-provider`; scope:
  provider-owned scaled dot-product attention forward and additive backward
  across WGPU, CUDA, ROCm, and Metal, shared Leto-differential conformance,
  ADR 0040, and direct Coeus integration.
- Outcome: accelerator attention dispatch remains device-resident and routes
  through one backend-neutral, monomorphized Hephaestus seam; CPU semantics
  remain owned by Leto.
- Non-goals: consumer-authored kernels, host execution, silent provider
  fallback, compatibility adapters, and performance claims without matched
  measurements.
- Acceptance: unmasked, causal, broadcast keep-mask, fully masked, strided,
  forward, and independently selected additive-gradient cases agree with Leto;
  validation and preparation failures are mutation-free; Coeus removes local
  attention kernels and routes CPU to Leto and accelerators to Hephaestus; all
  affected warning-denied, Nextest, doctest, SemVer, and exact-head CI gates
  pass.
- Risk/change class: `[minor] [arch]`; additive provider contract and direct
  consumer cutover under ADR 0040.
- Status: provider implementation and exact-head hosted gates complete at source
  `702eba8`, merged provider default `4714b8c` on 2026-08-17. The shared
  attention contract was structurally cleaned by moving its download assertion
  into `src/attention/assertions.rs`; the provider conformance scan returns
  `oversized_files=38`, down from 39. CUDA `32026666522`, ROCm `32026666500`,
  WGPU `32026666544`, and Metal `32026666549` pass. The direct Coeus cutover
  remains the open dependent item.

## HEPH-PARAMETERIZED-UNARY-1 [minor] [arch] — in-progress

- milestone: M-backend-parity. Exit check: its host and WGPU legs run in the M-compute-contracts host
  and WGPU exits, its Metal leg in `HEPH-MACOS-METAL-CONFORMANCE-1`; none exercises CUDA/ROCm or the Coeus cutover.
- Owner: Codex on `codex/hephaestus-parameterized-unary`; scope:
  provider-owned runtime-parameter unary expressions, Hardtanh and Threshold
  forward/gradient implementations across WGPU, CUDA, ROCm, and Metal,
  shared Leto-differential conformance, ADR 0032, and direct Coeus integration.
- Outcome: runtime activation parameters remain data supplied at dispatch, not
  consumer-authored shader source, and every backend computes the same
  parameter-sensitive values and kink conventions as Leto CPU.
- Non-goals: unrelated activation families, consumer compatibility paths,
  silent CPU fallback, and performance claims without matched measurements.
- Acceptance: non-default parameter and boundary cases pass one generic
  conformance suite on each available provider; Coeus removes its local
  Hardtanh/Threshold expressions and routes directly through Hephaestus; all
  affected warning-denied, nextest, doctest, and exact-head CI gates pass.
- Risk/change class: `[minor] [arch]`; additive provider contract and direct
  consumer cutover under revised ADR 0032.
- Status: in-progress 2026-07-31.

## HEPH-ROCM-SUBSTRATE-1 [arch] — in-review

- milestone: M-backend-parity. No exit check fails without this item (the ladder has no ROCm exit); the next ladder revision decides.
- Owner: Codex; scope: new `hephaestus-rocm` crate implementing the existing
  `ComputeDevice`, capability, and acquisition seams with HIP/ROCm device
  acquisition, typed device buffers, transfers, synchronization, topology,
  contract tests, ROCm build/device CI, ADR, README, changelog, and checklist.
  Existing WGPU/CUDA/Metal behavior and Python backend selection are
  non-goals.
- Acceptance: the default workspace compiles without ROCm; the `rocm` feature
  compiles against the pinned HIP bindings on Linux; real HIP allocation,
  zeroing, upload/download, subrange writes, length rejection, capabilities,
  and topology are value-tested on an AMD device; adapterless execution
  returns a typed unavailable error; CI runs a ROCm container build/test lane
  and an explicitly enabled self-hosted AMD hardware lane.
- Claimed files: workspace `Cargo.toml`/`Cargo.lock`; `crates/hephaestus-rocm/**`;
  `.github/workflows/rocm.yml`; `docs/adr/0012-rocm-backend.md`; core/README/
  CHANGELOG/checklist/backlog documentation touched by the new provider.
- Non-goal: HIP kernel authoring and operator-family parity. Re-open as the
  next vertical item when a consumer supplies a ROCm kernel contract.
- Local implementation and package gates pass on 2026-07-24. The new CI
  workflow is YAML-validated. Hosted ROCm run `30097596676` passes the
  container build, feature checks, warning-denied Clippy, Nextest (8/8),
  doctest, and rustdoc at PR head `05300bc`; the manually enabled AMD
  hardware lane remains unexecuted because this host has no ROCm runtime or
  AMD device and no self-hosted runner was available for the pull request.
- Last update: 2026-07-24.

## HEPH-PYTHON-RELEASE-1 [patch] — blocked

- Current review: PyPI carries v0.20.1. The v0.28–v0.29 wheel sprints own qualification and publication of later candidates. Recheck current publisher configuration in v0.28.0.
- milestone: M-compute-contracts.
- Owner: Codex `/root`; scope: the `hephaestus-python` release workflow,
  protected GitHub environment, distribution documentation, and PyPI trusted
  publisher. Python binding behavior and backend kernels are non-goals.
- Acceptance: a GitHub Release tagged `hephaestus-python-v<version>` builds
  locked Linux, Windows, and universal macOS wheels for CPython 3.9–3.13,
  installs and imports each wheel as `pyhephaestus`, validates Cargo-owned
  distribution identity, attests and attaches the exact artifacts, then
  publishes the same wheels to the `hephaestus-python` PyPI project through
  OIDC.
- Current evidence: the release workflow and synchronized distribution
  contract are implemented, and GitHub environment `pypi` accepts only
  `hephaestus-python-v*` tags. A locked CPython 3.13 wheel builds as
  `hephaestus-python` 0.18.0, installs into an isolated target, and imports as
  `pyhephaestus`. The local GNU linker emits its existing `.drectve` diagnostic;
  the full formatter gate passes after normalizing three pre-existing
  decomposition view expressions. Hosted MSVC and cross-platform CI plus
  pending-publisher registration remain open. Re-open trigger: explicit release
  authority plus PyPI trusted-publisher registration; neither is implied by the
  active provider-development scope.

## Open

The KS-1 … KS-10 kernel-seam program this section tracked is delivered: the core
dialect and op vocabulary, the authored-kernel seam in core, per-backend
impls of the core op vocabulary, `KernelDevice`/`CommandStream` for WGPU and
CUDA, the grouped authored-kernel seam, the device-capability and
acquisition-policy vocabularies, the order-preserving tiled scan, CUDA driver
handle serialization and memoization, the CUDA stream/pinned-staging batch, the
managed-memory WDDM launch drain, and the `hephaestus-metal` retention decision
all landed, and each has its own record elsewhere on the board. The 43-entry
status ledger that stood here is program history; recover any entry with
`git log -p -- backlog.md`.

**Live residuals this section was the only home of:**

- **CU-P1 (async stream pipelining/overlap)** -- the narrower staging half is
  closed; what remains is custom per-device `CUstream`s for compute/transfer
  overlap, which is lower-value on this crate's primary target
  (Windows/WDDM, where KS-8 already forces a `cuCtxSynchronize` drain after
  every kernel launch). Reassess scope before starting.
- **`MetalDevice`/`MetalBuffer` retirement is tracked as `ATLAS-ARCH-011`** and
  is blocked on `ATLAS-SUBSTRATE-002` (the `coeus-metal` consumer), not on
  anything in hephaestus: the removal was executed here, verified green, and
  reverted solely for that consumer. The forwarding layer makes zero native
  Metal API calls across 5,449 lines.
- **CUDA and Python semver rustdoc is blocked** by a `cargo-semver-checks`
  limitation, not by this crate.

## Phase 2.5: heterogeneous topology integration (atlas ADR 0002) [arch]
- [x] [minor] Placement-aware allocation: thread themis `PlacementHint` /
  `MemoryTier` (Hbm, Gddr, HostPinned, unified) through `ComputeDevice`
  allocation so consumers select device-memory tiers explicitly. wgpu maps the
  hint to buffer usages (HostPinned → mnemosyne-staged host-mapped MAP buffer;
  device tiers → STORAGE); CUDA maps to the device / host-pinned / unified
  mnemosyne backends. Value-semantic coverage closed the prior tier-field-only
  gap: `test_placement_aware_allocation` now verifies Dram and Device uploads
  and zeroed allocations round-trip data, while HostPinned asserts tier/length
  (the persistently host-mapped staging buffer is read via its mapped pointer,
  not `download` — a queue submit touching a mapped buffer is a wgpu error).
- [x] [minor] (0.4.0) Topology reporting, wgpu half: `WgpuDevice::topology()`
  populates themis `GpuTopology` from adapter limits/info at acquisition —
  subgroup width + memory tier (integrated→Dram, discrete→Device); wgpu does
  not expose SM/register/shared-mem capacities, so those stay zero per themis
  "never fabricated" law. CUDA half fills the full set from device attributes.
- [x] [minor] (0.5.0) Launch widths from the occupancy pipeline, strided
  family: `BlockWidth` (hephaestus-core, NonZero newtype, DEFAULT 256) flows
  through per-width WGSL generation and a width-keyed pipeline cache
  (`PipelineKey`); operands bundled as `StridedOperand`. Verified on hardware
  at width 128 vs default. Contiguous elementwise and reduction dispatch now
  also route width through per-width WGSL generation and cache keys.
- [ ] [arch] TPU long-term: `hephaestus-tpu` over the PJRT C API (dynamic
  load, no SDK to compile), only when a consumer drives it; the
  `ComputeDevice` seam already accommodates it. No speculative scaffolding.

## Phase 3: memory + ownership integration [minor]
- [x] [minor] Consume mnemosyne device pools / pinned-host staging (mnemosyne
  Stage D1) for buffer allocation instead of direct device allocation.
- [ ] [minor] melinoe-branded device buffers: ownership transfer across
  host/device/stream as compile-time proofs (melinoe Stage D1 pattern).

## Phase 4: consumers [arch]
- [x] [minor] apollo: `apollo-wgpu-helpers` delegates acquisition to
  `hephaestus-wgpu` with its public API preserved.
- [x] [arch] coeus: re-base GPU backends onto `hephaestus` (coeus MS-60+ Stage D):
  - [x] Re-base `coeus-wgpu` onto `hephaestus-wgpu`.
  - [x] Re-base `coeus-cuda` onto `hephaestus-cuda` once `hephaestus-cuda` is delivered.
- [ ] [minor] moirai: GPU co-scheduling adapter over hephaestus (moirai Stage D).

<a id="heph-wgsl-f64-transcendentals-1"></a>

## HEPH-WGSL-F64-TRANSCENDENTALS-1 — Width-valid f64 transcendentals on Vulkan [minor] — todo
- Priority: feature.
- milestone: M-compute-contracts. No exit check of the ladder fails without this item: the WGPU canary test asserts the f64 builtins are blocked on Vulkan (`crates/hephaestus-wgpu/tests/canary.rs:117-121`); whether it joins the ladder is for the next ladder revision.
- basis: d0ca2f69eda96f4adfc56f3ff846b3c29f5e8639.
- Outcome: f64 `log`/`pow`/`tanh` and the other GLSL.std.450 precision-restricted
  builtins compute on Vulkan through WGSL routines built only from
  width-unrestricted f64 operations, and every gated seam composes the `exp`
  routine, lifting the ADR 0072 refusals op by op.
- Scope: `crates/hephaestus-wgpu/src/application/canary/`, the WGSL composition each gated seam uses; `docs/adr/0072-*`.
- Open design: a template-lowering helper replacing `require_template_safe` that rewrites `exp(` to the routine and prepends it; it lifts the `exp` verdict only once every gated seam uses it.
- Acceptance: each routine documents its range reduction and a derived relative-error bound; the canary probe grades it Exact on lavapipe (hosted CI only) and NVIDIA Vulkan, with NaN, +-Inf, overflow and underflow edges asserted against CPU truth.
- Needs: none. Next step: draft the lowering helper ADR (recommended: one rewrite pass at the template boundary), then the `log` routine.

<a id="heph-rocm-product-validation-1"></a>

## HEPH-ROCM-PRODUCT-VALIDATION-1 — Mirror CUDA product validation on ROCm [patch] — todo
- milestone: M-compute-contracts.
- Outcome: ROCm matrix and Kronecker products get the empty-sum contract #487
  landed for CUDA. The checked-address contract is delivered: single `matmul`
  and `kron` reject layouts whose maximum address exceeds `i32::MAX`
  (`validate_signed_address_range`, 9-case host oracle); the HIP batched
  kernel widens every address term to `long long` and stays unbounded.
- Scope: `crates/hephaestus-rocm/src/application/linalg/{matmul,batched_matmul}.rs`,
  `crates/hephaestus-rocm/tests/dense_product_contracts.rs`.
- Evidence: the HIP `matmul_kernel` skips its tile loop when `k == 0` and
  writes `sum = 0` (read from source, not executed); `matmul_into` still
  returns before dispatch on `lhs_shared == 0`, leaving the output unwritten.
- Acceptance: `k == 0` dispatches and zeroes the output without reading
  either operand; the empty-product device matrix of #487 is mirrored over
  the admitted scalars, strided padded outputs, batched form and both
  allocating forms. Needs a ROCm device to execute: land the device
  assertions only with a run on one; do not land blind device claims.
- Dependencies: none. Priority P1; risk: device addressing correctness.
- Verification: required-device empty-product matrix, strict affected
  Clippy, docs and independent review.
- Last-update: 2026-11-15.

<a id="heph-roll-f64-gpu-1"></a>

## HEPH-ROLL-F64-GPU-1 — Record required-device runs of the CUDA/ROCm roll, pad and triangular contracts [patch] — todo
- priority: verification; milestone: M-compute-contracts; needs: none; basis: `b14a0b751e21f9cefebd884b6bec57c02f98b853`.
- Outcome: the roll contract at f64 (lines landed in `be6a71bb` in `crates/hephaestus-{cuda,rocm}/tests/roll_contracts.rs`) and the pad and triangular contracts have a required-device result recorded for CUDA and for ROCm.
- Scope: the v0.33.1 entry of `docs/release/checklist.md`; the hardware jobs of `.github/workflows/{cuda,rocm}.yml` (read).
- Evidence: these tests return early without a device unless `HEPHAESTUS_{CUDA,ROCM}_REQUIRE_DEVICE` is set, and the hardware jobs run only on `workflow_dispatch` with `run_hardware` (`cuda.yml:86`, `rocm.yml:133`). Relayed from a judge report, not recorded in the repository: the CUDA pad, roll and triangular contracts passed on an RTX 5080 with the variable set; no ROCm device run is recorded. ADR 0070 (lines 67 to 71) records CUDA triangular as verified on RTX 5080 hardware at a source revision it does not name. The earlier text of this item, "#483 runs i32+f32 on GPU", is not established: per a review of #483, its CUDA roll test skips without a device and its body lists no device run.
- Acceptance: a `workflow_dispatch` run with `run_hardware` of `cuda.yml` and of `rocm.yml` on a master commit descended from the basis concludes `success`, its log shows the three contract tests executing, and the v0.33.1 entry links both runs (`gh run list --workflow cuda.yml --event workflow_dispatch --json conclusion,headSha` shows no run on such a commit today; the newest is from 2026-08-02). A run whose tests returned through the skip arm in milliseconds does not satisfy it.
- Verification: required-device contract run.

<a id="heph-backend-contract-fold-1"></a>

## HEPH-BACKEND-CONTRACT-FOLD-1 — Fold all seams into assert_backend_contract [minor] — todo
- milestone: M-compute-contracts.
- Outcome: every device-neutral seam folds into the
  `assert_backend_contract` aggregate with per-backend instantiation.
- Scope: `crates/hephaestus-conformance/src/assert_backend.rs`, five
  backend aggregate instantiations.
- Evidence: the #427 rescue's 37-seam fold cannot compile today (6
  backend×seam pairs missing: cuda/rocm/metal × Embedding/Roll — roll
  landed in #483, embedding is the named blocker). The rescue
  `assert_backend.rs` is the reference; re-derive, do not copy (it also
  de-genericizes some parameters).
- Acceptance: `BackendUnderTest` extended with the missing seams;
  aggregate instantiates per backend with all seams bound.
- Dependencies: [HEPH-EMBEDDING-GATHER-PROVIDER-1](#heph-embedding-gather-provider-1).
  Priority P3.
- Verification: aggregate contract suite per backend, strict Clippy,
  independent review.
- Last-update: 2026-10-14.

<a id="heph-cuda-reduce-throughput-1"></a>

## HEPH-CUDA-REDUCE-THROUGHPUT-1 — Fix CUDA axis-reduction serial collapse [patch] — todo
- milestone: M-compute-contracts.
- Outcome: CUDA reductions run at memory-bandwidth pace.
- Scope: `hephaestus-cuda` axis-reduction kernel + plan (the Coeus entry path),
  then the Coeus full-reduction seam. `coeus-cuda` delegates identically to
  `coeus-wgpu` (verified by reading), so the defect is below Coeus.
- Evidence: caller-measured 2026-10-14 (RTX 5080, driver 610.60) via the
  Coeus `ops_bench` reduction-crossover group (f32 scalar sum end to end,
  scalar readback included): CUDA device path 96us at n=256 rising
  linearly to 13.5ms at n=1048576 (~3.4ns/B, about 300MB/s on a ~1TB/s
  part); the same workload on WGPU runs 89us to 0.79ms (17x faster at
  1M). Host staging beats the CUDA device path at every measured size.
- Root cause (proven 2026-10-15, same host): `coeus_ops::sum` reshapes to
  [N] and calls `sum_axis(axis=0)`; the seam ranks to [1,N] and dispatches
  `axis_reduction_kernel`, which spawns ONE THREAD PER OUTPUT that loops
  the whole axis serially (`reduction/shaders.rs`). At N=1M one thread
  executes 1M dependent FP adds. Direct hephaestus-cuda probe (no Coeus):
  13.39/13.55ms steady-state at [1,1M] — reproduces the 13.5ms exactly.
  The parallel full reduction on the same box does 1M in ~120us
  end-to-end (~20us kernel) but is unreachable from Coeus (no seam);
  launch path is async and NVRTC is cached (ruled out).
- Fix directions: (A) parallelize the axis kernel (intra-block tree +
  grid-stride over the axis; `plan_axis_reduction` is CUDA-local in
  practice — only hephaestus-cuda consumes it); (B) add a Coeus
  full-reduction seam and route scalar reductions through it (~100x on
  the measured workload). (A) fixes the class (long-axis multi-output
  collapses identically); (B) fixes the symptom fastest.
- Acceptance: root-cause fix landed; bandwidth-paced reduction at 1M+
  elements; the Coeus CUDA staging threshold (currently 1048576)
  re-measured and revisited.
- Dependencies: none. Priority P1; risk: every CUDA reduction pays 10-20x.
- Verification: device measurement before/after on the same host and
  workload, strict Clippy, independent review.
- Last-update: 2026-10-14.

<a id="heph-fft-plan-requirements"></a>

## HEPH-FFT-PLAN-REQUIREMENTS — Report what an FFT plan needs before anything is allocated [major] — todo
- Current review: The WGPU/Core sizing query is in the 0.32.0 package history. v0.34.1 and v0.34.4 own current equivalence and consumer evidence.
- Priority: feature.
- milestone: M-compute-contracts. No exit check of the ladder fails without this item; whether it joins the ladder is for the next ladder revision.
- basis: 0a4e22f133e2c392554d640fb2a5606f052388fc.
- Scope: `crates/hephaestus-wgpu/src/application/fft/` (`plan.rs`, `seam.rs`), `crates/hephaestus-core/src/domain/fft/ops.rs`, `crates/hephaestus-core/src/domain/error.rs`.
- Driver: kwavers `KW-GPU-FFT-PLAN-CAPACITY`. A consumer that must refuse an over-capacity request before it creates any buffer cannot learn what a plan needs: `prepare_fft` takes operand buffers that already exist, and its refusal is `HephaestusError::InvalidConfiguration`, whose one field is a message.
- Read at the basis: `crates/hephaestus-wgpu/src/application/fft/plan.rs` selects a strategy per axis from the device limits (`select_axis_strategy`), sizes the workspace from it (`axis_workspace_elements`; a non-power-of-two axis takes m values per line, line 73), and `validate_storage_limit` (line 163) refuses a volume, workspace or twiddle buffer over `max_buffer_size` (line 228) and a workspace over 256 values times `max_compute_workgroups_per_dimension` (line 236). All of it is private to `WgpuFftPlan::new`, which allocates the workspace at lines 430 and 431. `HephaestusError` is not `#[non_exhaustive]` (`error.rs` lines 7 and 8), so a new variant or a new field is a breaking change.
- Outcome: a public query takes a device, a shape, the active axes and the scalar type, and returns what the plan needs (each buffer with its bytes, and the dispatch workgroups) or a typed refusal that carries the quantity that exceeds, its value and the limit. It allocates nothing and is computed by the code `WgpuFftPlan::new` uses. `prepare_fft` and `prepare_fft_axes` return the same typed refusal.
- Acceptance: an `f32` 17x16x16 plan needs a workspace of 65536 bytes; with a `max_buffer_size` of 65536 the query admits it and the plan prepares, and with 65535 the query and `prepare_fft` both return the refusal naming the workspace, 65536 bytes and 65535. The same boundary holds for the dispatch: admitted where `max_compute_workgroups_per_dimension` equals the workgroups the workspace needs, refused one below, naming the dispatch and both values (as a device test where a device with that limit can be acquired, otherwise on the sizing function with the limit as its argument). A 200x200x200 plan at a limit of 65535 workgroups is refused naming 80000. The SemVer comparison classifies the error change.
- Observed in kwavers at this plan code (the file is unchanged between the revision kwavers locks, 72ffa0577952411a27182782637248a2c8a02ead, and the basis), on one host with an adapter. By the integrator of ryancinsight/kwavers#1059: a 200x200x200 request was refused with "FFT dispatch requires 80000 x workgroups, exceeding device max_compute_workgroups_per_dimension=65535". By the judge of that pull request, relayed from its comment 6814685775: a 17x16x16 plan at a `max_buffer_size` of 61440 was refused with "FFT workspace requires 65536 bytes, exceeding device max_buffer_size=61440". Derived from the shapes: 17 is not a power of two, m = 64, and 64 x 256 lines x 4 bytes = 65536; 200 gives m = 512, and 512 x 40000 lines / 256 = 80000.
- Needs: none. Next step: draft the ADR for the error shape (a new variant of `HephaestusError` or a field on an existing one; either is a break), then extract the sizing from `WgpuFftPlan::new` into the query.

<a id="heph-semver-baseline-028"></a>
## HEPH-SEMVER-BASELINE-028 — Release the Leto 0.51 accelerator boundary in Hephaestus 0.29.0 [major] — todo
- priority: correctness
- milestone: M-compute-contracts
- needs: published Leto and Leto Ops 0.51.0.
- Outcome: all six libraries share the Leto 0.51, Aequitas 0.4, and Eunomia 0.12.1 provider types. [ADR 0089](docs/adr/0089-published-provider-boundary.md) records the registry boundary and the ROCm import migration.
- Acceptance: exact-head SemVer and backend checks, six normalized packages, then a fresh registry consumer exercising the Host stencil through Leto Ops.
- Next step: compare the candidate with published 0.28.0 and verify the ordered releases.

<a id="heph-adaptive-pool-window-wrap"></a>

## HEPH-ADAPTIVE-POOL-WINDOW-WRAP — Exact adaptive-pooling windows past 2^32 [patch] — todo
- Priority: correctness.
- milestone: M-compute-contracts.
- basis: 991237052e677b67126ac923ade24e9fe31bbe9b.
- Scope: `adaptive_pooling_seam.rs` in `hephaestus-wgpu`, `hephaestus-cuda` and `hephaestus-rocm`; `crates/hephaestus-core/src/domain/adaptive_pooling.rs`.
- Defect (derived, not executed): the kernels compute `start = out_idx * in_len / out_len` and `end = ((out_idx + 1u) * in_len + out_len - 1u) / out_len` in u32, and no host check bounds `in_len * out_len` (CUDA/ROCm check only `lanes * out_len`). At `in_len = out_len = 65536`, `out_idx = 65535`: `start = 65535`, the product `65536 * 65536` wraps to 0, so `end = 0 < start` and the last cell's window is wrong. The ceiling alone wraps where the product fits: at `in_len = 65535`, `out_len = 65537`, `out_idx = 65536` the product is 4294967295, `+ out_len - 1u` wraps it to 65535, and `end = 0` against `adaptive_window` = (65534, 65535).
- Outcome: windows equal `adaptive_window` for every u32 `in_len`, `out_len`, by an exact multiply-divide in the kernel or a typed refusal of `in_len * out_len + out_len - 1 > u32::MAX` at dispatch validation (a bound of `in_len * out_len` alone admits the 65535 x 65537 case).
- Acceptance: a test that fails at the basis evaluates both bounds at `in_len = out_len = 65536`, at `in_len = 65535`, `out_len = 65537`, `out_idx = 65536`, and at the u32 edges against `adaptive_window`; device tests on the 65536 case where an adapter exists.
- Needs: none. Next step: choose exact arithmetic or refusal against the seam contract, then pin the window expressions as the tile counts are pinned in `index_arithmetic.rs`.

<a id="heph-wgpu-test-abort-1"></a>
## HEPH-WGPU-TEST-ABORT-1 — WGPU test process aborts with 0xc0000005 under load [patch] — todo
- priority: correctness
- milestone: M-compute-contracts
- needs: none
- basis: 18476c90391897813c8d42b454067a34ed8aa08a
- Scope: `crates/hephaestus-wgpu/src/test_support.rs`; the `module_cases_share_process_state` tests in 14 files under `crates/hephaestus-wgpu/src/`; `crates/hephaestus-wgpu/src/infrastructure/device/acquisition.rs`. `.config/nextest.toml` is read, not changed.
- Observed: in a pre-push tests stage log (relayed; its revision, date, host and path are not recorded here), `hephaestus-wgpu application::convolution::tests::module_cases_share_process_state` ended `ABORT` after 5.516 s with `code 0xc0000005: Invalid access to memory location. (os error 998)`; 882 of 883 started tests passed and 110 of 993 never ran after nextest cancelled. The log names no adapter, backend or case. In source at the basis: `.config/nextest.toml` already places `hephaestus-wgpu` in test-group `gpu-serial` (max-threads 1), citing this exit code, so one invocation never overlaps GPU tests; a second process on the adapter is outside the group. `run_cases` runs the cases of a test under `catch_unwind` in one process (an access violation is not a panic: the process ends and no case is named), and every device acquisition these tests make builds a new `wgpu::Instance` in `try_default_with_adapter_config` (`acquisition.rs` line 16), reached from `WgpuDevice::try_default`, `try_with_power_preference_and_adapter_config` and `try_with_device_preference_and_required_device_features`. The convolution cases (`convolution/tests.rs` lines 18 to 27), the loss cases (`loss/tests.rs` lines 250 to 258), 15 of the 16 stream cases (`stream/tests/fixtures.rs` lines 85 to 92) and 7 of the 18 `infrastructure/device/tests.rs` cases (two in that file, five in `readback_tests.rs`) each acquire a new device. 13 of the 15 FFT cases in `fft/tests_seam.rs`, `fft/tests_scalar.rs` and `fft/scalar_tests/roundtrip.rs` reuse one device per helper per process from a `static OnceLock` (`fft/tests_seam.rs` lines 15 to 30; `fft/tests_scalar.rs` lines 25 to 66, also used by `fft/scalar_tests/roundtrip.rs`), the one extra acquisition being `tests_seam.rs` line 429; `tests_scalar.rs` line 94 and `roundtrip.rs` line 171 acquire none. The cases of the other 7 files acquire no device. ADR 0072 (lines 11 to 12) records an f64 `pow` dispatch access violation on an NVIDIA RTX 5080 Vulkan adapter; inference, not observed: that cause differs, since `convolution/tests.rs` contains no f64 text.
- Reported, unverified (relayed by the lead agent, not reproduced by the filing sweep): the aborting test passes alone in 3 of 3 runs; a full `-p hephaestus-wgpu` run aborted `stream_setup::module_cases_share_process_state`; a full run on unmodified origin/master aborted two tests (`loss`, `stream`) once, then passed 133 of 133.
- Prior reports (PR text, not re-run): PR #546 records a 0xc0000005 abort of `stream_setup::module_cases_share_process_state`, its cause not established, and a second full run passing; a comment on PR #548 cites that same abort ("a stream test") and records that it did not recur in its run R4; PR #44 records a CUDA `concurrent_device_acquisition_is_safe` abort with the same code, and a `hephaestus-cuda` entry in `CHANGELOG.md` records that test later passing 1/1 on a live-CUDA host. No board or gap_audit entry for any of them exists at the basis.
- Hypothesis (unverified): a driver or wgpu fault in repeated per-case Instance and device creation and teardown, made likely by GPU contention from other host processes (builds, peer test runs). The evidence does not exclude a defect in the code under test.
- Outcome: full `-p hephaestus-wgpu` runs complete without a process abort under host load; the faulting shared state is identified and fixed where it is touched, never by retry, extra serialization, a raised timeout or a smaller workload.
- Acceptance: at the basis, one stated reproduction (the full `cargo nextest run -p hephaestus-wgpu` invocation, a stated concurrent load, the profile and configuration) aborts with 0xc0000005 in k >= 1 of R runs. With p_L the one-sided 95 percent Clopper-Pearson lower bound on the abort rate (k = 1: p_L = 1 - 0.95^(1/R); R = 3 gives p_L = 0.0170), N = ceil(ln 0.05 / ln(1 - p_L)) >= 1 (176 for k = 1, R = 3). At the fix, N consecutive runs of that same invocation under that same load, profile, test groups, timeouts, retries (0) and test list show zero aborts, and a named regression test that exercises the identified shared state fails at the basis and passes at the fix. The fix adds no retry, extra serialization, harness restructuring that only lowers the rate, raised timeout or smaller workload. A cause outside this repository closes only with the reproduction filed upstream and the mitigation owned by its own item.
- Next step: reproduce with no profile or retry change: loop `cargo nextest run -p hephaestus-wgpu -E 'test(module_cases_share_process_state)' --no-capture` alone, then beside a second concurrent invocation on the same adapter plus a CPU-saturating build, recording each exit code; measure k and R with the full `cargo nextest run -p hephaestus-wgpu` under that same load, the reproduction used for both p_L and N; have `run_cases` emit each case name through tracing before it runs so the aborting case is named, and record whether aborts fall on the fresh-device cases (convolution, loss, stream and the device cases of `infrastructure/device/tests.rs`) or the cached-device FFT cases, a control for the per-case Instance hypothesis; read the Windows Application Error event (faulting module and offset) or take a minidump; record the adapter and backend; classify the shared state touched.

<a id="heph-release-plan-cuda-1"></a>
## HEPH-RELEASE-PLAN-CUDA-1 — Master's publish plan verifies CUDA 0.33.0 against unreleased Core [patch] — todo
- priority: correctness; milestone: M-compute-contracts; needs: none; basis: `b14a0b751e21f9cefebd884b6bec57c02f98b853`.
- Scope: root `Cargo.toml` lines 29 to 33 (workspace dependency versions), `crates/hephaestus-{cuda,rocm}/Cargo.toml`, `Cargo.lock`. The release workflow is read, not changed.
- Observed (hosted run output, not reproduced locally): the "Crates.io Release" push runs on master fail from `9a440191`, the merge of `27475e80`, which raised CUDA and ROCm to 0.33.0 for SemVer coverage (its message), through the basis; the run at `7be4b357` passed. In run 47309907865 the job "Plan version-change publish", step "Select and verify the pending set", fails package verification of `hephaestus-cuda` with E0432 (`plan_roll_shifts`, `CFamilyConvolutionOps`, `ConvolutionKey` unresolved) and E0407 (`same_device`, `owns_buffer` not members of `DeviceApi`); no other step fails and the log shows no ROCm verification. Derived, not observed: the packaged crate resolves `hephaestus-core` from the registry under the requirement `0.32.0` (`Cargo.toml` line 29), and that release lacks the items CUDA 0.33.0 uses.
- Outcome: manifest versions equal what release authority has authorized and the pending set verifies. Either CUDA and ROCm return to their last released version until Core publishes the items they use (no authority needed; recommended, since a manifest version changes only in a release commit), or Core releases first (release authority, listed on the release item).
- Acceptance: `gh run list --workflow "Crates.io Release" --branch master --limit 1 --json conclusion,headSha` reports `success` for a commit descended from the basis, and `git diff <basis>..<fix> -- .github` is empty. Editing the workflow, dropping the verification step or marking it `continue-on-error` fails the second clause.
- Next step: read the pending set from the plan job, then take the first outcome; a Core release is blocked on release authority.

<a id="heph-host-pad-roll-residuals-1"></a>
## HEPH-HOST-PAD-ROLL-RESIDUALS-1 — Pin the Host pad and roll paths no test reaches [patch] — todo
- priority: verification; milestone: M-backend-parity; needs: none; basis: `b14a0b751e21f9cefebd884b6bec57c02f98b853`.
- Scope: `crates/hephaestus-host/src/{pad,roll}.rs`, `crates/hephaestus-host/tests/contracts/{pad,roll}.rs`, `crates/hephaestus-core/src/domain/roll.rs`, `crates/hephaestus-conformance/src/pad.rs`.
- Observed (review mutants run on an export, relayed and not re-run here): four mutants pass the whole Host suite: deleting `validate_storage_len` at `pad.rs:51` (aliased or contended output with short storage) and at `roll.rs:51`; `is_injective().unwrap_or(false)` to `true` at `pad.rs:36`; `try_write` forced to `None` at `pad.rs:37`. The last is equivalent in values, so only an allocation count separates the direct path from the snapshot, and no test pins the zero-allocation claim of the v0.33.1 entry in `docs/release/checklist.md` (its probe, one 1,056,784-byte allocation before and none after for a 511x509 f32 input into 514x514, was never committed). `pad.rs:36` also discards an `is_injective` error (Leto overflow) without surfacing it; the snapshot fallback is correct, so this is restraint, not a value defect.
- Doc drift: `pad.rs:4` and `tests/contracts/pad.rs:3` say the Host delegates to `leto::pad` while its direct path calls `leto::pad_into`; `conformance/src/pad.rs:3-5` calls `leto::pad` "the same function the host reference device delegates to"; `plan_roll_shifts` (`core/src/domain/roll.rs:132`, exported at `core/src/lib.rs:147`) has `# Errors` and no doctest.
- Outcome: each mutant above fails a named Host test; the direct path's allocation count is tested; the `is_injective` error is propagated or the fallback is justified at the site; the three doc sites state the `pad_into` direct path and the `pad` snapshot; `plan_roll_shifts` carries a runnable `# Examples`.
- Acceptance: new Host tests, named for the property: short-storage aliased pad and short-storage roll return `DispatchFailed` with the output unchanged; a broadcast output takes the snapshot and yields last-writer values; a counting-allocator test sees zero allocations in the direct path. `cargo nextest run -p hephaestus-host` with each of the four mutants applied fails at least one of them (all four pass today); `cargo test --doc -p hephaestus-core plan_roll_shifts` reports 1 passed (0 matched today) and the example asserts a plan value, not `no_run` or `ignore`; `git grep -n "Delegates straight" -- crates/hephaestus-host/src/pad.rs` is empty.
- Next step: add the tests one mutant at a time, asserting the error variant and the sentinel readback; put the counting allocator in a test binary of its own so concurrent cases cannot add allocations.

<a id="heph-triangular-clause-1"></a>
## HEPH-TRIANGULAR-CLAUSE-1 — Triangular masks: exact-float fixture and wide-scalar capability on WGPU [patch] — todo
- priority: verification; milestone: M-backend-parity; needs: none; basis: `b14a0b751e21f9cefebd884b6bec57c02f98b853`.
- Scope: `crates/hephaestus-conformance/src/triangular.rs`; `crates/hephaestus-wgpu/src/application/{pad,roll,triangular}_seam.rs`; `crates/hephaestus-{wgpu,metal}/tests/triangular_contracts.rs`.
- Observed (reading, not run): `TriangularStorage` is implemented for `f32`, `f64`, `i32` and `u32` (`triangular_seam.rs:64-67`) and `WgpuTriangularOps` accepts each (`:234-236`) with no `ShaderF64` check, while the convolution, loss, window and stateful-update seams refuse `f64` without it (`convolution/seam.rs:42`, `loss/seam.rs:279`, `window/mod.rs:38`, `stateful_update.rs:251`); `pad_seam.rs` and `roll_seam.rs` bound only `DialectScalar<Wgsl> + Pod`. WGPU and Metal run the strided clause at `i32` and `f32` only (`wgpu/tests/triangular_contracts.rs`, `metal/tests/triangular_contracts.rs:12-13`). `assert_triangular_strided_contract` (`triangular.rs:17-30`) uses the integers 1 to 6, 9 and -9, so a float path that truncates through `i32` still passes. Hypothesis, unverified: `f64` on a device without `SHADER_F64` fails at pipeline creation, as the canary probe documents for its own routine (`canary/probe.rs:280`).
- Outcome: the WGPU seams (Metal reuses them, ADR 0047) refuse `f64` before any mutation with a typed `InvalidConfiguration` naming `ShaderF64` when the device lacks it, and run it under the strided clause where it has it; the float fixture carries values an integer round trip changes, and the integer instantiation keeps integer values.
- Acceptance: (1) on a default `WgpuDevice` (no feature requested) `triangular_into` at `f64` returns that error and a sentinel output reads back unchanged, in a test named for the property, not the type; no such test exists today. (2) A test-local `TriangularOps` wrapper over `HostTriangularOps` that stores each element through `i32` fails `assert_triangular_strided_contract` at `f32` and at `f64` while the Host passes both; the wrapper passes both today. Fixing one scalar, or adding a fractional value only to the `f32` instantiation, fails (2).
- Next step: probe pad, roll and triangular at `f64` on a default device to record the real outcome, then add the refusal where the probe shows an untyped failure.

<a id="heph-wgpu-contracts-slow-1"></a>
## HEPH-WGPU-CONTRACTS-SLOW-1 — The hosted WGPU contract harness crosses the 30 s slow limit [patch] — todo
- priority: tightening; milestone: M-compute-contracts; needs: none; basis: `b14a0b751e21f9cefebd884b6bec57c02f98b853`.
- Scope: `crates/hephaestus-wgpu/tests/contracts.rs`, `crates/hephaestus-wgpu/tests/contract_case_registry.rs` and the seam code the slowest cases exercise. `.config/nextest.toml` is read, not changed.
- Observed (hosted job logs on a software-Vulkan runner, not reproduced here): in the "WGPU feature and software-adapter contracts" job, `hephaestus-wgpu::contracts integration_contract_cases_share_process_devices` is flagged SLOW (over 30 s) and passes in 34.308 s in run 47309906514 (master at the basis) and 31.428 s in run 47306725693 (master at `b5231b44`); a review recorded 32.9 s and 45.1 s on two earlier runs. `.config/nextest.toml` line 8 terminates a test at two 30 s periods. One test runs every registered contract case in one process (`contracts.rs` header), so its time is the sum and no per-case time is recorded.
- Outcome: per-case durations are recorded under tracing and the dominant cases are optimised where they spend time; only if the irreducible sum still exceeds 30 s is the registry partitioned by seam family with the case list unchanged. No profile edit, retry, removed case or reduced workload.
- Acceptance: on a master commit descended from the basis the hosted "WGPU Backend" job log contains no `SLOW` line (the latest two runs each contain one); `git diff <basis>..<fix> -- .config/nextest.toml` is empty; every case registered in `contract_case_registry.rs` at the basis is still registered and the job's test count stays at least 133. A raised `slow-timeout`, a deleted case or a shrunken fixture fails the second or third clause.
- Next step: add a span per registry case (the case-name tracing of `HEPH-WGPU-TEST-ABORT-1` serves both) and read the durations from one hosted run.

<a id="heph-v0330-closure-1"></a>
## HEPH-V0330-CLOSURE-1 — Close the v0.33.0 checklist entry on its hosted lanes [patch] — todo
- priority: verification; milestone: M-backend-parity; needs: none; basis: `b14a0b751e21f9cefebd884b6bec57c02f98b853`.
- Scope: the v0.33.0 entry of `docs/release/checklist.md` (line 58) only; `docs/release/sprints.md` is read.
- Observed: the entry stays unticked with "Close after the software Vulkan and native Metal lanes confirm the same clause". WGPU Backend run 47241276144 and Metal Backend run 47241276047 are `success` at `a623311f`, which is on master and whose `crates/hephaestus-conformance/src/pad.rs` holds the padded-output clause (line 54); the master push runs of both workflows at the basis are `success` (runs 47309906514 and 47309906555). No board item or checklist line owns the tick.
- Outcome: the entry is ticked with the run URLs of lanes that executed that clause.
- Acceptance: `git show origin/master:docs/release/checklist.md` holds `- [x] **v0.33.0**` (no match today), and each cited run's `gh run view <id> --json conclusion,headSha` reports `success` with a `headSha` that `git merge-base --is-ancestor` places on master and whose `crates/hephaestus-conformance/src/pad.rs` contains the padded-output clause. A run of a commit before the clause fails the last clause.
- Next step: confirm the lanes ran the clause's test at `a623311f`, then tick the entry with the run links.
