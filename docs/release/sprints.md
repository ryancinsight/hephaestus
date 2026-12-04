# Hephaestus sprint plan

The versioned sprint plan for [HEPHAESTUS-STABLE-QUALIFICATION](../../backlog.md#hephaestus-stable-qualification). The [release checklist](checklist.md) records each sprint's exit evidence and the [milestone ladder](../../backlog/milestones.md) owns capability exits.

## Baseline and package tracks

The [initial source review at `92cc0ad2b62d`](https://github.com/ryancinsight/hephaestus/commit/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2) and the [registry and downstream evidence](../../gap_audit.md#incremental-release-baseline) established the starting point. The workspace default is `0.30.0`. Each package manifest determines its artifact version.

| Package | Manifest | Verified release baseline | Sprint track |
| --- | --- | --- | --- |
| `hephaestus-core` | 0.32.0 | crates.io 0.32.0 | Shared contracts and validation, 0.32.1 onward. |
| `hephaestus-host` | 0.31.0 | [crates.io 0.31.0 publish and tag](https://github.com/ryancinsight/hephaestus/actions/runs/47203162215/job/144600938751) | Preserve the Core 0.32 contract and qualify as the reference executor. |
| `hephaestus-wgpu` | 0.32.0 | crates.io 0.32.0 | Portable dispatch and capacity, numerical, and lifetime contracts. |
| `hephaestus-cuda` | 0.32.0 | crates.io 0.32.0 | Native NVIDIA contracts, driver admission, and measured reduction performance. |
| `hephaestus-rocm` | 0.32.0 | crates.io 0.32.0 | Native Linux AMD qualification, product correctness, and parity. |
| `hephaestus-metal` | 0.32.0 | crates.io 0.32.0 | Native Apple Metal acceptance through the existing WGPU implementation. |
| `hephaestus-compute` | 0.30.0, inherits workspace version | Publication disabled | Propose the first crates.io release at 0.36.0, subject to registry readiness and feature/API review. The library import is `hephaestus`. |
| `hephaestus-conformance` | 0.30.0, inherits workspace version | Internal, `publish = false` | Advance with the workspace. Test the supported surface through the shared clauses on every candidate. |
| `hephaestus-python` | 0.28.0 | [PyPI 0.20.1](https://pypi.org/project/hephaestus-python/0.20.1/) | Independent wheel track through 0.28.0, 0.28.1, and 0.29.0, then coordinated 1.0 candidates. |

## Version and sprint rules

Use `x.y.z` as the sprint sequence. Start with the next unfinished Rust patch (`0.32.1`) and the prepared Python source version (`0.28.0`). Schedule each patch sprint in numeric order, including `.10`, `.11`, `.12`, and later. The current scope determines how many patches a line needs. Move to the next minor when the current line's required exits pass. The last row shown is the latest planned sprint. Add another patch for compatible work or missing evidence and use a new minor kickoff for additional public capability or an intentional pre-1.0 break.

`x` changes with the stable compatibility commitment. `y` admits deliberate public capability or compatibility changes. `z` schedules compatible fixes, integration, verification and regression work. SemVer classification is measured against each affected package's own published version. For example, a Host bridge can share the provider sprint label `0.32.1` and still be a minor update from Host `0.30.0`. A sprint number denotes the planned checkpoint. Advance an artifact's version when that package or a dependent package needs release. Record verification-only exits at the tested version.

At sprint start, refresh the source and current issues/PRs, identify the implementation/verification owner and independent reviewer, and select the exact fixture, commands, and affected consumer. Each exit records pass, fail, blocked or out of scope with the reason and evidence at the tested revision. Required native tests need a device result. [Release checklist](checklist.md).


## Source review and scheduling decisions

Source basis: [`master` at `92cc0ad2b62d`](https://github.com/ryancinsight/hephaestus/tree/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2). Findings below distinguish code inspection, test presence, and executed evidence. The [release audit](../../gap_audit.md#incremental-release-baseline) records earlier native Metal, portable, and consumer evidence. Each sprint takes the latest applicable evidence when it starts.

| Finding | Effect on the plan |
| --- | --- |
| [WGSL pooling](../../crates/hephaestus-wgpu/src/application/adaptive_pooling_seam.rs) and the [CUDA](../../crates/hephaestus-cuda/src/application/adaptive_pooling_seam.rs) and [HIP](../../crates/hephaestus-rocm/src/application/adaptive_pooling_seam.rs) sources form the floor/ceiling numerators in `u32`. The Core helper uses `usize`. | v0.32.2 covers both product and ceiling-add overflow. Compare to a widened independent oracle and include the checked host arithmetic boundary. Metal inherits the WGSL path. |
| ROCm's [single](../../crates/hephaestus-rocm/src/application/linalg/matmul.rs) and [batched](../../crates/hephaestus-rocm/src/application/linalg/batched_matmul.rs) matrix product return early when the shared dimension is zero, even with a nonempty destination. | v0.32.3 requires prefilled output and valid nonempty shapes on a real HIP device. The early return is visible in source. The result on target hardware still needs verification. |
| [CUDA axis reduction](../../crates/hephaestus-cuda/src/application/reduction/axis_shader.rs) uses serial accumulation for short or order-sensitive cases. [v0.32.6](https://github.com/ryancinsight/hephaestus/pull/574) adds block and tiled f32/f64 sum trees. | Coeus flattened sum already reaches the dense eager full reducer. Native kernel and readback measurements are pending. Full-reduction seam adoption stays in v0.33.0 because the current prepared path stages input and round-trips the scalar through the host. |
| The [Metal sparse fixture](../../crates/hephaestus-metal/tests/contract/sparse.rs) already asserts repeated prepared dispatch, SpMM, malformed layout, and short vector rejections. [WGPU readback tests](../../crates/hephaestus-wgpu/src/infrastructure/device/readback_tests.rs) already check staging hits, completion-slot reuse, and concurrent identity. | Replay and capture evidence before extending fixtures. Add observed missing failure/lifecycle cases in v0.32.7 and v0.35.4. |
| [CUDA](../../crates/hephaestus-cuda/tests/embedding_contracts.rs) and [ROCm](../../crates/hephaestus-rocm/tests/embedding_contracts.rs) have embedding gather and scatter-add clauses. ROCm also has [fusion](../../crates/hephaestus-rocm/tests/fusion_contracts.rs) and [staggered](../../crates/hephaestus-rocm/tests/staggered_contracts.rs) test entry points. [Core stateful tests](../../crates/hephaestus-core/src/domain/stateful_update/tests_parameters.rs) already cover zero learning rate for all five rules in f32 and f64. | Legacy backlog statuses predate parts of the implementation. Reconcile each backend/consumer row using current values and failures. The [aggregate conformance entry](../../crates/hephaestus-conformance/src/assert_backend.rs) is a separate coverage obligation from individual suites. |
| [WGPU FFT resource requirements](../../crates/hephaestus-wgpu/src/application/fft/seam.rs) already share planning with preparation. [Core planner tests](../../crates/hephaestus-core/src/domain/fft/plan_tests.rs) cover ranks, axis selection, aliasing, and non-dense views. | Start v0.34 with consumer and hardware evidence. Preserve the delivered boundary and document unsupported layouts or backends explicitly. |
| [CUDA](../../.github/workflows/cuda.yml) and [ROCm](../../.github/workflows/rocm.yml) have SDK/adapterless PR lanes and opt-in hardware lanes. [WGPU CI](../../.github/workflows/wgpu.yml) uses software Vulkan. [Metal CI](../../.github/workflows/metal.yml) sets required-device flags. [PR #565](https://github.com/ryancinsight/hephaestus/pull/565) reports 101 native Windows Host tests. | Preserve each result at its evidenced scope. Attach physical NVIDIA, AMD and Vulkan runs separately. Qualify Windows HIP only if explicitly added in a minor sprint and proven on hardware. |
| The [Rust publish workflow](../../.github/workflows/rust-release.yml) names six packages and omits the facade. The [facade manifest](../../crates/hephaestus/Cargo.toml) has `publish = false` while facade rustdoc contains registry install examples. | v0.36.0 decides first publication, reconciles install instructions, and qualifies the facade under its supported features before advertising a package. |

`Core`, `Host`, `WGPU`, `CUDA`, `ROCm`, `Metal`, `Compute`, `Conformance`, and `Python` below refer to the corresponding packages in the inventory. Each version is a distinct sprint. The exit column is the evidence needed to close that sprint. Sprints are ordered within a minor line. Independent evidence can be gathered earlier and attached to the relevant candidate when it runs.

## v0.32 · Correctness and release baseline

v0.32.0 is the published baseline for the five listed providers. Start at v0.32.1 with the current default tree.

| Sprint | Crates and planned work | Exit evidence |
| --- | --- | --- |
| v0.32.1 | Metal, Host, Core, Compute, Conformance. Run sparse acceptance, confirm the dependency bridge, and reconcile the board's four existing findings and overlapping GPU work. | Native `prepared_sparse_dispatch_matches_reference` with both require-device flags. Host values and typed rejections recorded. Clean external graph with one Core and one identity per exchanged type. Record which old backlog entries still need action. |
| v0.32.2 | Core, Host, WGPU/Metal, CUDA, ROCm, Conformance. Repair adaptive-pooling arithmetic inside the existing contract. | Both `65536 → 65536` and `65535 → 65537` last-window cases match a widened oracle or return the contract's documented typed rejection before writes. Exercise a nearby valid case and average/max modes. |
| v0.32.3 | ROCm, Host, Conformance. Set the empty-sum result for nonempty single and batched matrix outputs. | On Linux AMD, `K=0` produces zeros without reading empty operands. Contiguous and sentinel-filled strided outputs preserve padding. Zero rows/columns and batch dimensions retain their defined behavior. |
| v0.32.4 | Core, Host, CUDA, ROCm, Conformance. Verify f64 n-D roll plus f32/f64 zero-rate stateful constructor and device behavior. | Cover negative/oversized shifts, contiguous and strided views, and zero/negative/nonfinite learning rates. Check output and state changes against the operation's oracle on claimed lanes. |
| v0.32.5 | Core, Host, Compute, ROCm. [PR #573](https://github.com/ryancinsight/hephaestus/pull/573) consolidates the locked API comparison in [Atlas #890](https://github.com/ryancinsight/atlas/pull/890). | Merged. The hosted gate compared all five regular crates. The SDK compared ROCm and Compute on the verifier, pooling and roll PRs. Rust 1.95 verified the Leto and Leto Ops 0.52.0 floor. |
| v0.32.6 | CUDA and Coeus. [PR #574](https://github.com/ryancinsight/hephaestus/pull/574) shares CUDA axis planning, specializes long f32/f64 sums and means, and bounds partial storage. | Local planner and generated CUDA C++ replay passed. Run the same-adapter baseline/candidate comparison for short, dense scalar, long contiguous and strided inputs. Verify prepared and eager-plus-readback timings separately and retain a kernel-only measurement. |
| v0.32.7 | WGPU/Metal, CUDA, ROCm and Core. Share bounded staging readback between ordinary transfers and hybrid decomposition. Qualify backend resource teardown. | [PR #575](https://github.com/ryancinsight/hephaestus/pull/575) merged after software Vulkan and native Metal passed the shared readback contracts. CUDA must exercise final context-owner release, context restoration and reacquisition. ROCm must qualify buffer and module lifetime on native HIP, including in-flight work and thread-current device behavior. |
| v0.32.8 | Qualify isolated Rust 1.95 feature graphs and align Host's published Core identity with the accelerator cohort. Fuse single-group WGPU L2 finalization. | [PR #576](https://github.com/ryancinsight/hephaestus/pull/576) merged after the required Vulkan checks. 18 individual workspace builds, 16 isolated consumers and six checksum-verified archive API comparisons passed locally. ROCm ran adapterless on macOS. The [publish job](https://github.com/ryancinsight/hephaestus/actions/runs/47203162215/job/144600938751) confirmed Host 0.31.0 on crates.io and tagged it. |
| v0.32.9 | Reconcile v0.32.1–v0.32.8 evidence, review the initial Coeus operation routes and exercise WGPU queue recovery. | [PR #577](https://github.com/ryancinsight/hephaestus/pull/577) merged after required-device checks on software Vulkan and native Metal. See the [reviewed evidence and Coeus operation list](#v0329-baseline-review). |
| v0.32.10 | Rehearse the partial provider upgrade and lockfile repair using one downstream WGPU consumer per feature mode. | Both modes reproduced the mixed Core trait error, repaired the same lockfile, and repeated the successful buffer transfer. The [published-artifact run](https://github.com/ryancinsight/hephaestus/actions/runs/47204320791/job/144604187803) records the Core, Host and WGPU registry checksums. Verification-only sprint. |

Host 0.30.0 depends on Core 0.30. Updating Core and WGPU to 0.32.0 while retaining Host 0.30.0 resolves both Core versions. Host's implementation belongs to the old `ComputeDevice` trait. In the same consumer manifest, pin Host to `=0.31.0` and run `cargo update -p hephaestus-host --precise 0.31.0`. Verify that the lockfile resolves a single Core 0.32.0, then run the consumer with `--locked`.

Run `python3 scripts/verify-package-baseline.py --scope recovery` on Rust 1.95 to exercise that sequence with WGPU's minimal and default features. Both modes compile the same generic transfer, which uploads, copies and downloads a Host buffer. The WGPU type must satisfy the same Core trait bound. The [package probe](../../scripts/verify-package-baseline.py) also offers `--scope registry` for separate baseline and aligned consumers across WGPU, Metal, CUDA and ROCm. For a staging replay, package Host with `cargo +1.95.0 package -p hephaestus-host --locked` and supply its normalized `.crate` path through `--host-archive`.

<a id="v0329-baseline-review"></a>

## v0.32.9 baseline review

| Sprint | Verified evidence | Remaining exit evidence |
| --- | --- | --- |
| 0.32.1 | Metal sparse qualified and merged in [#568](https://github.com/ryancinsight/hephaestus/pull/568). | Vendor-enabled external graph on the advertised targets. |
| 0.32.2 | Pooling arithmetic, Metal execution and the [Linux ROCm SDK replay](https://github.com/ryancinsight/hephaestus/actions/runs/47127384602) passed for [#569](https://github.com/ryancinsight/hephaestus/pull/569). | Native AMD arithmetic and the current-base candidate. |
| 0.32.3 | [#570](https://github.com/ryancinsight/hephaestus/pull/570) passed the [ROCm SDK and adapterless lane](https://github.com/ryancinsight/hephaestus/actions/runs/47022381281). | AMD execution of zero-contraction single and batched cases with sentinel padding and the current-base candidate. |
| 0.32.4 | [#571](https://github.com/ryancinsight/hephaestus/pull/571) passed Metal, software Vulkan and the [ROCm SDK replay](https://github.com/ryancinsight/hephaestus/actions/runs/47127556538). | Physical CUDA and AMD device results and the current-base candidate. |
| 0.32.5 | Locked API verification merged in [#573](https://github.com/ryancinsight/hephaestus/pull/573). Rust 1.95 verified Leto and Leto Ops 0.52.0. | This verification sprint is complete. |
| 0.32.6 | [#574](https://github.com/ryancinsight/hephaestus/pull/574) passed planner, generated-kernel CPU and [CUDA SDK](https://github.com/ryancinsight/hephaestus/actions/runs/47130949460) checks. | NVIDIA kernel and submit-plus-readback measurements on the same adapter, and the current-base candidate. |
| 0.32.7 | The [Vulkan](https://github.com/ryancinsight/hephaestus/actions/runs/47140248048) and [Metal](https://github.com/ryancinsight/hephaestus/actions/runs/47140248036) readback checks passed. [#575](https://github.com/ryancinsight/hephaestus/pull/575) merged. | Native CUDA and HIP driver teardown. |
| 0.32.8 | [#576](https://github.com/ryancinsight/hephaestus/pull/576) merged after the [software Vulkan example](https://github.com/ryancinsight/hephaestus/actions/runs/47148301798) passed for zero, 4 and 1,024 values. [Host 0.31.0 published and tagged](https://github.com/ryancinsight/hephaestus/actions/runs/47203162215/job/144600938751). | This sprint is complete. |

WGPU now checks submission errors before waiting. The timed stream, indexed copy, readback and synchronization paths use the same queue wait implementation. An elapsed wait returns `DeviceWaitTimeout` after submission, so the device may still execute the accepted work. The recovery case destroys the source of a recorded copy, verifies the counter stays unchanged after rejection, and submits two ordered, non-idempotent updates. The expected counter is 71. A different result exposes replay, lost work, reordered dispatch or stale pooled parameters.

## First Coeus operation review

Reviewed [Coeus source at 905d9406e47b](https://github.com/ryancinsight/coeus/tree/905d9406e47b21166d66561d9a51863be5248e4b). The initial matrix uses f32. Additional dtypes require backend capability and value evidence.

| Coeus entry | Current route and Hephaestus seam | Acceptance for the next integration |
| --- | --- | --- |
| [`pad`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/shape/transform/pad.rs) | The public entry requires CPU-addressable storage and delegates to `coeus_cpu::pad_values`. [`PadOps`](../../crates/hephaestus-core/src/domain/pad.rs) accepts rank-specialized strided input and a caller-owned output. | Compare ranks 1–3 against the CPU reference with asymmetric pads, a nonzero offset and a nonzero constant. Reject overflow or bad shape before writing. |
| [`roll`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/shape/transform/roll.rs) | The public entry requires CPU-addressable storage and builds an output vector using per-element coordinate conversion. [`RollOps`](../../crates/hephaestus-core/src/domain/roll.rs) offers a typed, rank-specialized permutation into a strided destination. | Compare negative and large shifts, repeated axes and zero extents in ranks 1–3. Reject invalid dimensions and input/output aliasing before writes. |
| [`tril` and `triu`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/shape/transform/tril.rs) | Coeus masks the final two dimensions with a CPU-indexed loop. [`TriangularOps`](../../crates/hephaestus-core/src/domain/triangular.rs) accepts rank-2 views and a signed i64 diagonal. | Validate rectangular and batched results, signed extremes, and padded views against explicit coordinates. Keep batch dimensions in the adapter and preserve device residency. |
| [`sum_axis` and flattened `sum`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/reduction/sum.rs) | The accelerator route already uses [`AxisReductionOps`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-accelerator/src/reduction.rs). Flattened sum may stage small tensors and then reads back a scalar. | Confirm f32 axis values, keep-dimension output and invalid-axis errors on dense and strided samples. Verify the dense scalar route and measure native NVIDIA dispatch separately from readback before changing staging policy. |

## v0.33 · Tensor operation and Coeus integration

[Coeus tensor operation matrix](../verification/coeus-tensor-capabilities.md) records the existing Core contracts, public Coeus routes, and qualification cases.

| Sprint | Crates and planned work | Exit evidence |
| --- | --- | --- |
| v0.33.0 | Review existing Coeus and provider contracts. Fix prepared WGPU/Metal full reductions so a strided input is refreshed in the same submission as the scalar reduction. | The matrix records the operator, dtype, rank/layout, oracle and typed failures for the initial routes. Host, software Vulkan and native Metal must pass the offset-input rewrite and output-padding clause. The current CUDA/HIP scalar round trip and Coeus adoption remain tracked. |
| v0.33.1 | Host, WGPU/Metal, CUDA, ROCm and Conformance. Qualify pad, roll and triangular masks. | Leto differential over odd extents, nonzero offsets, unsigned/signed axes or shifts as applicable, fill edges, and typed rejection before mutation. |
| v0.33.2 | Host and Conformance. Share direct writes and the snapshot fallback for cat and stack. Validate all split destinations before the first write. Run the shared cases across the providers. | Round-trip split/cat through a reversed view, an empty segment and padded destinations. Compare stack against Leto and confirm that short destinations preserve sentinels. Record Host allocations with the output already allocated. |
| v0.33.3 | Core, Host, vendor providers and Conformance. Dispatch gather and index-select through shared kernels using a broadcast view of the original index buffer. | Compare exact integer results for reversed index strides, repeated and boundary indices, and padded outputs. Check typed rejection of short storage, index aliases and out-of-range values. Record device execution for the shared fixture. |
| v0.33.4 | Host, vendor providers, Conformance. Qualify scatter, index-put and embedding scatter-add. | Exercise duplicate index policy, accumulation and index refusal against Host/Leto. Confirm all affected native kernels preserve unaffected output cells. |
| v0.33.5 | Host, vendor providers, Conformance. Verify masked-fill, where and tile under the documented dtype and layout rules. | Include all-true/all-false masks, scalar/broadcast cases where accepted, empty output and invalid layout. Capture any materialization or readback on the supported path. |
| v0.33.6 | Host, vendor providers, Conformance. Verify argmin/argmax, top-k, sort and nonzero. | Match the documented tie, NaN and ordering behavior with adversarial fixtures, `k=0`, bounds, and empty inputs. Verify metadata and output dtype through Coeus. |
| v0.33.7 | Core, Host, vendor providers. Verify dot, norms and cross product through the actual Coeus bindings. | Check basis-vector identities, batches of triples, numeric bounds and invalid storage. A single reduced-scalar download is measured separately from operand transfer. |
| v0.33.8 | Coeus consumer, Compute, Conformance and affected providers. Run tensor-level values and rejection cases with the released or staged graph. | Verify resolved identities, actual native dispatch, and the expected device/dtype/layout after one representative op from each required family. Compare runtime errors with the v0.33.0 matrix. |
| v0.33.9 | All affected packages. Review tensor regressions and identify cases that need composed execution. | Confirm the case-level downstream and Host results are reproducible on the same candidate. Assign any new public API to a minor kickoff. |
| v0.33.10 | Core, affected providers, Conformance and Coeus. Exercise an indexed tensor pipeline through the public consumer path. | Gather, mask and scatter-add run in sequence on the same device with a noncontiguous input. Compare the full output with the Leto reference and verify there is no implicit operand readback between operations. |

## v0.34 · FFT, sparse solvers and stencils

| Sprint | Crates and planned work | Exit evidence |
| --- | --- | --- |
| v0.34.0 | Core, Host, WGPU/Metal, CUDA, ROCm. Approve the Apollo/Kwavers/Athena public plan, stencil and solver surfaces. Land reviewed API additions and preserve existing FFT preflight. | Consumer migration and typed resource semantics are reviewed. Dense-only layout, feature restrictions and backend capabilities are explicit. |
| v0.34.1 | Core, WGPU/Metal and Conformance. Qualify plan admission and capacity-query equivalence. | Compare requirements with measured preparation at exact and adjacent buffer, binding and dispatch limits. An oversized request returns the matching typed limit with no operand allocation. |
| v0.34.2 | Core, WGPU/Metal and any claimed FFT backend. Verify transform arithmetic. | Independent DFT or CPU FFT for power-of-two and prime lengths, selected/reordered axes, forward/inverse scaling and split-complex values. Record precision and shape bounds. |
| v0.34.3 | WGPU/Metal and Apollo. Verify repeated prepared submissions and workspace reuse. | Clean external consumer with correct repeat output and no unexpected workspace allocations. Include wrong-device and rejected plan/buffer combinations. |
| v0.34.4 | Core, WGPU/Metal and Kwavers. Verify end-to-end capacity rejection and valid requested output. | Neighboring legal/illegal capacity cases through the Kwavers entry, independent valid result, and measured admission before allocation. |
| v0.34.5 | Core, Host, WGPU/Metal and relevant vendor providers. Qualify typed collocated FDTD and fixed stencils. | An independently computed one-step pressure/velocity case with anisotropic spacing and boundary cells. Confirm typed units, output mutation ordering and invalid-layout reporting. |
| v0.34.6 | Host, WGPU/Metal, CUDA, ROCm, Conformance. Verify the existing staggered pair and audit shared CUDA/HIP source. | Compare both directions with Host, exercise wall boundaries and a discrete dot-product adjoint check. Actual AMD and NVIDIA results are required for vendor parity claims. |
| v0.34.7 | Host, Metal/WGPU, CUDA, ROCm and Athena where used. Qualify sparse SpMV/SpMM and decomposition paths. | Verify nontrivial sparse geometry, repeated prepared batches, singular/pivot/rank cases and residual bounds for required solves. Keep unsupported formats or algorithms explicit. |
| v0.34.8 | Core, vendor providers and Conformance. Reproduce cross-queue ordering, workspace saturation and resource reuse on affected solver paths. | Same-device layout/buffer/alias validation, submit counts and peak working bytes with measured timing. Include invalid ranks and rejected capacity inputs. |
| v0.34.9 | Core, affected providers and consumers. Review per-operation FFT/FDTD/sparse evidence. | Apollo and Kwavers attach runtime outputs from the packaged graph. Record affected Athena acceptance and unsupported solver/backend rows. |
| v0.34.10 | Core, WGPU/Metal, Conformance and Kwavers. Qualify interleaved FFT and stencil stages through the consumer queue. | Verify FFT-to-stencil ordering on shared data using an independent combined oracle. Measure repeated-cycle workspace and submissions, and exercise capacity refusal on the same public path. |

## v0.35 · Native backend and numerical qualification

| Sprint | Crates and planned work | Exit evidence |
| --- | --- | --- |
| v0.35.0 | Core, Host, vendor providers and Conformance. Review any needed capability API additions and make the backend/OS/dtype/layout matrix executable. | State which native lanes cover each row, which typed rejection is contractual, and where extensions such as Windows HIP or broader Vulkan f64 need a separate verified decision. |
| v0.35.1 | Host, vendor providers and Conformance. Qualify interpolation and adaptive pooling in admitted modes. | Endpoint/half-pixel and window/tail cases per method, plus f32/f64 behavior where offered. Use native runs and explicit error output for unsupported widths. |
| v0.35.2 | Core, WGPU/Metal, CUDA, ROCm. Verify parameterized unary and fused expressions. | Test non-default parameters, kink gradients, silence of unsupported precision writes, numerical envelope, and Coeus route on the claimed devices. |
| v0.35.3 | Core, WGPU/Metal, CUDA, ROCm. Qualify CTC, attention and loss on advertised feature sets. Resolve [Metal CTC limits](https://github.com/ryancinsight/hephaestus/issues/409). | Verify native values and invalid sequence errors. Exercise the storage-only and combined slot limits, proving typed refusal before mutation when the adapter is below the supported limit. |
| v0.35.4 | WGPU/Metal, CUDA, ROCm, Conformance. Run transfer and device-ownership stress across the matrix. | Bounded wait, out-of-order completion, delayed or abandoned readback, transient-cache clearing and allocation reuse. Report peak memory and measured transfer volume over repeated runs. |
| v0.35.5 | WGPU, Core, Conformance. Investigate [software Vulkan f64](https://github.com/ryancinsight/hephaestus/issues/408) and [Vulkan tail error](https://github.com/ryancinsight/hephaestus/issues/419). | Paired software and physical Vulkan with recorded precision/runtime limits. Probe tails, signed zero, NaN/infinity, underflow and values around zero using appropriate relative and absolute bounds. |
| v0.35.6 | CUDA and ROCm. Qualify runtime/toolkit and native performance boundaries. | Device-required runs identify hardware and driver. Include discovery/admission, compute and transfer, one representative workload per claimed device family, and matched latency/throughput evidence. SDK-only results retain their own labels. |
| v0.35.7 | Conformance, all providers. Fold supported seams into the shared qualification entry after individual clauses pass. | Ensure advertised rows have an executed assertion or an explicit rejection assertion. Run the negative controls and surface missing hardware in machine-readable results. |
| v0.35.8 | WGPU/Metal, CUDA, ROCm and affected consumers. Recheck performance regressions against published pre-sprint packages. | Same machine/configuration for kernel and end-to-end timings, warm allocations, peak live bytes, and CPU fallback/readback observations. Compare numerical bounds before accepting performance claims. |
| v0.35.9 | All workspace packages. Review provisional backend capability and evidence coverage. | Review critical operation/platform results, outstanding correctness items and incomplete claims before the multi-adapter and support-floor sprints. |
| v0.35.10 | Core, Compute and available native providers. Verify ownership and selection on systems with multiple adapters. | Explicit selection reports the requested device. A buffer or prepared plan from one device is rejected by another before submission. Exercise same-device control cases and document each available hardware configuration. |
| v0.35.11 | WGPU/Metal, CUDA, ROCm and Conformance. Check the lower driver and device bounds advertised for native support. | Run matched numerical and transfer fixtures at each claimed lower bound, and record tested OS, device, driver and toolkit. Update the support matrix to the evidenced floor or keep the row open. |

## v0.36 · Distribution and freeze rehearsal

| Sprint | Crates and planned work | Exit evidence |
| --- | --- | --- |
| v0.36.0 | Compute, Core, dependent providers and Python. Review first facade publication and approve any final minor API/feature changes. | Document supported package/import names. Confirm publisher ownership and registry workflow coverage before treating the facade as an artifact. Final breaking pre-1.0 changes carry migration instructions and updated consumers. |
| v0.36.1 | Core, Host, vendor packages and Compute. Verify dependency floors, MSRV and fresh registry resolution. | Run supported minimal/default feature combinations on the reviewed Rust floor. External graphs select one Core plus intended Leto, Eunomia and Aequitas versions. |
| v0.36.2 | All Rust packages. Rehearse the package dependency order and selective publish decisions. | Core first, then Host and providers in dependency order, WGPU before Metal, facade last if approved. Validate package contents, no local paths, checksum and appropriate published baseline for each API report. |
| v0.36.3 | Compute and each provider. Verify supported feature combinations, unsupported platform diagnostics and backend acquisition. | External facade consumers build and run examples for the advertised features, with typed unavailable-device outcomes on adapterless hosts. |
| v0.36.4 | Core, Host, Compute and public providers. Review rustdoc, examples, book and migration guidance against the actual public exports. | Published-style docs and doctests pass, install commands match registry reality, and supported buffer, layout, precision and wait contracts have runnable examples. |
| v0.36.5 | Core, Host, providers and Coeus/Apollo/Kwavers. Run a packaged interoperability rehearsal. | Confirm one Core trait identity and recorded operation outputs from each required external workflow. Attach Athena/Moirai integration evidence where the final scope claims it. |
| v0.36.6 | Conformance and every backend. Rehearse the stable hardware workflow and result capture. | Confirm flags prevent required-device skips, use fixed fixtures and independent oracles, and track exact successful revision, device, driver and toolkit. |
| v0.36.7 | Python and Rust release owners. Align Python wheel and Rust staging provenance. | Current Python v0.29 staging evidence meets the applicable [wheel checklist](checklist.md#python-wheel-qualification) items. Complete the wheel track before beta. Practice Rust-to-Python beta/RC version normalization and staged artifact promotion. |
| v0.36.8 | All crates. Resolve packaging, documentation and interoperability regressions. | Re-run changed API/feature, hardware and external installation lanes. Record remaining blockers with owners. |
| v0.36.9 | All crates. Review the first full release rehearsal. | Link the completed v0.36 exits and Python track to candidate evidence. Record remaining validation and recovery work. |
| v0.36.10 | Rust publishers and Compute. Rehearse recovery from partial publication in a staging registry. | After Core and part of the provider cohort are available, resume publication without replacing existing artifacts. Verify dependency order, checksum continuity and the restored external consumer graph. |
| v0.36.11 | All release owners and required consumers. Rehearse upgrade and recovery with a previous published lockfile and the packaged candidate. | The documented upgrade resolves compatible package identities and passes Coeus, Apollo and Kwavers smoke tests. Recover the prior graph from its lockfile and record both install results before the freeze review. |

## v1.0 · Stable promotion

| Sprint | Qualification | Exit evidence |
| --- | --- | --- |
| v1.0.0-beta.1 | Freeze the public contract, defaults, typed errors, claimed precision, and backend/platform rows. Freeze the Rust distribution decision and Python installed surface. | The [stable checklist](checklist.md#stable-promotion) traces each critical requirement to an implementation and executable result. |
| v1.0.0-rc.1 | Test the exact candidate through the full native, API, package and downstream matrix. | Independent external installs and computations pass. Record exact source, staged artifact hashes and each required hardware result. Increment the RC and rerun affected gates if corrections are needed. |
| v1.0.0 | Confirm release authority and run affected gates on the final stable source. Promote artifacts in dependency order and publish the companion wheel. | Confirm install, provenance, checksums, documentation and regressions against the public artifacts. Internal Conformance advances with the workspace. |

## Python source and release review

[PyPI](https://pypi.org/project/hephaestus-python/0.20.1/) carries v0.20.1. The source manifest is v0.28.0, and the `pyproject.toml` version comment still describes workspace inheritance. Build and compare the v0.28.0 wheel before treating the manifest as a new release. Preserve the existing wheel tag and import names.

The [Array binding](../../crates/hephaestus-python/src/array.rs) accepts contiguous one-dimensional NumPy f32 on upload and returns a flat host NumPy array on download. Test this contract, including the rejection of unsupported layouts and dtypes. Inspect reachable shape-product checks before extending Python shape support. [CuPy parity](../../crates/hephaestus-python/tests/test_cupy_parity.py) can skip at module load when CUDA is unavailable, so keep a NumPy oracle for installed portable wheels and a separate CUDA-required CuPy lane. Python CUDA claims apply to opt-in source builds unless a suitable wheel flavor is explicitly qualified.

## Python v0.28 · Bridge and wheel correctness

| Sprint | Planned work | Exit evidence |
| --- | --- | --- |
| v0.28.0 | Reconcile manifest, dynamic metadata, wheel tag and import. Compare the Python API and wheel matrix with published v0.20.1. | Every declared wheel installs in a clean interpreter and reports the intended version. Native WGPU completes NumPy upload, compute and readback. Verify current publisher state before authorized promotion. |
| v0.28.1 | Verify actual NumPy dtype, rank and contiguity rules. | Check contiguous f32 values and explicit errors for unsupported dtype, rank, transposed or non-unit-stride input. |
| v0.28.2 | Audit shape metadata and checked extents in exposed methods. | Verify zero extents, product-overflow rejection in reachable paths, flat download semantics and the intended exception classes with installed wheels. |
| v0.28.3 | Verify backend selection and unsupported-device messages. | A wheel selects the advertised WGPU backend. Adapterless and unavailable CUDA requests produce documented errors with no successful fallback assertion. |
| v0.28.4 | Qualify device/array lifetime and transfer ownership across bindings. | Drop Python references in different orders, repeat readbacks with allocation accounting, and check data validity after device handles are cloned or dropped. |
| v0.28.5 | Establish portable NumPy parity for elementwise, reduction and scan. | Installed-wheel results cover exact fixtures plus boundary values and rank/axis failures. CI records passing tests without requiring CuPy. |
| v0.28.6 | Check matrix, spectral and sparse APIs against independent NumPy/SciPy values. | Verify representative shape, decomposition residual, prepared FFT scaling and malformed-input exceptions for the exposed APIs. |
| v0.28.7 | Verify native wheels by interpreter and architecture, including documented Linux, Windows and macOS variants. | Collect installation, import and metadata evidence for each built variant, and runtime evidence on representative hardware for each advertised platform row. |
| v0.28.8 | Verify opt-in CUDA build and CuPy differential coverage. | On required NVIDIA hardware, build with the documented toolkit, run the CuPy comparison, and reject an all-skipped result. Confirm default wheels continue to install independently of the toolkit. |
| v0.28.9 | Review the initial bridge results and verify published wheel provenance. | Link v0.28.0–v0.28.8 evidence and record intended Python behavior changes for v0.29.0. |
| v0.28.10 | Compare in-place wheel upgrade from the published v0.20.1 baseline with a clean v0.28 installation. | Both environments import the expected module and produce the same NumPy reference values. Record the selected wheel and extension path, and verify stale wheel files or metadata cannot mask a failed upgrade. |

## Python v0.29 · Provider alignment and stable wheel rehearsal

| Sprint | Planned work | Exit evidence |
| --- | --- | --- |
| v0.29.0 | Move to qualified provider dependencies. Review public exception, dtype, shape and backend scope changes against v0.28. | Fresh wheel builds use the reviewed provider versions. Migration examples, definition of the public Python API, and capability scope are accepted. |
| v0.29.1 | Recheck Python API and provider identity after the move. | Validate public module imports, classes, signatures and descriptors of documented behavior in each staged wheel. |
| v0.29.2 | Verify numerical edge behavior and dtype bounds against CPU oracles. | Document tolerances and check tail values, zeros, NaN/infinity and expected unsupported dtype handling. |
| v0.29.3 | Verify exceptions and feature-dependent behavior through the installed interface. | Matching documented Python exceptions for shapes, axes, capacity and device acquisition. Cross-device errors preserve output state. |
| v0.29.4 | Validate repeated transfer and threaded use on supported paths. | Test the documented concurrency contract, independent results and bounded retained allocations. Compare to the v0.28 baseline. |
| v0.29.5 | Run portable-wheel performance and allocation checks against the qualified Rust graph. | Reproduce upload, compute and readback on a fixed reference device, with cold/warm timings and transfer volume. |
| v0.29.6 | Exercise documented Python examples and version-appropriate NumPy bounds. | Clean environments using the declared CPython/NumPy combinations run install and compute examples with pinned recorded dependencies. |
| v0.29.7 | Verify staged wheels and attestations across the supported matrix. | Record archive tags, checksums and provenance, match them to the candidate source and check beta/RC version normalization. |
| v0.29.8 | Rehearse protected publisher promotion and package recovery. | Validate that the intended staged wheels are the artifacts used by the publication job. Exercise interruption recovery without replacing already published version files. |
| v0.29.9 | Review wheel feature and platform evidence before the final staging sprints. | Link coverage and outstanding package risks to Rust v0.36.7. |
| v0.29.10 | Audit staged wheels for native linking and platform tag compatibility. | Inspect loader dependencies on Linux, Windows and macOS against the advertised wheel variants. Verify portable wheels import without a CUDA toolkit and wheel selection rejects incompatible platform tags. |
| v0.29.11 | Rehearse the stable-candidate Python upgrade and recovery with the Rust staging graph. | Install the staged wheel from the intended artifact archive, run the installed public compute path, and verify recovery to the previous wheel in a clean environment. Attach hashes and provenance to the Rust release review. |

Python v1.0.0b1, v1.0.0rc1 and v1.0.0 move with the corresponding Rust candidates. Rebuild on each approved source revision and complete the [wheel checklist](checklist.md#python-wheel-qualification) before promotion.

## Work to reconcile in v0.32.1

- Compare the old Eunomia cohort, Moirai package, Leto floor, and 0.29 SemVer entries with the current published manifests and release receipts. Retain only actionable residual checks in the active queue; retain old evidence in the existing records.
- Reconcile the FFT plan requirements item with ADR 0090 and the 0.32.0 capacity evidence. Keep consumer and unverified backend coverage with the FFT integration sprint.
- Recheck the Python release blocker against live PyPI and current workflow configuration. The remaining work is a current wheel build and publication rehearsal, with current publisher status verified in the release environment.
- Carry the independent Hephaestus/Coeus GPU patch review forward as a dependency. Match any overlapping candidate by its exact revision and acceptance gates before implementing the same scope here.
