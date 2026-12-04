# Backlog — hephaestus

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

<a id="hephaestus-stable-qualification"></a>
## HEPHAESTUS-STABLE-QUALIFICATION — hephaestus stable-release qualification [patch] — todo
- priority: verification; milestone: M-backend-parity; basis: `92cc0ad2b62d`.
- Outcome: deliver the device contracts that Atlas consumers exercise and qualify each advertised backend, release artifact, and downstream integration through 1.0.0. Follow the [release scope](docs/adr/0088-release-scope-1-0.md), [milestone exits](backlog/milestones.md), and [release checklist](checklist.md).
- [x] Verify the published Core, WGPU, CUDA, Metal, and ROCm 0.32.0 archives and record the shared Core identity in external consumers. [Publication and integration evidence](gap_audit.md#incremental-release-baseline).
- [ ] Begin with the v0.32.1 Metal sparse acceptance case and the fresh Host/provider graph.
- [ ] Qualify and freeze the critical surface and hardware claims before beta. Attach exact-source release evidence in the checklist.

### Baseline and package tracks

The [initial source review at `92cc0ad2b62d`](https://github.com/ryancinsight/hephaestus/commit/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2) and the [registry and downstream evidence](gap_audit.md#incremental-release-baseline) established the starting point. The workspace default is `0.30.0`. Each package manifest determines its artifact version.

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

### Version and sprint rules

Use `x.y.z` as the sprint sequence. Start with the next unfinished Rust patch (`0.32.1`) and the prepared Python source version (`0.28.0`). Schedule each patch sprint in numeric order, including `.10`, `.11`, `.12`, and later. The current scope determines how many patches a line needs. Move to the next minor when the current line's required exits pass. The last row shown is the latest planned sprint. Add another patch for compatible work or missing evidence and use a new minor kickoff for additional public capability or an intentional pre-1.0 break.

`x` changes with the stable compatibility commitment. `y` admits deliberate public capability or compatibility changes. `z` schedules compatible fixes, integration, verification and regression work. SemVer classification is measured against each affected package's own published version. For example, a Host bridge can share the provider sprint label `0.32.1` and still be a minor update from Host `0.30.0`. A sprint number denotes the planned checkpoint. Advance an artifact's version when that package or a dependent package needs release. Record verification-only exits at the tested version.

At sprint start, refresh the source and current issues/PRs, identify the implementation/verification owner and independent reviewer, and select the exact fixture, commands, and affected consumer. Each exit records pass, fail, blocked or out of scope with the reason and evidence at the tested revision. Required native tests need a device result. [Release checklist](checklist.md).


### Source review and scheduling decisions

Source basis: [`master` at `92cc0ad2b62d`](https://github.com/ryancinsight/hephaestus/tree/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2). Findings below distinguish code inspection, test presence, and executed evidence. The [release audit](gap_audit.md#incremental-release-baseline) records earlier native Metal, portable, and consumer evidence. Each sprint takes the latest applicable evidence when it starts.

| Finding | Effect on the plan |
| --- | --- |
| [WGSL pooling](crates/hephaestus-wgpu/src/application/adaptive_pooling_seam.rs) and the [CUDA](crates/hephaestus-cuda/src/application/adaptive_pooling_seam.rs) and [HIP](crates/hephaestus-rocm/src/application/adaptive_pooling_seam.rs) sources form the floor/ceiling numerators in `u32`. The Core helper uses `usize`. | v0.32.2 covers both product and ceiling-add overflow. Compare to a widened independent oracle and include the checked host arithmetic boundary. Metal inherits the WGSL path. |
| ROCm's [single](crates/hephaestus-rocm/src/application/linalg/matmul.rs) and [batched](crates/hephaestus-rocm/src/application/linalg/batched_matmul.rs) matrix product return early when the shared dimension is zero, even with a nonempty destination. | v0.32.3 requires prefilled output and valid nonempty shapes on a real HIP device. The early return is visible in source. The result on target hardware still needs verification. |
| [CUDA axis reduction](crates/hephaestus-cuda/src/application/reduction/axis_shader.rs) uses serial accumulation for short or order-sensitive cases. [v0.32.6](https://github.com/ryancinsight/hephaestus/pull/574) adds block and tiled f32/f64 sum trees. | Coeus flattened sum already reaches the dense eager full reducer. Native kernel and readback measurements are pending. Full-reduction seam adoption stays in v0.33.0 because the current prepared path stages input and round-trips the scalar through the host. |
| The [Metal sparse fixture](crates/hephaestus-metal/tests/contract/sparse.rs) already asserts repeated prepared dispatch, SpMM, malformed layout, and short vector rejections. [WGPU readback tests](crates/hephaestus-wgpu/src/infrastructure/device/readback_tests.rs) already check staging hits, completion-slot reuse, and concurrent identity. | Replay and capture evidence before extending fixtures. Add observed missing failure/lifecycle cases in v0.32.7 and v0.35.4. |
| [CUDA](crates/hephaestus-cuda/tests/embedding_contracts.rs) and [ROCm](crates/hephaestus-rocm/tests/embedding_contracts.rs) have embedding gather and scatter-add clauses. ROCm also has [fusion](crates/hephaestus-rocm/tests/fusion_contracts.rs) and [staggered](crates/hephaestus-rocm/tests/staggered_contracts.rs) test entry points. [Core stateful tests](crates/hephaestus-core/src/domain/stateful_update/tests_parameters.rs) already cover zero learning rate for all five rules in f32 and f64. | Legacy backlog statuses predate parts of the implementation. Reconcile each backend/consumer row using current values and failures. The [aggregate conformance entry](crates/hephaestus-conformance/src/assert_backend.rs) is a separate coverage obligation from individual suites. |
| [WGPU FFT resource requirements](crates/hephaestus-wgpu/src/application/fft/seam.rs) already share planning with preparation. [Core planner tests](crates/hephaestus-core/src/domain/fft/plan_tests.rs) cover ranks, axis selection, aliasing, and non-dense views. | Start v0.34 with consumer and hardware evidence. Preserve the delivered boundary and document unsupported layouts or backends explicitly. |
| [CUDA](.github/workflows/cuda.yml) and [ROCm](.github/workflows/rocm.yml) have SDK/adapterless PR lanes and opt-in hardware lanes. [WGPU CI](.github/workflows/wgpu.yml) uses software Vulkan. [Metal CI](.github/workflows/metal.yml) sets required-device flags. [PR #565](https://github.com/ryancinsight/hephaestus/pull/565) reports 101 native Windows Host tests. | Preserve each result at its evidenced scope. Attach physical NVIDIA, AMD and Vulkan runs separately. Qualify Windows HIP only if explicitly added in a minor sprint and proven on hardware. |
| The [Rust publish workflow](.github/workflows/rust-release.yml) names six packages and omits the facade. The [facade manifest](crates/hephaestus/Cargo.toml) has `publish = false` while facade rustdoc contains registry install examples. | v0.36.0 decides first publication, reconciles install instructions, and qualifies the facade under its supported features before advertising a package. |

`Core`, `Host`, `WGPU`, `CUDA`, `ROCm`, `Metal`, `Compute`, `Conformance`, and `Python` below refer to the corresponding packages in the inventory. Each version is a distinct sprint. The exit column is the evidence needed to close that sprint. Sprints are ordered within a minor line. Independent evidence can be gathered earlier and attached to the relevant candidate when it runs.

### v0.32 · Correctness and release baseline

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

Run `python3 scripts/verify-package-baseline.py --scope recovery` on Rust 1.95 to exercise that sequence with WGPU's minimal and default features. Both modes compile the same generic transfer, which uploads, copies and downloads a Host buffer. The WGPU type must satisfy the same Core trait bound. The [package probe](scripts/verify-package-baseline.py) also offers `--scope registry` for separate baseline and aligned consumers across WGPU, Metal, CUDA and ROCm. For a staging replay, package Host with `cargo +1.95.0 package -p hephaestus-host --locked` and supply its normalized `.crate` path through `--host-archive`.

<a id="v0329-baseline-review"></a>

### v0.32.9 baseline review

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

### First Coeus operation review

Reviewed [Coeus source at 905d9406e47b](https://github.com/ryancinsight/coeus/tree/905d9406e47b21166d66561d9a51863be5248e4b). The initial matrix uses f32. Additional dtypes require backend capability and value evidence.

| Coeus entry | Current route and Hephaestus seam | Acceptance for the next integration |
| --- | --- | --- |
| [`pad`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/shape/transform/pad.rs) | The public entry requires CPU-addressable storage and delegates to `coeus_cpu::pad_values`. [`PadOps`](crates/hephaestus-core/src/domain/pad.rs) accepts rank-specialized strided input and a caller-owned output. | Compare ranks 1–3 against the CPU reference with asymmetric pads, a nonzero offset and a nonzero constant. Reject overflow or bad shape before writing. |
| [`roll`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/shape/transform/roll.rs) | The public entry requires CPU-addressable storage and builds an output vector using per-element coordinate conversion. [`RollOps`](crates/hephaestus-core/src/domain/roll.rs) offers a typed, rank-specialized permutation into a strided destination. | Compare negative and large shifts, repeated axes and zero extents in ranks 1–3. Reject invalid dimensions and input/output aliasing before writes. |
| [`tril` and `triu`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/shape/transform/tril.rs) | Coeus masks the final two dimensions with a CPU-indexed loop. [`TriangularOps`](crates/hephaestus-core/src/domain/triangular.rs) accepts rank-2 views and a signed i64 diagonal. | Validate rectangular and batched results, signed extremes, and padded views against explicit coordinates. Keep batch dimensions in the adapter and preserve device residency. |
| [`sum_axis` and flattened `sum`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-ops/src/reduction/sum.rs) | The accelerator route already uses [`AxisReductionOps`](https://github.com/ryancinsight/coeus/blob/905d9406e47b21166d66561d9a51863be5248e4b/crates/coeus-accelerator/src/reduction.rs). Flattened sum may stage small tensors and then reads back a scalar. | Confirm f32 axis values, keep-dimension output and invalid-axis errors on dense and strided samples. Verify the dense scalar route and measure native NVIDIA dispatch separately from readback before changing staging policy. |

### v0.33 · Tensor operation and Coeus integration

[Coeus tensor operation matrix](docs/verification/coeus-tensor-capabilities.md) records the existing Core contracts, public Coeus routes, and qualification cases.

| Sprint | Crates and planned work | Exit evidence |
| --- | --- | --- |
| v0.33.0 | Review existing Coeus and provider contracts. Fix prepared WGPU/Metal full reductions so a strided input is refreshed in the same submission as the scalar reduction. | The matrix records the operator, dtype, rank/layout, oracle and typed failures for the initial routes. Host, software Vulkan and native Metal must pass the offset-input rewrite and output-padding clause. The current CUDA/HIP scalar round trip and Coeus adoption remain tracked. |
| v0.33.1 | Host, WGPU/Metal, CUDA, ROCm and Conformance. Write Host padding into the destination through Leto and share the const-rank roll plan across providers. Qualify pad, roll and triangular masks. | Compare reversed and offset views, extreme repeated shifts and f32 triangular diagonals against the shared oracles. Check output padding and typed rejection of short pad storage. Verify both hosted GPU lanes and native CUDA/HIP separately. |
| v0.33.2 | Core, Host, vendor providers, Conformance. Validate cat, split and stack rank and shape bookkeeping. | Round-trip split/cat and stack comparisons for empty slices, noncontiguous spans and short destinations. Assert sentinel preservation on failure. |
| v0.33.3 | Host, vendor providers, Conformance. Qualify gather and index-select. | Cross-check repeated, boundary and out-of-range indices with the published contract on native devices. Verify exact integer indexing and resident operands. |
| v0.33.4 | Host, vendor providers, Conformance. Qualify scatter, index-put and embedding scatter-add. | Exercise duplicate index policy, accumulation and index refusal against Host/Leto. Confirm all affected native kernels preserve unaffected output cells. |
| v0.33.5 | Host, vendor providers, Conformance. Verify masked-fill, where and tile under the documented dtype and layout rules. | Include all-true/all-false masks, scalar/broadcast cases where accepted, empty output and invalid layout. Capture any materialization or readback on the supported path. |
| v0.33.6 | Host, vendor providers, Conformance. Verify argmin/argmax, top-k, sort and nonzero. | Match the documented tie, NaN and ordering behavior with adversarial fixtures, `k=0`, bounds, and empty inputs. Verify metadata and output dtype through Coeus. |
| v0.33.7 | Core, Host, vendor providers. Verify dot, norms and cross product through the actual Coeus bindings. | Check basis-vector identities, batches of triples, numeric bounds and invalid storage. A single reduced-scalar download is measured separately from operand transfer. |
| v0.33.8 | Coeus consumer, Compute, Conformance and affected providers. Run tensor-level values and rejection cases with the released or staged graph. | Verify resolved identities, actual native dispatch, and the expected device/dtype/layout after one representative op from each required family. Compare runtime errors with the v0.33.0 matrix. |
| v0.33.9 | All affected packages. Review tensor regressions and identify cases that need composed execution. | Confirm the case-level downstream and Host results are reproducible on the same candidate. Assign any new public API to a minor kickoff. |
| v0.33.10 | Core, affected providers, Conformance and Coeus. Exercise an indexed tensor pipeline through the public consumer path. | Gather, mask and scatter-add run in sequence on the same device with a noncontiguous input. Compare the full output with the Leto reference and verify there is no implicit operand readback between operations. |

### v0.34 · FFT, sparse solvers and stencils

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

### v0.35 · Native backend and numerical qualification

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

### v0.36 · Distribution and freeze rehearsal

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

### v1.0 · Stable promotion

| Sprint | Qualification | Exit evidence |
| --- | --- | --- |
| v1.0.0-beta.1 | Freeze the public contract, defaults, typed errors, claimed precision, and backend/platform rows. Freeze the Rust distribution decision and Python installed surface. | The [stable checklist](checklist.md#stable-promotion) traces each critical requirement to an implementation and executable result. |
| v1.0.0-rc.1 | Test the exact candidate through the full native, API, package and downstream matrix. | Independent external installs and computations pass. Record exact source, staged artifact hashes and each required hardware result. Increment the RC and rerun affected gates if corrections are needed. |
| v1.0.0 | Confirm release authority and run affected gates on the final stable source. Promote artifacts in dependency order and publish the companion wheel. | Confirm install, provenance, checksums, documentation and regressions against the public artifacts. Internal Conformance advances with the workspace. |

### Python source and release review

[PyPI](https://pypi.org/project/hephaestus-python/0.20.1/) carries v0.20.1. The source manifest is v0.28.0, and the `pyproject.toml` version comment still describes workspace inheritance. Build and compare the v0.28.0 wheel before treating the manifest as a new release. Preserve the existing wheel tag and import names.

The [Array binding](crates/hephaestus-python/src/array.rs) accepts contiguous one-dimensional NumPy f32 on upload and returns a flat host NumPy array on download. Test this contract, including the rejection of unsupported layouts and dtypes. Inspect reachable shape-product checks before extending Python shape support. [CuPy parity](crates/hephaestus-python/tests/test_cupy_parity.py) can skip at module load when CUDA is unavailable, so keep a NumPy oracle for installed portable wheels and a separate CUDA-required CuPy lane. Python CUDA claims apply to opt-in source builds unless a suitable wheel flavor is explicitly qualified.

### Python v0.28 · Bridge and wheel correctness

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

### Python v0.29 · Provider alignment and stable wheel rehearsal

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

### Work to reconcile in v0.32.1

- Compare the old Eunomia cohort, Moirai package, Leto floor, and 0.29 SemVer entries with the current published manifests and release receipts. Retain only actionable residual checks in the active queue; retain old evidence in the existing records.
- Reconcile the FFT plan requirements item with ADR 0090 and the 0.32.0 capacity evidence. Keep consumer and unverified backend coverage with the FFT integration sprint.
- Recheck the Python release blocker against live PyPI and current workflow configuration. The remaining work is a current wheel build and publication rehearsal, with current publisher status verified in the release environment.
- Carry the independent Hephaestus/Coeus GPU patch review forward as a dependency. Match any overlapping candidate by its exact revision and acceptance gates before implementing the same scope here.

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
- Evidence: 2026-10-13, aarch64 macOS, Rust 1.95.0, standalone `--locked` graph:
  151 default WGPU/Metal, 85 minimal, 88 decomposition-only, 85 sparse-only,
  and 341 core/conformance/host Nextest tests pass with zero skips; strict
  Clippy, feature/facade checks, four doctests, and warning-denied rustdoc pass.
  All 191/142/189/147 consolidated cases retain their value or rejection
  contracts. Unsupported FP64 executes typed rejection before mutation for
  fusion, stateful updates, and cross-entropy backward. The shared local
  Hermes/Hephaestus consumer reduces 515 exact dyadic inputs to -37.625 on
  both native NEON and Metal under Rust 1.97.0.
- Design: ADR 0047 makes Metal an adapter of WGPU. FFT, fusion, triangular
  masking, cross product, arg-reduction/top-k, interpolation, and adaptive
  pooling therefore use the existing WGPU implementations on Metal.
- Publication closure: partition upstream decomposition aggregation, WGPU
  device ownership/lifetimes, and shared CTC dispatch into leaf modules, and
  replace the old utility modules with identity/tolerance and storage-binding
  responsibilities. Integrate upstream `cf811ae9`, partition its typed
  comparison/arithmetic dispatch and host decomposition type/solve utilities,
  and remove the internal upload-only forwarding function. Mathematical operation order remains unchanged; later
  conversion closure makes representation boundaries explicit.
  Implementation-bearing manifests fall from 17 to
  the recorded 14; utility modules fall from two to zero. See the scoped
  [design note](docs/verification/macos/design.md).
- Upstream conversion closure: replace 64 moved casts without exclusions;
  preserve pointer identity, validated grids, native canary inputs, and Python
  integers. Reject oversized CUDA count words before dispatch. Three new
  bit-pattern/reference/boundary tests raise the complete required-Metal
  workspace run to 780 passing tests; strict Clippy also passes.
- Hosted calibration closure: replace the empirical precision cuts with
  operation/precision error envelopes derived from the portable builtin model;
  preserve every probe value, reported error, and live grade assertion. Exact
  rational tests prove outward bounds; zero identities and required Metal
  acquisition reject invalid results and device faults.
- Python closure: remove the deprecated workspace-wide extension feature that
  prevents embedded test executables from linking Python. Preserve Maturin's
  environment-selected extension mode and use PyO3's cdylib build helper. Both
  Rust tests pass; the WGPU lifecycle executes its three binding clauses, and
  a real imported extension computes exact add/sum/min/max Metal values without
  linking the interpreter library. External dependency identities stay fixed.
- Loader closure: recognize dyld's direct-image missing-path grammar without
  concealing dependency, invalid-image, or missing-symbol faults. Driver/NVRTC
  symbol tests select the real macOS system library. Nine loader contracts
  pass, and required CUDA still rejects absent hardware. The complete locked
  Rust 1.97.0 workspace passes 777 tests with zero Nextest skips.
- Conversion closure: replace bare casts throughout fixed/staggered FD
  conformance, CTC and window metadata, host CTC/FD, prepared-output identity
  tests, and Metal Laplacian fixtures with checked/lossless/native-precision
  conversions. Conformance/core/host/ROCm/WGPU counts fall from
  50/48/37/169/319 to 30/24/19/162/298 under the unchanged budget. Fixture
  domains, values, tolerances, and operation order retain their contracts.
- Residual: hosted workflow execution and Intel hardware are unmeasured;
  the separate forwarding-crate retirement and native-kernel/performance
  roadmap retain their existing scope. Target version: 0.20.4.

<a id="heph-shape-ops-provider-1"></a>

## HEPH-SHAPE-OPS-PROVIDER-1 — Device-neutral shape/indexing seam [minor] [arch] — todo
- Current review: Reinventory the operations at `92cc0ad2b62d` before adding a seam. The v0.33 sprint rows cover the current implementations and the Coeus acceptance needed for each family.
- Priority: feature.
- milestone: M-backend-parity. Exit check: its host and WGPU legs run in the M-compute-contracts host
  and WGPU exits, its Metal leg in `HEPH-MACOS-METAL-CONFORMANCE-1`; none exercises CUDA/ROCm (next ladder revision).
- Status: split one op at a time (per ADR 0062's precedent), not one
  `ShapeOps` seam. Delivered: `PadOps` (ADR 0062), `RollOps` (ADR 0069),
  `TriangularOps` (ADR 0070, tril/triu) — all host + wgpu.
- Triangular residual: CUDA and ROCm implementors plus the
  `assert_backend_contract` aggregate fold remain tracked scope; host + wgpu
  delivery does not close those backend obligations. The canonical WGPU
  implementation also passes the required-device Metal lane (ADR 0047).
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
- Dependency: Atlas shared `.github/workflows/lockfile-guard.yml`, pinned here at `886d85b0`; diagnose account hosted capacity before changing routing.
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
  the shared Atlas workflow to hash-preserving staging revision 20c9398.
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

## [HEPH-SCAN-LIMIT-AUDIT] [patch] — done

- Owner: Codex; scope: scan theorem/ADR and synchronized provider PM records.
- Acceptance: determine whether the current one-workgroup tiled scan actually
  hits a line-length workgroup/shared-memory limit before adding a multi-pass
  kernel; record the algebraic bound and a concrete re-open trigger.
- Evidence: both WGPU and CUDA contracts already exercise `L = 513` with
  `BlockWidth::DEFAULT` (`W = 256`), so `L > W` is covered. Each lane loops
  over `ceil(L/W)` values while shared storage remains exactly `W` partials;
  shared-memory use is therefore `O(W)`, independent of `L`. No correctness
  gap justifies a multi-pass implementation in this increment.
- Closure: KS-5b remains a performance follow-up only; reopen when a measured
  device-specific line-length or latency budget is exceeded, with a derived
  floating-point bound for any reordered multi-pass path.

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

## HEPH-ROLL-F64-GPU-1 — Run the n-D roll contract at f64 on CUDA/ROCm [patch] — todo
- milestone: M-compute-contracts.
- Outcome: the #483 n-D roll contract runs at f64 on CUDA and ROCm devices.
- Scope: `crates/hephaestus-{cuda,rocm}/tests/roll_contracts.rs` (one line
  each).
- Evidence: #483 runs i32+f32 on GPU; `CudaRollOps`/`RocmRollOps` are
  generic over `DialectScalar` so f64 compiles, but no device was
  available to verify dispatch.
- Acceptance: add the f64 lines when a CUDA/ROCm device is at hand and
  watch them pass; do not land blind.
- Dependencies: none. Priority P3.
- Verification: required-device contract run.
- Last-update: 2026-10-14.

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

<a id="heph-semver-pr-pin"></a>
## HEPH-SEMVER-PR-PIN — Report pull-request SemVer results by crate [verification] — done

- basis: 53ffe514f3ab68afec037195ca2ac625f88cdc11; priority: verification; milestone: M-compute-contracts; needs: none; scope: `.github/workflows/ci.yml`.
- The former comparison reported a dependency-resolution error as a required version bump in [PR #545](https://github.com/ryancinsight/hephaestus/pull/545). Both workflow pins now select the Atlas PR verifier with isolated, locked rustdoc builds.
- Local verification with cargo-semver-checks 0.51.0 reported a deliberately removed function as a version update (100) and an unresolved provider as an execution failure (101). Core, CUDA, Host, Metal and WGPU also produced verdicts in a macOS comparison against the unchanged API.
- Hosted [PR #573 CI](https://github.com/ryancinsight/hephaestus/actions/runs/47127306582) returned a comparison verdict for all five packages. See [ATLAS-PUB-013](../../backlog.md#atlas-pub-013) and [the registry-baseline work](#heph-semver-baseline-028).

<a id="heph-leto-floor"></a>
## HEPH-LETO-FLOOR — Qualify the Leto dependency floor [verification] — done

- basis: 53ffe514f3ab68afec037195ca2ac625f88cdc11; priority: verification; milestone: M-compute-contracts; needs: none; scope: `Cargo.toml` and `Cargo.lock`.
- The manifest now admits Leto and Leto Ops starting at 0.52.0 and documents both provider roles. Locked metadata resolves one crates.io identity at exactly 0.52.0 for each crate. `cargo +1.95.0 check --workspace --all-targets --locked --offline` passed on macOS arm64 against those floor versions.
- The same graph resolves Aequitas 0.5.0, Eunomia 0.12.1, Moirai Sync 0.12.0 and Themis Topology 0.11.5 from crates.io. Older Git floors 0.46.1 and 0.47.0 are outside the current requirements.

<a id="heph-rocm-api-compare-pin"></a>
## HEPH-ROCM-API-COMPARE-PIN — Qualify the ROCm and Compute SDK API comparison [verification] — done

- basis: c18d8e936be6; priority: verification; milestone: M-compute-contracts; needs: Linux ROCm SDK; scope: `.github/workflows/rocm.yml`.
- The former verifier reused baseline Core build output on the candidate side. An unresolved Core import blocked the API step after the SDK tests passed in [PR #546](https://github.com/ryancinsight/hephaestus/pull/546) and [PR #569](https://github.com/ryancinsight/hephaestus/pull/569).
- The SDK lane now uses the same Atlas PR verifier with strict mode. It builds all features against each side’s own Core and lock and keeps the version class enforced. Compute joins the SDK comparison because its full feature surface enables ROCm.
- The [pooling replay](https://github.com/ryancinsight/hephaestus/actions/runs/47127384602) and [roll replay](https://github.com/ryancinsight/hephaestus/actions/runs/47127556538) resolved their new Core imports and produced verdicts for ROCm and Compute. AMD device qualification remains tracked with each affected backend sprint.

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
