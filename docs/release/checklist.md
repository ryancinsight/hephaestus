# Hephaestus release checklist

## IR 0.2.2 [patch]

- [x] [patch] Verify nested break targets, recovery, binary identity and warm allocation counts (#733).
- [ ] [patch] Verify hosted checks and published IR consumption after the provider release.

## IR 0.2.1 [patch]

- [x] [patch] Compare fresh and reused emission, typed constant identity,
  portable ID limits, cross-word definitions and recovery after failure.
- [x] [patch] Validate emitted words with spirv-val and compile the WGPU and facade consumers.
- [ ] [patch] Verify hosted gates, provider publication and registry consumption (#732).

[Versioned backlog](../../backlog.md#hephaestus-stable-qualification) · [Milestone exits](../../backlog/milestones.md) · [Release scope](../adr/0088-release-scope-1-0.md)

## Next sprint · v0.32.1

Use the [recorded release baselines](../../gap_audit.md#incremental-release-baseline) and the repository's fetched default branch. Record pass, fail, blocked, or out of scope, with a reason, for each applicable row. A verification-only sprint can close at the current version.

Implementation evidence at `9806978220c2` includes the Host suite, index-packing regressions, allocation measurements, and a fresh external candidate graph with CUDA and ROCm vendor features disabled. Both native sparse cases passed on the required Metal runner, and the sparse PR merged in `26443d85825b`. The external vendor qualification box remains open. [Sparse implementation](https://github.com/ryancinsight/hephaestus/pull/568) · [Native Metal run](https://github.com/ryancinsight/hephaestus/actions/runs/46935781402).

- [x] Run the [Metal sparse contract](../../crates/hephaestus-metal/tests/contract/sparse.rs) with `HEPHAESTUS_METAL_REQUIRE_DEVICE=1` and `HEPHAESTUS_WGPU_REQUIRE_DEVICE=1`. Compare valid sparse output with Host values and verify the invalid shape returns the expected typed error. Record the adapter and executed cases. See the [macOS evidence and checklist](../verification/macos/checklist.md).
- [ ] Build a fresh external graph with Host plus WGPU, CUDA, ROCm, and Metal, enabling vendor features in their own supported environments. Confirm one Core device trait identity and one version of each exchanged Leto, Eunomia and Aequitas type. Validate feature-minimal and default modes.
- [ ] Cross-check the open API workflow and board findings against current results. Validate candidate and baseline docs against their own Core graphs and preserve the distinction between incompatible API and a tool failure.
- [ ] Record which packages need a version change and which sprint exits are verification-only. If Host joins the 0.32 cohort, test migration from published Host 0.30.0 before recording the package target.

## Every sprint

- [ ] Record backlog item, owner, change class, affected package(s), previous release(s), source SHA, exact acceptance cases, and downstream caller if applicable.
- [ ] Run `cargo fmt --all -- --check`, warning-denied Clippy and rustdoc, applicable locked tests and doctests, and the affected feature/platform lanes. For baseline host checks, run `cargo nextest run --locked -p hephaestus-core -p hephaestus-host -p hephaestus-conformance -p hephaestus-compute`. Run backend tests from their package workflows with the committed lock and feature selections.
- [ ] Compare public API, feature defaults, dependency floor and behavioral contracts to each affected package's own released baseline. Document intentional pre-1.0 breaks and what downstream callers need to change. Record checks separately for any package with a first release.
- [ ] Record executable claims against the test name, feature set, adapter/backend, driver/toolkit, OS, dtype/layout, oracle or error expectation, exact revision, and run URL. Report required device skips as blocked.
- [ ] For affected performance paths, compare previous and current artifacts on the same device and workload. Record warm-up/sample settings, latency or throughput, allocation count and peak bytes, with transfers and kernel execution identifiable. Verify the numerical bound and error semantics before claiming improvement.
- [ ] Update backlog status and link the evidence. For releases, record versions, tags, artifacts, registry checksums and a fresh install. For verification-only sprints, record the verified revision and leave the package versions at the current release.

## Incremental sprint closeout

Check a version only when its [backlog exit](../../backlog.md#hephaestus-stable-qualification) is supported by a result. Record the tested version(s), source SHA, artifact or run URL, and whether the sprint produced a release. A blocked required exit stays unchecked. Close the minor line when its required exits pass. Record further sprints in numeric order as scope or evidence requires.

### v0.32

[Scope and acceptance for this line](sprints.md#v032--correctness-and-release-baseline).

- [x] **v0.32.1** · Metal sparse and Host/provider graph.
  Merged in [PR #568](https://github.com/ryancinsight/hephaestus/pull/568) after native Metal qualification.
- [ ] **v0.32.2** · Adaptive-pool window arithmetic.
  [Implementation PR #569](https://github.com/ryancinsight/hephaestus/pull/569) covers overflow, strided views, and shared launch planning at its head. Core, Host and WGSL checks passed. Hosted Metal passed. The ROCm run failed when API-comparison rustdoc could not resolve the new Core module, and the AMD hardware job was skipped. [Metal run](https://github.com/ryancinsight/hephaestus/actions/runs/46944260125) · [ROCm run](https://github.com/ryancinsight/hephaestus/actions/runs/46944260073). The [isolated-target SDK replay](https://github.com/ryancinsight/hephaestus/actions/runs/47127384602) passed. Native AMD execution remains open.
- [ ] **v0.32.3** · Native HIP empty products.
  [Implementation PR #570](https://github.com/ryancinsight/hephaestus/pull/570) covers whole-buffer filling and strided zero-contraction dispatch. Hosted checks passed, including Linux ROCm SDK and adapterless coverage. The native AMD job skipped, so this row remains open. [ROCm run](https://github.com/ryancinsight/hephaestus/actions/runs/47022381281).
- [ ] **v0.32.4** · f64 roll and zero-rate stateful updates.
  [Implementation PR #571](https://github.com/ryancinsight/hephaestus/pull/571) records rank specialization and the zero-rate differential. Core and Host tests, generated shader checks, and CPU kernel probes passed. Hosted Metal, WGPU and CUDA jobs passed. The [original ROCm run](https://github.com/ryancinsight/hephaestus/actions/runs/47124571035) hit the stale Core artifact. The [revised SDK run](https://github.com/ryancinsight/hephaestus/actions/runs/47127556538) passed both locked comparisons. Required native execution remains open.
- [x] **v0.32.5** · API comparison and dependency floors.
  [Implementation PR #573](https://github.com/ryancinsight/hephaestus/pull/573) shares the verifier from [Atlas #890](https://github.com/ryancinsight/atlas/pull/890). The local replay reproduced the old Core import failure and passed with isolated build outputs. A deliberate API break returned 100, and dependency resolution failure returned 101. The Rust 1.95 workspace check passed with the locked Leto and Leto Ops 0.52.0 floor. The [hosted SDK run](https://github.com/ryancinsight/hephaestus/actions/runs/47127304682) compared ROCm and Compute successfully. Both Core import replays passed. Merged as `6de84783bfa3`. Native AMD acceptance belongs to the affected backend sprints.
- [ ] **v0.32.6** · Long-axis CUDA reduction.
  [Implementation PR #574](https://github.com/ryancinsight/hephaestus/pull/574) consolidates CUDA f32/f64 sum and mean planning across the eager and prepared APIs. The two-pass plan retains at most 1,022 partial values. The planner and generated-kernel CPU replay passed. The [hosted CUDA SDK run](https://github.com/ryancinsight/hephaestus/actions/runs/47130949460) passed. Native CUDA contracts and same-device timings remain open.
- [ ] **v0.32.7** · Readback and driver lifetimes.
  WGPU transfer and hybrid matrix-panel readback share retained completion slots, one submission-indexed deadline and scoped validation. Packed subrange reads return only the requested bytes. The fixtures cover independent contended reads, unchanged host destinations on typed rejection, and reuse of staging and host storage across matrix-panel reads. The [software Vulkan](https://github.com/ryancinsight/hephaestus/actions/runs/47140248048) and [native Metal](https://github.com/ryancinsight/hephaestus/actions/runs/47140248036) checks passed, and PR #575 merged as `3e601a7e1bec`. Native CUDA and ROCm lifetime evidence remains open.
- [x] **v0.32.8** · Feature and package baseline.
  Rust 1.95 passed 18 isolated workspace feature checks, 16 consumer probes and six released archive API comparisons. ROCm ran adapterless on macOS. The [required software Vulkan example](https://github.com/ryancinsight/hephaestus/actions/runs/47148301798) passed for zero, 4 and 1,024 values. [PR #576](https://github.com/ryancinsight/hephaestus/pull/576) merged as `7dc6fa5d4e4d`. The [release job](https://github.com/ryancinsight/hephaestus/actions/runs/47203162215/job/144600938751) confirmed Host 0.31.0 on crates.io and pushed its tag.
- [x] **v0.32.9** · Baseline evidence review.
  The [baseline review](sprints.md#v0329-baseline-review) records previous sprint evidence, remaining native qualification and the first Coeus operation list. The ordered WGPU recovery fixture passed on [software Vulkan](https://github.com/ryancinsight/hephaestus/actions/runs/47155291285) and [native Metal](https://github.com/ryancinsight/hephaestus/actions/runs/47155291272). [PR #577](https://github.com/ryancinsight/hephaestus/pull/577) merged as `ae17f217d51c`.
- [x] **v0.32.10** · Partial provider upgrade and lockfile repair.
  The [published-artifact run](https://github.com/ryancinsight/hephaestus/actions/runs/47204320791/job/144604187803) at `79a9da0560da` reproduced the mixed Core 0.30.0/0.32.0 `HostDevice: ComputeDevice` error in both WGPU feature modes. Updating to Host 0.31.0 restored one Core 0.32.0 next to WGPU 0.32.0, and the same locked transfer passed in both modes. The run recorded all three registry checksums. Host 0.31.0 resolved to SHA-256 `f91e49bd831ebcbe046ebe60892f9e6abe929f77e4b71576cbf1ca63da5da7ae`. Verification-only sprint.

### v0.33

[Scope and acceptance for this line](sprints.md#v033--tensor-operation-and-coeus-integration).

- [ ] **v0.33.0** · Coeus capability scope and prepared full reduction.
  The [operation matrix](../verification/coeus-tensor-capabilities.md) records existing seams, Coeus binding gaps and first-pass cases. The prepared full reduction composes the shared pack and reduction in one WGPU submission, including Metal. All 94 local Host contracts passed at `d0ec694e5b14`, including the offset-input rewrite and output-padding clause. WGPU's minimal-feature build and warning-denied WGPU/Metal library Clippy passed. Close after the software Vulkan and native Metal lanes confirm the same clause.
- [ ] **v0.33.1** · Pad, roll and triangular masks.
  Host padding uses Leto's caller-owned output path when the output layout is injective and both buffers can be borrowed together. A local f32 allocation probe around the operation on a 511×509 input and 514×514 output measured one 1,056,784-byte allocation before the change and zero after it, for both dense and strided destinations. The shared roll plan reduces each signed shift through its unsigned magnitude and combines residues without a signed intermediate. Provider fixtures cover extreme repeated shifts and short pad storage. The triangular masks with reversed input and padded output are instantiated at i32 and f32 on every provider and at f64 on Host, CUDA and ROCm. Device execution remains part of the sprint exit.
- [ ] **v0.33.2** · Cat, split and stack.
  The Host probe joined two f32 inputs of 256×512 with destinations already allocated. The largest allocation during each call fell from 1,048,576 bytes to 224 bytes for dense cat, dense stack and strided stack. Host split validates every destination before copying. The provider contracts exercise a strided split/cat round trip with an empty segment and check that a short late destination leaves earlier segments untouched. Stack compares reversed input and padded output against Leto. Device execution remains part of the sprint exit.
- [ ] **v0.33.3** · Gather and index-select.
  Index-select reuses the gather dispatch through a const-rank broadcast layout. The GPU paths share one pipeline cache entry per scalar and workgroup width while the original index buffer stays resident. The shared fixture checks exact u32 values, repeated and boundary indices, reversed strides, output padding, short storage and read-buffer aliasing. It rejects an output aliasing the indices before dispatch. Nine Core selection tests and all 96 Host contracts passed locally. The CUDA and HIP generated sources passed a CPU replay, and Naga validated WGSL. Record hosted and physical-device coverage at the tested revision.
- [ ] **v0.33.4** · Scatter, index-put and embedding gradients.
- [ ] **v0.33.5** · Mask, where and tile.
- [ ] **v0.33.6** · Arg reduction, top-k, sort and nonzero.
- [ ] **v0.33.7** · Dot, norms and cross product.
- [ ] **v0.33.8** · Packaged Coeus device execution.
- [ ] **v0.33.9** · Tensor regression review.
- [ ] **v0.33.10** · Resident Coeus gather, mask and scatter pipeline.

### v0.34

[Scope and acceptance for this line](sprints.md#v034--fft-sparse-solvers-and-stencils).

- [ ] **v0.34.0** · FFT, sparse and stencil contract kickoff.
- [ ] **v0.34.1** · FFT requirements and capacity boundaries.
- [ ] **v0.34.2** · FFT arithmetic and normalization.
- [ ] **v0.34.3** · Apollo retained FFT workspace.
- [ ] **v0.34.4** · Kwavers capacity admission.
- [ ] **v0.34.5** · Collocated FDTD and fixed stencils.
- [ ] **v0.34.6** · Native staggered pair.
- [ ] **v0.34.7** · Sparse and decomposition qualification.
- [ ] **v0.34.8** · Ordering and resource reuse.
- [ ] **v0.34.9** · Packaged solver evidence review.
- [ ] **v0.34.10** · Interleaved FFT and stencil queue execution.

### v0.35

[Scope and acceptance for this line](sprints.md#v035--native-backend-and-numerical-qualification).

- [ ] **v0.35.0** · Native capability matrix kickoff.
- [ ] **v0.35.1** · Interpolation and pooling values.
- [ ] **v0.35.2** · Parameterized unary and fusion.
- [ ] **v0.35.3** · CTC, attention and loss.
- [ ] **v0.35.4** · Transfer and ownership stress.
- [ ] **v0.35.5** · Vulkan f64 and tail tolerances.
- [ ] **v0.35.6** · Native NVIDIA and AMD admission.
- [ ] **v0.35.7** · Aggregate backend conformance.
- [ ] **v0.35.8** · Same-device performance baseline.
- [ ] **v0.35.9** · Native support matrix review.
- [ ] **v0.35.10** · Multi-adapter selection and provenance.
- [ ] **v0.35.11** · Native support floor verification.

### v0.36

[Scope and acceptance for this line](sprints.md#v036--distribution-and-freeze-rehearsal).

- [ ] **v0.36.0** · Facade distribution and API review.
- [ ] **v0.36.1** · Dependency floors and MSRV.
- [ ] **v0.36.2** · Ordered Rust package rehearsal.
- [ ] **v0.36.3** · Facade feature and example checks.
- [ ] **v0.36.4** · Docs and migration audit.
- [ ] **v0.36.5** · Packaged downstream rehearsal.
- [ ] **v0.36.6** · Native hardware workflow rehearsal.
- [ ] **v0.36.7** · Python and Rust artifact staging.
- [ ] **v0.36.8** · Packaging regression closure.
- [ ] **v0.36.9** · Initial distribution rehearsal review.
- [ ] **v0.36.10** · Partial Rust release recovery.
- [ ] **v0.36.11** · Downstream upgrade and recovery rehearsal.

### Python v0.28

[Scope and acceptance for this line](sprints.md#python-v028--bridge-and-wheel-correctness).

- [ ] **v0.28.0** · Published-to-source wheel bridge.
- [ ] **v0.28.1** · NumPy input contract.
- [ ] **v0.28.2** · Shape and extent bounds.
- [ ] **v0.28.3** · Backend selection and exceptions.
- [ ] **v0.28.4** · Lifetime and transfer ownership.
- [ ] **v0.28.5** · Portable NumPy parity.
- [ ] **v0.28.6** · Matrix, spectral and sparse parity.
- [ ] **v0.28.7** · Wheel platform matrix.
- [ ] **v0.28.8** · CUDA source and CuPy parity.
- [ ] **v0.28.9** · Python bridge evidence review.
- [ ] **v0.28.10** · Installed upgrade from published wheels.

### Python v0.29

[Scope and acceptance for this line](sprints.md#python-v029--provider-alignment-and-stable-wheel-rehearsal).

- [ ] **v0.29.0** · Provider and Python API alignment.
- [ ] **v0.29.1** · Installed API and provider identity.
- [ ] **v0.29.2** · Numerical and dtype boundaries.
- [ ] **v0.29.3** · Exception and feature behavior.
- [ ] **v0.29.4** · Threaded use and retained allocations.
- [ ] **v0.29.5** · Portable wheel performance.
- [ ] **v0.29.6** · Examples and NumPy bounds.
- [ ] **v0.29.7** · Wheel hashes and attestations.
- [ ] **v0.29.8** · Protected publishing rehearsal.
- [ ] **v0.29.9** · Wheel feature and platform evidence review.
- [ ] **v0.29.10** · Wheel loader dependencies and platform tags.
- [ ] **v0.29.11** · Python candidate upgrade and recovery.

## Package qualification

| Done | Package | Candidate acceptance |
| --- | --- | --- |
| ☐ | Core | Document `ComputeDevice`, buffer ownership, provenance, transfer and wait behavior, typed errors, capability discovery, and validated plan/layout/quantity inputs. Test invalid admission before mutation and exact limit boundaries. |
| ☐ | Host | Reference and checked-error cases run with its published dependency graph. Validate the actual direct consumer against the same Core trait identity as the accelerators. |
| ☐ | WGPU | Linux software Vulkan supplies portability and canary coverage. Run value, tolerance, resource, and lifetime regressions on physical Vulkan hardware on the advertised OS rows. Record WGPU ABI and supported feature limits. |
| ☐ | CUDA | Execute with `HEPHAESTUS_CUDA_REQUIRE_DEVICE=1` on supported NVIDIA hardware. Cover driver admission, stream/transfer contracts, required numerical operations, and reduction throughput through Coeus if affected. |
| ☐ | ROCm | Execute Linux HIP with `HEPHAESTUS_ROCM_REQUIRE_DEVICE=1` on supported AMD hardware. Cover empty/strided products, claimed FFT/stencil operations, and typed capability failures. Gate any proposed Windows HIP claim on its own device run. |
| ☐ | Metal | Execute on Apple silicon with both required-device flags and native Metal adapter selection. Qualify minimal/default, sparse and decomposition modes, supported precisions, and CTC capability rejection or verified support. |
| ☐ | Compute facade | Decide registry support and validate package naming, facade re-exports and backend selection. Compile with no defaults, default features, and each supported vendor combination. Build and run the relevant external examples. |
| ☐ | Conformance | Run the shared cases through every stable backend. Assert capability-dependent rejection and missing hardware separately, and record any deliberate backend difference with its documented limit. |
| ☐ | Python | Complete the wheel qualification below and match the installed API and provider support to the documented platform matrix. |

## Downstream qualification

- [ ] Coeus exercises one accelerator tensor operation through its normal API from a clean candidate dependency graph. Include an invalid or aliasing case and verify device residency for the advertised execution path.
- [ ] Apollo runs prepared FFT on the candidate with independent value comparison. Include a prime-length or other nontrivial plan and repeat execution with the same workspace.
- [ ] Kwavers exercises FFT capacity admission and a provider-owned stencil through its normal entry point. Record the valid result, typed above-limit rejection and absence of allocation before rejection.
- [ ] Check Athena sparse/dense/decomposition callers and Moirai scheduling integration where advertised or affected. Run the actual consumer fixture where one is required by the accepted support scope.
- [ ] Confirm the external consumers and any public examples use one Core package and the intended published or staged versions of exchanged types. Record resolver output and runtime evidence separately.

## Python wheel qualification

- [ ] Check the explicit `crates/hephaestus-python/Cargo.toml` version against the release tag and the installed `hephaestus-python` metadata. Validate the `pyhephaestus` import at every declared CPython, OS and wheel architecture combination. Map Rust beta/RC labels to the Python prerelease version represented by the build.
- [ ] Install the built wheel in a clean environment. Compare NumPy upload, representative compute, reduction, and readback with a CPU reference where the supported WGPU device is available. Check shape/dtype and backend-unavailable errors explicitly. Test the opt-in CUDA source path separately on NVIDIA hardware for a CUDA claim.
- [ ] Exercise the protected `pypi` workflow with the intended artifact set, verify provenance, and record published files and hashes after authorized promotion. The release evidence includes what ran on actual devices.

## Stable promotion

- [ ] **Beta**. Close the Rust v0.36 and Python v0.29 lines after their full sprint and milestone exits pass. Approve the critical capability matrix per backend, platform, dtype, layout, and operation. Every critical row has an owner, product entry point, implementation, and test. Document supported, capability-gated and deferred rows in the API and migration documentation. Resolve every open correctness issue that affects a supported contract.
- [ ] **Release candidate**. Execute all required hardware, package, docs/API, and downstream gates on the candidate. Capture Rust 1.95 MSRV evidence or the reviewed replacement floor, the dependency graph, and fresh registry-only consumer checks. Resolve board schema findings and review the recorded run failures and skips.
- [ ] **Release candidate packaging**. Stage Core before dependents, WGPU before Metal, and the facade after its enabled providers. Check train-specific external dependencies are already available or staged in their own dependency order. Verify typed provider identity, package and wheel builds, version/manifest alignment, and artifact contents before tagging stable.
- [ ] **Stable**. Record release authority. Verify the final stable source and artifact manifests match the approved candidate except for reviewed release metadata. Rebuild and rerun the affected gates on the final source, then publish in the qualified order. Verify the registry packages, wheel checksums, docs, and independent installs. Keep any failed publication or installation open until verified.
