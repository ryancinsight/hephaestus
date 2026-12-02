# Hephaestus release checklist

[Versioned backlog](backlog.md#hephaestus-stable-qualification) · [Milestone exits](backlog/milestones.md) · [Release scope](docs/adr/0088-release-scope-1-0.md)

## Next sprint · v0.32.1

Use the [recorded release baselines](gap_audit.md#incremental-release-baseline) and the repository's fetched default branch. Record pass, fail, blocked, or out of scope, with a reason, for each applicable row. A verification-only sprint can close at the current version.

- [ ] Run the [Metal sparse contract](crates/hephaestus-metal/tests/contract/sparse.rs) with `HEPHAESTUS_METAL_REQUIRE_DEVICE=1` and `HEPHAESTUS_WGPU_REQUIRE_DEVICE=1`. Compare valid sparse output with Host values and verify the invalid shape returns the expected typed error. Record the adapter and executed cases. See the [macOS evidence and checklist](docs/verification/macos/checklist.md).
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

- [ ] **Beta**. Approve the critical capability matrix per backend, platform, dtype, layout, and operation. Every critical row has an owner, product entry point, implementation, and test. Document supported, capability-gated and deferred rows in the API and migration documentation. Resolve every open correctness issue that affects a supported contract.
- [ ] **Release candidate**. Execute all required hardware, package, docs/API, and downstream gates on the candidate. Capture Rust 1.95 MSRV evidence or the reviewed replacement floor, the dependency graph, and fresh registry-only consumer checks. Resolve board schema findings and review the recorded run failures and skips.
- [ ] **Release candidate packaging**. Stage Core before dependents, WGPU before Metal, and the facade after its enabled providers. Check train-specific external dependencies are already available or staged in their own dependency order. Verify typed provider identity, package and wheel builds, version/manifest alignment, and artifact contents before tagging stable.
- [ ] **Stable**. Record release authority. Verify the final stable source and artifact manifests match the approved candidate except for reviewed release metadata. Rebuild and rerun the affected gates on the final source, then publish in the qualified order. Verify the registry packages, wheel checksums, docs, and independent installs. Keep any failed publication or installation open until verified.
