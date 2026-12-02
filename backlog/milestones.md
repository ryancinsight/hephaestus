# Hephaestus milestone ladder

[Release scope and support policy](../docs/adr/0088-release-scope-1-0.md) · [Versioned backlog](../backlog.md#hephaestus-stable-qualification) · [Release checklist](../checklist.md)

<a id="M-compute-contracts"></a>
**M-compute-contracts** (0.32.9) needs: (none) — current device and reference contracts, v0.32.1–v0.32.9.

- exit: Core, Host, conformance and facade host checks pass from the fetched default commit. An external graph compiles with the documented Host/Core/provider identity.
- exit: required Metal sparse values and invalid-shape rejection pass. WGPU runs `cargo run -p hephaestus-wgpu --example prepared_map_reduction --locked` with a real result and runs the required portable tests. An adapter-unavailable skip is an open exit. Existing correctness cases are reproduced or resolved with exact-source results and hardware blockers recorded.
- exit: release tooling distinguishes API failures from resolution or documentation failures. The current contract set and outstanding backend-specific requirements are mapped in the checklist.

<a id="M-backend-parity"></a>
**M-backend-parity** (0.35.9) needs: M-compute-contracts — native capability and consumer coverage, v0.33.0–v0.35.9.

- exit: the required Coeus tensor, Apollo FFT and Kwavers capacity/stencil paths use the public APIs from a fresh package graph and execute representative value/rejection cases. Include affected Athena and Moirai acceptance where applicable.
- exit: Host reference and shared conformance cover all critical operations. Native WGPU Vulkan, NVIDIA CUDA, Linux AMD ROCm and Apple Metal results substantiate every advertised capability with dtype/layout and adapter recorded. Software WGPU and SDK-only lanes provide their own evidence.
- exit: supported capability limits and numerical/performance evidence are documented. Close required correctness items or keep the milestone open. Record scope decisions for optional or deferred rows.

<a id="M-1.0"></a>
**M-1.0** (1.0.0) needs: M-backend-parity — distribution and stable qualification, starting at v0.36.0.

Each minor line closes when its `.9` review and any required `.10+` work pass. The independent Python wheel track must complete v0.29.9 and any required follow-ups.

- v0.36.0–v0.36.9 exit: rehearse ordered Rust packaging and Python wheel validation, complete the facade distribution decision, test public features and supported platforms, and resolve packaging regressions.
- Beta exit: freeze and document the critical support and public API matrix after review.
- RC exit: exact-source acceptance and independent consumer results pass with all applicable hardware and distribution gates in the [release checklist](../checklist.md#stable-promotion).
- Stable exit: release authority is recorded, verified artifacts are published in dependency order, and independent installs succeed. Internal conformance advances with the repository release.
