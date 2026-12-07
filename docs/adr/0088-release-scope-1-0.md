# ADR 0088: Hephaestus release scope for 1.0

- Status: Accepted
- Date: 2026-11-10
- Revised: 2026-12-02
- Class: `[arch]` `[minor]`

## Context

Hephaestus provides the shared accelerator substrate for Atlas. It owns
device admission, typed buffers, dispatch, and backend capability contracts.
Core, WGPU, CUDA, ROCm and Metal have 0.32.0 packages, with separate release
baselines for Host and the Python wheels. Published dependency identity and
native device verification determine the supported consumer surface.

## Decision

Keep the three capability milestones in [the milestone ladder](../../backlog/milestones.md).
Use the [versioned backlog](../../backlog.md#hephaestus-stable-qualification) for
patch and minor sprints and the [release checklist](../release/checklist.md) for
promotion. Record the change class against each package's own published
baseline. Plan individual patch sprints in numeric order for each minor line.
Continue through `.10`, `.11`, and later as the work requires. Advance to the
next minor after the current line meets its required exits. Begin the existing
Rust line at its next unfinished patch. Use an independently versioned Python
wheel track and keep the conformance crate internal. Review facade registry
readiness before freezing the stable packaging surface.

Qualification covers the device contract and every advertised combination of
backend, platform, operation, dtype and layout. The proposed native scope for
freeze includes physical Vulkan for WGPU, NVIDIA CUDA, Apple Metal through
WGPU and Linux AMD ROCm. Each supported row needs actual device execution
alongside host-reference values or a documented typed rejection. SDK-only,
adapterless and software coverage have distinct evidence. Decide Windows HIP
and additional precision coverage using consumer requirements and native
qualification. Record approved capability limits and deferred rows before
beta.

Freeze the accepted public contract at 1.0.0-beta.1. Repeat the full
qualification against the release candidate and the independent downstream
callers. Keep stable publication authority-gated.

## Alternatives

The original three milestone names remain the capability gates. The versioned
sprints provide intermediate acceptance points for correctness, consumer
integration, hardware and packaging before the stable contract is adopted.

## Consequences

- Downstream packages consume one Core identity and share the published
  provider types that cross the public boundary.
- Existing open items retain their IDs and evidence. Sweep stale version and
  verification entries in the first sprint and retain actionable residuals.
- Record the exact revision, test configuration and device for each gate.
  A missing critical implementation or required hardware result keeps the
  corresponding release exit open.
