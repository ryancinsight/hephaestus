# hephaestus Atlas v1 release handoffs

Atlas audited [`92cc0ad2`](https://github.com/ryancinsight/hephaestus/commit/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2) on 2026-12-02. Default [`92cc0ad2`](https://github.com/ryancinsight/hephaestus/commit/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2) matched the audited gitlink. Start with **0.32.x → 0.33.x with Host separately** and choose exact package candidate numbers through the local release plan.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F01, F02, F03, F04, F06**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F08**. Qualify the five published providers and selected Host release separately. Require named native device evidence from Coeus, Apollo, Helios, Kwavers and CFDrs for their required product lanes.

## Core 0.54.0 source and registry handoff

- [x] [patch] Reproduce the [layout identity mismatch](adr/0091-borrowed-leto-layouts.md) and verify the aligned trial with the same consumer.
- [x] [patch] Check both borrows on source `54d0006e` and exercise the local provider graph on Metal.
- [ ] [major] Record the decision on ADR 0091. Verify native release evidence, the published Core and backend archives, and the Athena registry-only graph.

## Release checklist

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for core/host and WGPU/CUDA/Metal/ROCm artifact contracts.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.2.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Eunomia subnormal integer powers and scalar layout at the Rust floor (F01). |
| [v0.2.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Aequitas native dimension algebra and affine boundary conversions (F02). |
| [v0.2.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Themis topology fallback, affinity and deterministic failure behavior (F03). |
| [v0.2.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Melinoe branded disjoint partitions and the declared atomic target floor (F03). |
| [v0.2.5](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Mnemosyne alignment, ownership, reclamation and failure rollback under its real callers (F03). |
| [v0.2.6](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Hermes scaled CSR ISA dispatch with independent CPU reference and fallback (F03). |
| [v0.3.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Leto sparse storage and pivot/permutation correctness with bounded memory (F06). |
| [v0.3.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Hephaestus core/host queue, ownership and adapter contracts (F08). |
| [v0.4.0](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Select the Moirai runtime/parallel/sync and host/transport cohorts (F04/F05). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`hephaestus-compute`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus/Cargo.toml) | 0.30.0 | publish=false | `hephaestus-core` |
| [`hephaestus-conformance`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-conformance/Cargo.toml) | 0.30.0 | publish=false | `hephaestus-core` |
| [`hephaestus-core`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-core/Cargo.toml) | 0.32.0 | publish permitted by manifest | — |
| [`hephaestus-cuda`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-cuda/Cargo.toml) | 0.32.0 | publish permitted by manifest | `hephaestus-core` |
| [`hephaestus-host`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-host/Cargo.toml) | 0.30.0 | publish permitted by manifest | `hephaestus-core` |
| [`hephaestus-metal`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-metal/Cargo.toml) | 0.32.0 | publish permitted by manifest | `hephaestus-core`, `hephaestus-wgpu` |
| [`hephaestus-python`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-python/Cargo.toml) | 0.28.0 | publish=false | `hephaestus-core`, `hephaestus-cuda`, `hephaestus-wgpu` |
| [`hephaestus-rocm`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-rocm/Cargo.toml) | 0.32.0 | publish permitted by manifest | `hephaestus-core` |
| [`hephaestus-wgpu`](https://github.com/ryancinsight/hephaestus/blob/92cc0ad2b62d4fdff690cadbdfb5bd4a403cb0c2/crates/hephaestus-wgpu/Cargo.toml) | 0.32.0 | publish permitted by manifest | `hephaestus-core` |
