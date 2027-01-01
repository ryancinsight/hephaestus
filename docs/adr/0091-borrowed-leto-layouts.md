# ADR 0091: Share borrowed Leto layouts across accelerator and CPU callers

- Status: Proposed
- Date: 2026-12-31
- Change class: [major]

## Decision requested

Adopt one Leto package identity wherever callers exchange layouts with
Core. [#713](https://github.com/ryancinsight/hephaestus/pull/713) landed
the Core 0.54.0 source migration at `54d0006e` with Leto 0.59.2 and
Leto Ops 0.65.1. The provider decision and downstream registry checks
remain open under [#703](https://github.com/ryancinsight/hephaestus/issues/703).
Coordinate incompatible backend releases as in [ADR 0089](0089-published-provider-boundary.md).

Leto validates layouts. Hephaestus owns device buffers and dispatch.
Keep rank generic and borrow the original layout for the lifetime of the view.
Mnemosyne owns reusable host storage. Matching layout types alone cannot
establish that all callers share an allocator.

Crate identity participates in Rust type identity. A 0.58 layout and a 0.59
layout remain distinct even with identical fields. A conversion would create
a second layout and lose the original borrow. A broad version range still
permits two providers. Changing only Athena's lock cannot satisfy both
incompatible requirements.

## Consumer evidence

In a fresh binary crate, use these dependencies and the following main function.
Run `cargo generate-lockfile`, `cargo tree --locked -e normal -d` and
`cargo run --locked` for each case.

```toml
[dependencies]
hephaestus-core = { version = "=0.53.5", default-features = false }
leto = { version = "=0.59.2", default-features = false, features = ["std"] }
```

```rust
use hephaestus_core::StridedView;
use leto::Layout;

fn main() {
    let storage = [13, 21, 34, 55, 89, 144, 233];
    let layout = Layout::try_new([3, 2], [1, 3], 1).unwrap();
    let view = StridedView::new(&storage, &layout);
    assert!(std::ptr::eq(view.layout, &layout));
    assert!(std::ptr::eq(view.buffer, &storage));
}
```

The offset of element (i, j) is 1 + i + 3j. The two columns address
1 through 3 and 4 through 6 exactly once. Pointer equality tests that
the view retains both objects, including the noncontiguous row traversal.

| Core | Caller Leto | Observed result |
| --- | --- | --- |
| Registry 0.53.5 | 0.58.0 | Both pointers match |
| Registry 0.53.5 | 0.59.0 and 0.59.2 separately | E0308 at the constructor |
| Source 0.54.0 at `54d0006e` | Registry 0.59.2 | Both pointers match |
| Source 0.54.0 with local providers | Local 0.59.3 | Both pointers match |

For the first row, the [installation example](../../README.md#install-a-backend)
also checks the published WGPU dependency. For the source row, replace the
Core version in the failing case with a path to `crates/hephaestus-core`
at the indicated revision. Keep the same caller and Leto requirement.
For the final row, point both Core and the caller at the same Leto source
from the [coordinated trial](../../gap_audit.md#borrowed-layouts).

[Athena #287](https://github.com/ryancinsight/athena/issues/287) records
the downstream experiment and its additional resolution changes.

## Migration and acceptance

Move layout and window parameter callers together. Compare public APIs
against their published baselines. Publish Core before dependent backends
and update Athena after registry verification.

The QR gate in `scripts/check_qr_provider.py` checks registry identities
and versions, required dependency edges, a minimum set of Leto Ops
features and the digest of the QR decomposition source. Requalify those
requirements before changing the lock. The local trial uses different provider sources
and cannot qualify a release. Run native Vulkan and Metal gates on the
exact publishing revision as specified in [GPU release qualification](../../scripts/GPU_RELEASE.md).

Require one registry Leto package ID in the combined Athena CPU and
accelerator graph, including development dependencies. Repeat the pointer
checks with released crates in a fresh consumer without path overrides.
Reject duplicate identities, conversions or a changed buffer borrow.
