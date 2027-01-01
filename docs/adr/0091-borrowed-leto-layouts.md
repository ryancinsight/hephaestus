# ADR 0091: Share borrowed Leto layouts across accelerator and CPU callers

- Status: Proposed
- Date: 2026-12-31
- Change class: [major]

## Decision requested

For [#703](https://github.com/ryancinsight/hephaestus/issues/703), move the
public Core layout boundary to Leto 0.59.2 with Leto Ops 0.65.1 for operations.
Target Core 0.54.0 and coordinate incompatible backend releases as in
[ADR 0089](0089-published-provider-boundary.md). Keep Leto responsible for
layout validation and Hephaestus responsible for device buffers and dispatch.
Keep rank generic and borrow the original layout for the lifetime of the view.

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
| Local trial | 0.59.2 | Both pointers match |

The trial starts at `f4f49c84`. Change only the workspace Leto and Leto Ops
requirements to the proposed versions, resolve the lock and replace the
consumer's Core version with a path to that trial's Core. Only those two
packages change in the provider lock. Core passes 403 tests including
doctests with all features. Core, WGPU and Metal pass a locked all-feature
compile check on macOS. Neither check establishes physical device execution.

[Athena #287](https://github.com/ryancinsight/athena/issues/287) records
the downstream experiment and its additional resolution changes.

## Migration and acceptance

After approval, update callers that exchange layouts or window parameters
together. Compare the public API of each affected crate to its published
baseline and record the breaking migration in the release notes. Publish
Core before dependent backends and update Athena after registry verification.

The QR decomposition source in Leto Ops 0.63.2 and 0.65.1 has the same
SHA-256 digest recorded in `scripts/check_qr_provider.py`. The guard also
checks exact package versions, edges and features. Requalify these before
changing its expectations. Run the native backend gates in #703 and inspect
the broader memory and runtime provider graph separately.

Require one registry Leto package ID in the combined Athena CPU and
accelerator graph, including development dependencies. Repeat the pointer
checks with released crates in a fresh consumer without path overrides.
Reject duplicate identities, conversions or a changed buffer borrow.
