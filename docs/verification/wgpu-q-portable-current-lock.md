# Current-lock QR diagnostic (draft only)

This temporary stacked diagnostic targets only the portable R9 draft #723
at 3dcacf17234e3f961e41c17b4295be4080ccc2fb. It is not #721's older
provider graph, #722's prospective inventory pilot, or a release gate.
The exact baseline f4f49c847de08d46895ac9887a332dce8be64c0c and exact
portable revision use identical locked dependencies; both execute their
unmodified native integration contract binaries, including the 241/192
case inventories with the original 60-second per-test watchdog.

The separately built test-only overlay reuses the reviewed R9 historical
shader, frozen factors, pairing harness and actual descriptor request
accounting without modifying portable production shader bytes. Explicit
same-adapter comparison in both native profiles uses four adjacent
AB/BA/BA/AB pairs (64 repetitions per role for 70×35, one per role for
2048×129). The same factor is held across roles. Existing numerical
bit-parity, Gram and reconstruction assertions remain. Target wait ratio
must be at most 0.90; small-shape wait and both total ratios at most 1.05.
Actual warm descriptor requests count and bytes must match in both orders,
with independently checked minimum requests. Pool stats are secondary
observations; host allocator/physical peak memory is not qualified here.

Only the separate diagnostic workflow is added; no stock job, release
route, or source/lock/provider changes to the portable PR. Uploaded raw
diagnostic logs, hashes and actual adapters are not trusted release
receipts. Each exact role uses private build/target/artifact roots, pinned
native toolchain and real software Vulkan or Metal device. Native results
are pending; #721 evidence cannot establish performance on this lock.
