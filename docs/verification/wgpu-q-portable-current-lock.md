# Current-lock row-span QR diagnostic (draft only)

This temporary stacked diagnostic targets only the owner-refreshed row-span
repair at 957e1e16cd301b31088823d0917c2c7c9b561ffe. The prior #724 and #727
failed receipts remain intact; #721's older provider graph and #722's inventory
pilot do not qualify this source. The exact baseline 20a9baf3e0a7f41852c913151daa162f55910b3c and exact
row-span revision have identical exact lock (local WGPU0.51.17 and Host0.50.9
from #728, unchanged external identities). Owner changes to batch/flush,
readback completion and pooling affect both timed paths, so this is a new
source comparison, not a retry of the failed source. Both execute their
unmodified native integration binaries, including 241/192 registered
cases with the original 60-second per-test watchdog.

The test-only overlay reuses the reviewed R9 historical shader, frozen
factor, paired harness and actual descriptor request accounting. Its
candidate role calls the selected public production path, never a forced
four-column route. The historical role always uses the original shader
and one-column geometry. Original 70×35 and 2048×129 workloads remain
four adjacent AB/BA/BA/AB pairs (64 and 1 repetitions per role). Target
wait ratio must be ≤0.90; small-shape wait and both total ratios ≤1.05.
Independent boundary pairs 255/256/257×9 and ×35 use 16 repetitions, the same four
ordered pairs and ≤1.05 wait/total gates. Each role has the same exact
packed factor. Every sample retains finite all-bit parity and original
minimum 5 ms per-role total wait per pair. Warm descriptor request count
and bytes must match in both orders, with existing minimum-request
checks; boundary shapes add the same controls. Cold requests are logged
separately and never used as warm samples. A mixed-shape production device
may retain two compiled pipelines; this is not measured by descriptor
requests. Pool stats are secondary; host allocator and physical peak
memory are not qualified.

A performance-gate failure is retained and fails the entire diagnostic;
the independent next shape and separate tests proceed to capture other
evidence rather than silently omitting it. A changed executable stops
the profile before any further run. No failed or incomplete profile is
eligible, even if later allocation and correctness tests pass.
Only the dedicated diagnostic workflow is added. No stock job, release
route, source or lock changes to the row-span production patch.
Raw diagnostic logs/artifacts are not trusted release receipts.
No rerun of #724/#727 replaces the observed historical failures. The new
baseline preserves all ten owner files and keeps the exact original paired
gates/workloads. Historical null controls are held separately, not used to
qualify any fresh A/B result.
