# Four-column device QR Q: portable native regression

Hephaestus #709, #713 and stacked experimental #721.

The production change in this candidate preserves the original 256-way
per-column arithmetic tree while processing four adjacent columns per
workgroup. The two first reduction levels exchange rounded values across
invocations rather than relying on a private four-term expression that
Metal may reassociate. Workgroup scratch remains 1 KiB and global buffer
allocation/submission paths remain shared with the historical shader;
only the strategy's private shader and statically bound launch geometry
differ. The tiled shader and common submission code retain the exact R9
algorithm. After the small-shape Metal regression below, the production host
selects the original one-column shader for m ≤ 256 and the four-column shader
otherwise. That row-span boundary is the original workgroup width, not a
device/profile/timing decision. Both use one fixed marker per shader and
1 KiB scratch, with one cache lookup and no new per-dispatch allocation.
A mixed-shape cold run can compile and retain two pipeline entries per device
instead of one; warm calls reuse their respective entry. Retained compiled
pipeline bytes are not inferred from unchanged buffer descriptor requests.

## Qualification on the current provider line

This refreshed candidate starts from owner master `20a9baf3e0a7f41852c913151daa162f55910b3c`
(#728, closing #725) and keeps its exact lock and all #718/#728 behavior.
The owner advanced local WGPU to 0.51.17 and Host to 0.50.9 without changing
external provider identities. Its cache, batch, readback and storage-pool
changes affect measured submission/wait paths; previous timings cannot
qualify this refreshed source. It does not
merge the separate #713 dependency migration, change the owner provider
guard, bump versions, modify release policy, or carry experimental
artifact, paired-performance or allocation instrumentation into production.

A single ignored, expressly selected test exercises historical and
production shaders through the same device, factors and submission path.
It has no file writes, external Python, timers, or uploaded artifacts.
It retains all fourteen original numerical fixture shapes (including empty,
ragged/tail, 255/256/257 and 2048×129) and adds six boundary shapes
255/256/257 × 1 and × 35. Every selected path has strict finite every-element
f32 bit parity, exact-length host Q reference, independent f64 reconstruction
and Gram checks, plus the wide zero-beta signed-zero fixture. The short
shapes additionally force the tiled shader, preserving the original
tiled witnesses rather than routing around their numerical assertions. Full Gram is
used for smaller shapes and cross-tile columns at larger shapes; the
existing owner schedule Gram also remains. The synthetic 255×9 captured
factor bytes (SHA-256
`5571a1ffd05aa7d351078426f6e3c98154ec373defa54a1eaa88a940c425a720`)
retain the previously failing Metal case, independent Q[3] reference,
and a separate Gram check on the forced tiled result. The single-column
production WGSL is exactly the historical asset, shared by the independent
test marker without a duplicate shader file, frozen at SHA-256 `5e716957710c28572fd0287e76e3cef3cf8bee9b06e5b978f817bb452f8e6893`.
No backend-specific numerical tolerance replaces the strict all-bit gate.

The existing required WGPU and Metal jobs add a separate named step that
selects the exact ignored test under both the default test compiler
profile and release profile. Real adapter acquisition is mandatory:
Mesa llvmpipe CPU Vulkan or native integrated/discrete Metal respectively.
The prior default full suites, 241/192 registered inner cases, explicit
isolated owner QR run, nextest's original 30-second warning/second-period
60-second termination, lint and docs remain unchanged. The one added
ignored unit test is additive: default-feature outer inventory has one
additional ignored entry, not an altered aggregate. An explicitly selected
local device may run the test with `HEPHAESTUS_Q_TILE_REQUIRE_LANE=selected`
but such a run does not replace the two hosted lanes. Both commands must
actually run exactly one case, with `--no-tests fail`; no missing-device
skip is permitted.

## Prior experimental R9 evidence (not qualification for this candidate)

Exact #721 source `64a6b9a05e71296a1f18de5cc536c89bce431335`
(tree `c5d78cb6944f56aaa9b1d0b126cad6f5c045d38c`) passed native job
53081155160, Vulkan job 164370957756 and Metal job 164370957939.
Its provider graph was the #713 Leto0.59.2/Ops0.65.1 cohort, not this
candidate's current master registry graph.

| Native lane | Prior/candidate inner aggregate (s) | Exact parity test default/release (s) |
| --- | --- | --- |
| Vulkan | 32.141 / 21.756 (241) | 14.96 / 6.96 |
| Metal default | 36.173 / 30.346 (241) | 10.10 / 1.62 |
| Metal no-default | 26.929 / 21.978 (192) | not applicable |

The prior controlled adjacent pairs for 2048×129 gave median Q wait/readback
candidate/baseline ratios 0.594/0.588 (Vulkan default/release) and
0.369/0.375 (Metal default/release). Warm WGPU create-buffer requests
and descriptor bytes were unchanged: 3/29,680 for 70×35 and 3/17,835,016
for 2048×129. These are request observations, not physical peak memory
or full host allocator accounting. At 70×35 the Metal ratios 1.022 and
1.033 remained inside the predeclared 1.05 threshold; Vulkan 0.764 and
0.708. No prior timing is represented as a measurement for current master.

## Exact current-lock regression, #724 (not a passing qualification)

The first current-lock experiment at overlay 96a34bb83c60eab269bf83935306762f012fe839
(run 53087995554) passed Vulkan, but the Metal default-profile 70×35 wait
ratio was 1.1103 and total ratio 1.0675, exceeding the existing 1.05 bounds.
All four small-pair wait ratios exceeded 1.0; no 2048×129 default-profile
pair or default allocation run followed the failed test. Metal release
70×35 passed (wait 1.0251, total 1.0085) and 2048×129 passed (0.3561,
0.3649). This is a real unresolved performance failure, not a numerical
failure or a reason to relax the checks. The new deterministic row-span
selection retains the original shorter reduction for small matrices;
actual paired current-lock native requalification is still required.

## Row-span repair on the earlier owner graph, #727 (held)

The next current-lock experiment (run 53091582379) at overlay
cd0cdbff7f3bc63a2154c1bd67c97f8a34f99544 used the original one-column
shader for rows ≤256. On that prior graph, all numerical and warm
descriptor checks passed, but Vulkan default 70×35 wait/total ratios
1.0614/1.0629 exceeded 1.05. Metal release 70×35 likewise exceeded the
unchanged gate (1.0550/1.0530), and some short boundary 255×9 and 256×9
ratios also failed. This does not establish a causal explanation for
runtime variation of the identical-source short route. The failed
receipts remain binding historical evidence; #728 genuinely changes
underlying timing paths and mandates a fresh same-owner-graph comparison,
not a rerun or claim of qualified publication. The unchanged paired
repetitions and limits, including all six boundary shapes, remain required.

Before any merge or release: review the exact source and new case inventory,
run both actual native jobs on the exact candidate including the old full
aggregates and both portable selections, then repeat the separately
reviewed historical/candidate paired measurement on this exact locked
provider line using an isolated, read-only qualification arrangement,
without turning the draft benchmark or evidence machinery into production
code. Preserve the present publication cutoff hold; no release is qualified
by previous PR logs, diagnostic results or this source-only change.
