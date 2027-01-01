# Null QR timing controls (diagnostic only)

The exact #729 run 53098531254 (attempt 1, diagnostic head `7b4be42`,
production candidate `957e1e16`, owner baseline `20a9baf3`) passed all 16
Vulkan cases but failed three Metal cases: debug 256×9 wait ratio 1.086305,
release 70×35 total 1.052246, and release 255×9 total 1.079115. These use
byte-identical historical shader and geometry on the selected short-row
path. The exact failed artifact digests are retained in the run identity.
That failure stays binding; never merge this diagnostic or publish from it.

Each profile observes the exact failed 70×35, 255×9 and 256×9 workloads.
One independently acquired real device and packed factor per shape are
reused across its four modes. Three distinct actual cache cells use exactly the original
single-column source: historical, selected public path, and an independent
historical alias. The latter distinguishes distinct cached handles, not
necessarily distinct driver machine code. Both same-handle null pairs
(A/A and B/B) and distinct-handle pairs (A/alias and B/alias) are observed.
All four have the original four AB/BA/BA/AB pairs; 70×35 uses the original
64 samples per role (512 per mode), and 255×9 and 256×9 each use 16
(128 per mode). A Williams square balances all four conditions across positions and
all twelve directed adjacent mode pairs. AB/BA/BA/AB reverses each pair’s
physical execution order. Each shape has its own independently checked cache and factor evidence. Each sample requires all-element bit parity and the same
storage-pool request count. Minimum interval is unchanged at 5 ms per role.
Cold measurements are recorded separately in fixed historical/selected/alias
order; they include first pipeline use and are descriptive, not a comparison.
All three cells are acquired before the warm pairs and their identity is
checked afterward. Every raw sample identifies the actual selected route.

The original submit and wait timing boundaries are shared, and logging is
outside them. Independent raw default/release measurements on the same
hosted Vulkan and Metal lanes record the null spread; no threshold is
derived from them, and no path selection depends on runtime observations.
The original A/B qualification remains failed until genuinely resolved.
Observations can support a later engineering decision, not act as a green
release receipt. Host allocator and physical peak memory are not measured.
