# Changelog

## hephaestus-ir 0.2.2 — Unreleased

### Changed

- Reuse Mnemosyne storage for control frames beyond sixteen levels during SPIR-V emission (#733).

## hephaestus-ir 0.2.1 — Unreleased

### Fixed

- [patch] Route the thirteen reusable SPIR-V scratch tables through
  Mnemosyne Arena. Check the portable ID bound before allocating verifier
  scratch and reject bounds above 4,194,303 (#732).

## [0.52.0] - 2027-01-01

`hephaestus-core` 0.54.0, `hephaestus-ir` 0.2.0, `hephaestus-host` 0.51.0,
`hephaestus-cuda`, `hephaestus-rocm`, `hephaestus-wgpu` and `hephaestus-metal` 0.52.0.

### Breaking

- [major] Move Leto layout and operation identities together to registry
  Leto 0.59.2 and Leto Ops 0.65.1. Public layouts, decompositions and Core
  role traits are distinct across the prior incompatible provider lines.
  Retain the shared Leto Q optimization from #718. Broader
  Moirai/Mnemosyne migration remains #703.

### Qualification

- Overlap independent host Q reconstruction with submitted work. Tile the
  scalar GEMM references with unchanged reduction order and precision.
- Require matching first-attempt Vulkan and Metal evidence for the exact
  publishing revision (#709). Keep unrelated release cohorts independent.
  See [GPU release qualification](scripts/GPU_RELEASE.md).

## [0.51.16] - 2026-12-31

`hephaestus-ir` 0.1.10, `hephaestus-wgpu` 0.51.16, `hephaestus-metal` 0.51.16.

### Changed

- [patch] ir (`fusion.rs`, #714): stack-first inline storage (`INLINE_DAG_CAP = 64`) for `FusedExprGraph::with_live_nodes`, `required_inputs_and_params`, `fingerprint`, and `emit_dag`, eliminating heap allocations for DAGs with `<= 64` nodes (spilling cleanly to `Vec` beyond `64`; verified with `spirv-val` and live GPU).
- [patch] wgpu (`application/ir_dispatch.rs`, `application/adaptive_ir.rs`, `application/vector/kernels.rs`, `tests/contracts.rs`, #714, addresses #709, #710): extract `WgpuIrPipeline::validate_and_create_bind_group` and add `dispatch_batched_retaining` for safe pooled uniform lifetime inside `BatchGuard`; cache `DeviceProfile` on `WgpuAdaptiveIrExecutor` keyed by `Weak<WgpuIrPipelineCache>` (`n=65537` fused single-pass dropped `220 µs -> 161 µs`, `2.57×` vs `413 µs` unfused 3-pass, `max_vs_cpu=1.570e-6`), deduplicate elementwise/map-reduce paths via monomorphized helpers, add `execute_fused_graph_map_reduce` and `execute_fused_elementwise_batched` (`n=65537` batched 3-stage distinct uniforms `226 µs` vs `2107 µs` sync, `9.32×`, `max_err_vs_cpu=1.045e-6`, `0.000e0` vs sync); collapse `vector/kernels.rs` IR and fallback generators via `VectorIrOp` and `binary_vector_source<T, const SCALE_SOURCE: bool>`; add bounded per-case timing diagnostics to `contracts.rs` (Apple Metal profile identified `qr_accumulated_q_matches_host_reference` at `17.58 s / 24.85 s`, `70.7%`).

## [0.51.14] - 2026-12-31

`hephaestus-ir` 0.1.9, `hephaestus-wgpu` 0.51.14, `hephaestus-metal` 0.51.14.

### Fixed

- [patch] ir (`fusion.rs`, `lib.rs`, #707): use exact IEEE `±inf` identities for floating-point `ReduceOp::Max`/`ReduceOp::Min` (`f32`, `f64`, and `f16` cast of `±inf`) instead of finite `±MIN`/`±MAX` (`±65504`), verified across `spirv-val`, `ptxas`, `dxc.exe`, and Apple `Metal.framework`; clamp `emit_gelu_tanh` argument to `[-15.0, 15.0]` before `tanh` to prevent `x^3` overflow to `NaN` on fast-math drivers; eliminate unreachable dead DAG nodes in `FusedExprGraph::emit_dag` and canonicalize `FusedExprGraph::fingerprint` over dense live-only node IDs; add `FusedExprGraph::strict_ieee()` preserving unfused rounding and `-0.0` sign bits; validate `required_inputs`/`required_params` in all four `synthesize_fused_*` entry points.
- [patch] wgpu (`application/adaptive_ir.rs`, `tests/adaptive_ir_fusion.rs`, #707): validate `params_extra.len()` is a multiple of scalar byte size and mirror `ComputeBuilder::uniform_buffer` std140/WGSL alignment (`f64` at offset `8`, `f16` stepping by `4`) in `WgpuAdaptiveIrExecutor::upload_params<T>`; replace the constant-input benchmark test with non-uniform mixed-sign `n = 65_537` parity checks (`220 µs` fused vs `384 µs` unfused 3-pass, `1.75×` speedup, `max_vs_unfused = 1.907e-6`, `max_vs_cpu = 1.570e-6`, output range `15.276`), plus live GPU coverage across every tuner candidate, non-power-of-two tails `[1..4099]`, all-negative and `±inf` reductions, `gelu_tanh(±1e20)`, `dispatch_batched`, `WgpuVectorOps::<f32>`, and error rejections.

## [0.51.13] - 2026-12-31

`hephaestus-ir` 0.1.8, `hephaestus-wgpu` 0.51.13, `hephaestus-metal` 0.51.13.

### Fixed

- [patch] wgpu (`infrastructure/device/cache.rs`, `application/pipeline.rs`, `application/fusion/dispatch.rs`, #704): bound `WgpuDevice::fusion_pipeline_cache` with FIFO eviction (`DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY = 256`, additive `FusionPipelineCacheStats`, `fusion_pipeline_cache_stats`, `clear_fusion_pipeline_cache`), invoke the WGSL `source` closure only on cache miss in `try_cached_fusion_pipeline`, replace per-dispatch `Vec` allocations with `SmallVec`, and remove redundant expression string cloning.

### Added

- [patch] ir (`adaptive.rs`, `fusion.rs`, #705): add **Themis**/**Mnemosyne**/**Moirai**-driven adaptive kernel specialization (`FusionPolicy`, `KernelShapeHint`, `KernelSpecialization`, `AdaptiveKernelPlanner`, lock-sharded bounded `AdaptiveKernelTuner` with EWMA throughput, failure cooldown, and `DispatchTelemetry` forwarding) plus zero-sized monomorphized `IrExpr<T>` combinators and packed 8-byte `mnemosyne-arena::AlignedVec<u64>` `FusedExprGraph<T>` (hash-consing CSE, algebraic identity folding, automatic `Add(Mul(a, b), c) -> Fma` contraction) synthesizing single-pass coalesced-unrolled elementwise and shared-memory map-reduce kernels across SPIR-V 1.3, WGSL, MSL 2.3, HLSL SM 6.0, and PTX 7.8.
- [patch] wgpu (`application/adaptive_ir.rs`, `application/ir_dispatch.rs`, `application/vector/kernels.rs`, #705): add `WgpuIrPipeline::dispatch_batched` and `WgpuAdaptiveIrExecutor` (pooled uniform uploads, `(kernel_sig, tuning_hash)` cache, real `DeviceLimits` clamping, and closed-loop telemetry feedback; release Apple Metal measurement: `231 µs` single-pass fused vs `477 µs` unfused 3-pass — `2.06×` speedup with `0` vs `2` intermediate GPU buffers), and migrate internal `WgpuVectorOps` (`Scale`, `Axpy`, `Xpay`) for `f32` onto `hephaestus-ir`.

## [0.51.10] - 2026-12-30

`hephaestus-core` 0.53.4, `hephaestus-ir` 0.1.5, `hephaestus-wgpu` 0.51.10, `hephaestus-metal` 0.51.10, `hephaestus-host` 0.50.5, `hephaestus-cuda` 0.51.5, `hephaestus-rocm` 0.51.5.

### Fixed

- [patch] core (`domain/routing.rs`, #693): preserve valid prefix/interior pipeline segments during `HeterogeneousRouter::route_linear_viterbi` backtracking when an intermediate or final stage has zero eligible devices, matching `route_dag`.
- [patch] ir (`targets/hlsl.rs`, `validate.rs`, #694): wrap HLSL `packoffset` byte offsets cleanly across 16-byte register boundaries for overflowing `f16` vector uniform fields (fixing potential `comp + 1` index panic) and reject uniform fields extending past `byte_size`.
- [patch] wgpu (`application/shader_validation.rs`, #695): fix `Dx12HlslTarget<MAJOR, MINOR>::TARGET_ID` collisions across adjacent shader-model majors by packing `((MAJOR & 0x0F) << 4) | (MINOR & 0x0F)`.

### Changed

- [patch] core (`domain/routing.rs`, #693): add `RouteCacheKey::compute_with_pressures` (zero-allocation streaming key hashing) and `RouteDecisionCache::get_shared` with `AtomicU64` hit/miss counters so `route_pipeline_cached` takes a read lock on cache hits; flatten Viterbi DP tables and CSR candidate arrays and remove the per-call candidate `Vec` in `route_stage`.
- [patch] ir (`cache.rs`, `arena.rs`, `targets/{spirv,hlsl,ptx}.rs`, `validate.rs`, #694): remove the outer `RwLock` from `CompiledKernelCache` and replace full-table wipes with bounded FIFO eviction via `ConcurrentHashMap::remove`; reuse `EmitWorkspace` scratch buffers across SPIR-V emission and structural verification; eliminate per-symbol `Vec` allocations in `encode_op_str` and per-field `String` allocations in `hlsl::write_packoffset`; add inline stack frames for PTX/SPIR-V/validator control flow and packed `u8` value flags for kernels with `<= 256` SSA values.
- [patch] wgpu (`application/ir_dispatch.rs`, `application/shader_validation.rs`, #695): add bounded device-scoped `WgpuIrPipelineCache` on `WgpuDevice` with cheaply cloneable `Arc`-backed `WgpuIrPipeline`, reusable `layout_entries` scratch in `WgpuIrCompiler`, and safe zero-alloc stack bind-group entries in `dispatch_sync` for `<= 16` bindings; bound `ShaderValidationCache` with FIFO eviction (`DEFAULT_SHADER_VALIDATION_CACHE_CAPACITY`, additive `with_capacity` and `clear`).

## [0.1.4] - 2026-12-30

`hephaestus-ir` 0.1.4, `hephaestus-wgpu` 0.51.9, `hephaestus-metal` 0.51.9.

### Fixed

- [patch] ir (`targets/spirv.rs`): emit `OpLoopMerge` immediately before `OpBranchConditional` in `Inst::ForRange` (SPIR-V 1.3 §2.11.1), caught by Khronos `spirv-val --target-env vulkan1.1`.
- [patch] ir (`targets/hlsl.rs`): pack `f16` vector uniform fields whose `packoffset` component index + lane count exceeds 4 (e.g. `float16_t3` at `c0.z`) into 32-bit `uint` slots unpacked bit-exactly via `asfloat16((uint16_t)...)`, fixing the error caught by Microsoft Windows SDK `dxc.exe` (`cs_6_2 -enable-16bit-types`).

### Added

- [patch] ir, ci: add real vendor-compiler verification tests (`emitted_spirv_passes_khronos_spirv_val`, `emitted_ptx_assembles_with_nvidia_ptxas`, `emitted_hlsl_compiles_with_microsoft_dxc`) and wire `spirv-tools` (`ubuntu-24.04`), Windows SDK `dxc.exe` (`windows-latest`), and `ptxas` (`nvidia/cuda:13.2.1-devel-ubuntu24.04`) into GitHub Actions CI.

## [0.51.7] - 2026-12-30

`hephaestus-ir` 0.1.2, `hephaestus-wgpu` 0.51.7, `hephaestus-metal` 0.51.7.

### Fixed

- [patch] ir (`targets/ptx`): eliminate illegal dual-immediate `setp.ne.u32 %p, {imm}, 0;` in both `Bool` local-variable zero-initialization and `Inst::ConstBool` by loading the immediate into `%u_tmp0` before `setp.ne.u32`.
- [patch] ir (`targets/wgsl`, `targets/msl`): emit explicit `@align(4)` (WGSL) and `alignas(4)` (MSL) on sub-4-byte (`f16`/`half`) uniform struct fields so WGSL and MSL uniform offsets match `ComputeBuilder::uniform_buffer`, SPIR-V `OpMemberDecorate Offset`, and HLSL `packoffset` byte-for-byte; verified via independent `naga` WGSL/SPIR-V struct offset inspection and live Apple Metal 2.3 `static_assert(__builtin_offsetof(...))`.
- [patch] ir (`targets/msl`): explicitly reject `ScalarType::Bf16` (`uses_bf16()`) in `MslTarget` (`msl-2.3`) instead of emitting `bfloat` (which requires Metal 3.1).

## [0.51.6] - 2026-12-30

`hephaestus-ir` 0.1.1, `hephaestus-wgpu` 0.51.6, `hephaestus-metal` 0.51.6.

### Fixed

- [patch] ir (`validate`): enforce lexical SSA scope dominance across `If`/`Else`/`ForRange`/`Loop` blocks; reject non-host-shareable `bool` in storage/uniform/shared declarations, ordering comparisons on `bool`, `Bitcast` involving `bool`, empty uniform structs, duplicate binding/shared/field identifiers, reserved codegen symbol collisions (`_StorageElem*`, `_UniformBlock*`, etc.), and `BreakIf` nested inside `ForRange` inside `Loop`; fix `LoadUniform` `dst` bit truncation in `IrModuleHash`.
- [patch] ir (`targets/spirv`): emit `OpConstantNull` initializers on all Function-scoped `OpVariable` locals for deterministic zero-initialization, emit `OpLogicalEqual`/`OpLogicalNotEqual` for `bool` equality, splat scalar `bool` conditions into `vecN<bool>` for vector `OpSelect` (SPIR-V 1.3 §3.32.16), emit `OpSelectionMerge` before `BreakIf` conditional branch (SPIR-V 1.3 §2.11.1), pass through same-type `Bitcast`, and track nested dead control-flow depth after `Return` so `cf_stack` never desynchronizes.
- [patch] ir (`targets/wgsl`, `msl`, `hlsl`): deterministically zero-initialize all `VarId` locals across WGSL (`= T()`), MSL (`= T(0)`), and HLSL (`= (T)0`); wrap HLSL `Vec3` storage buffers in 4-lane-padded `_StorageElem` structs to match SPIR-V/WGSL/MSL strides (16B/8B/32B); emit HLSL `cbuffer` with explicit `packoffset(cN[.y|z|w])` and scoped `_UniformBlock{i}_{field}` symbols to match std140/WGSL/SPIR-V offsets for mixed scalar/vector uniforms; use `alignas(align) packed_<T>3` for MSL `Vec3` uniform fields so trailing scalar offsets match; cast `i32` shift counts to `u32`/`vecN<u32>` in WGSL (`Shl`/`Shr`), emit `(-2147483647i - 1i)` / `(-2147483647 - 1)` for `i32::MIN`, reject unsupported `f64` cleanly in WGSL instead of emitting invalid `enable f64;`, emit `asdouble` for non-finite `f64` constants in HLSL, and reject unsupported `f64` transcendentals in HLSL SM 6.0.
- [patch] ir (`targets/ptx`): deterministically zero-initialize all `VarId` local registers (`setp.ne.u32`/`mov.*`), kernel-scope `.shared` symbols as `smem$<entry>$<name>` to prevent PTX keyword and multi-kernel link collisions, and fix 7 PTX 7.8 ISA violations — signed `i32` storage/shared indexing (`mul.wide.s32` + `mov.b64`), float `BinaryOp::Rem` (`fmod` via `div.rn`/`cvt.rzi`/`neg`/`fma.rn`), `i32` shift count `.u32` register coercion, predicate `Select` via boolean logic (no `selp.pred`), predicate `Compare` via `xor.pred`/`not.pred` (no `setp.*.pred`), unordered float `Ne` (`setp.neu`), exact widening `cvt.f64.f32` (no `.rn`), `f64` `Fract` scratch register (`%d_tmp0`), and explicit `UnsupportedByTarget` for `f64` transcendentals.
- [patch] ir (`ir`, `tests`): add `ComputeBuilder::select_raw` for untyped/vector select and add live Apple Metal 2.3 (`Metal.framework`) compilation fallback when offline `xcrun metal` CLI is unavailable.
- [patch] wgpu (`ir_dispatch`): add independent `naga` SPIR-V/WGSL validation and live GPU execution regression tests for deterministic `VarId` zero-initialization, mixed scalar/vector uniforms, `i32::MIN`, signed shifts, `bool` equality, `f32` remainder, vector `Select`, `BreakIf` inside `If` inside `Loop`, and dead nested `If` with `Else`.

## [0.51.5] - 2026-12-30

`hephaestus-ir` 0.1.0, `hephaestus-wgpu` 0.51.5, `hephaestus-metal` 0.51.5.

### Added

- [minor] ir (`hephaestus-ir` 0.1.0): add compute-only, zero-`naga`, zero-GPU-driver typed SSA IR backed by `mnemosyne-arena` 64-byte-aligned `AlignedVec` symbol tables and reusable `EmitWorkspace` scratch buffers, with `TypedValue<T>` zero-cost handles (`size_of == 4`), single-pass `O(N)` validator + 128-bit streaming content hash (`IrModuleHash`), `moirai_sync`-backed bounded `CompiledKernelCache`, and zero-sized `KernelDialect` + `DialectScalar` targets emitting direct binary SPIR-V 1.3 (`SpirvTarget` with structural binary verifier), WGSL (`WgslIrTarget`), Apple Metal MSL 2.3 (`MslTarget`), DX12 HLSL SM 6.0 (`HlslTarget`), and NVIDIA PTX 7.8 (`PtxTarget`), plus reusable compute kernel builders (`build_saxpy_f32_kernel`, `build_unary_map_f32_kernel`, `build_workgroup_reduce_sum_f32_kernel`, `build_box_filter_2d_f32_kernel`).
- [patch] wgpu (`ir_dispatch`): integrate `hephaestus-ir` (`WgpuIrCompiler`, `WgpuIrPipeline`, `pub use hephaestus_ir as ir`) to lower and dispatch typed IR compute pipelines directly on `WgpuDevice` with `CompiledKernelCache` reuse; cross-validate direct SPIR-V 1.3 binaries through `naga::front::spv` + `naga::valid::Validator` and live GPU execution of SAXPY, tiled shared-memory reduction, and 2-D box filter kernels.
- [patch] facade (`hephaestus-compute`): add opt-in `ir` feature re-exporting `hephaestus_ir as ir` (forwarded by `wgpu`).

## [0.53.2] - 2026-12-30

`hephaestus-core` 0.53.2, `hephaestus-host` 0.50.2, `hephaestus-wgpu` 0.51.4, `hephaestus-cuda` 0.51.2, `hephaestus-rocm` 0.51.2, `hephaestus-metal` 0.51.4.

### Added

- [patch] core (`routing`): add heterogeneous multi-accelerator pipeline routing across all 11 `DeviceKind`s (`DiscreteGpu`, `IntegratedGpu`, `VirtualGpu`, `SoftwareGpu`, `Npu`, `Tpu`, `Fpga`, `Dsp`, `Asic`, `Cpu`, `Other`) and all 6 `ExecutionModel`s (`DeviceKindSet`, `ExecutionModelSet`, `RouteConstraints`, ZST `RoutingPolicy` with `ThroughputPolicy`, `LowLatencyPolicy`, `LowPowerPolicy`, `LocalityFirstPolicy`, `StageSpec`, `StageAssignment`, `PipelineRoutePlan`, `AcceleratorRouteRegistry`, `RouteCacheKey`, `RouteCacheStats`, `RouteDecisionCache`, and `HeterogeneousRouter` with Viterbi linear DP, DAG aggregation, memory-pressure shedding, telemetry epoch invalidation, and bounded decision caching).
- [patch] core (`accelerator_profile`): handle `AcceleratorTopology::Custom` compute units in `DeviceProfile::relative_compute_weight` (scaling `Asic` ×256, `Fpga` ×128, `Dsp` ×32), emit `InterconnectKind::DirectPeer` for same-vendor TPU/ASIC mesh fabrics in `TransferPlan::between`, and add `TransferPlan::between_with_peer_link` for explicit NVLink/xGMI/ICI/CXL peer links.
- [patch] core (`regulation`): add `AdaptiveDispatchRegulator::effective_weight_multiplier` so `HeterogeneousRouter` shares live EWMA throughput and failure-cooldown state without duplication.
- [patch] wgpu: add `WgpuDevice::enumerate_device_profiles`, add ZST `MoiraiDispatchExecutor` (`impl DispatchExecutor`) over `moirai_executor::global()`, and re-export all Stage 2 routing types directly at crate root.
- [patch] facade (`hephaestus-compute`): forward opt-in `wgpu-dx12` and `shader-validation` features.

## [0.51.3] - 2026-12-30

`hephaestus-wgpu` 0.51.3, `hephaestus-metal` 0.51.3.

### Added

- [patch] wgpu (`shader_validation`): add zero-copy, workspace-reusing, `moirai`-cached WGSL validation and cross-target lowering SSOT (`ShaderValidationWorkspace`, `ShaderValidationCache`, `ShaderCapabilities`, `validate_batch`, ZST targets `WgslTarget`, plus feature-gated `VulkanSpirvTarget`, `Dx12HlslTarget<MAJOR, MINOR>`, `MetalMslTarget`, and `PortableComputeTargets`).
- [patch] wgpu: add opt-in `dx12 = ["wgpu/dx12"]` and `shader-validation = ["dep:naga"]` features (off by default; zero change to default builds) to support Windows DX12 iGPU/WARP routing and eliminate direct `naga` dependencies in downstream Atlas crates.

### Changed

- [patch] wgpu: deduplicate the 4 internal test-only WGSL validators (`moe_quant_seam/shaders.rs`, `q4_seam.rs`, `linalg/map_reduction/shader.rs`, `llm_seam.rs`) onto `shader_validation::ShaderValidationWorkspace`.

## [0.51.1] - 2026-12-29

`hephaestus-wgpu` 0.51.1, `hephaestus-metal` 0.51.1.

### Performance

- [patch] wgpu, metal (`q4_seam.rs`): switch `Q4Group64` quantized weights (`q_weights`, `gate_q`, `up_q`) from 32-weight `array<vec4<u32>>` chunks to 16-weight `array<vec2<u32>>` chunks (`k_chunks = k >> 4`, `sb` index `chunk >> 2`) to cut inner-loop live ranges under multi-row tiling (`m_tile = 4`) and eliminate Metal register spilling. Binary layout is unchanged.
- [patch] wgpu, metal (`q4_seam.rs`): switch `eunomia::F16` activation loads across all four quantized matmul/SwiGLU shaders (`Q4` and `Q8`) from `array<vec4<u32>>` + `unpack2x16float` to native `array<vec4<f16>>` + exact `vec4<f32>` widening while keeping all dot products, sums, and accumulators in `f32`.
- Measured on Apple M4 Max (40-core GPU) with dense `Qwen/Qwen3-0.6B` (exact token-for-token output match vs `0.51.0`): `Q4 B=8` `1,057.45 -> 2,220.87 agg tok/s` (`2.10x`), `Q4-Q8 B=8` `1,506.10 -> 2,116.90` (`+40.6%`), `Q8 B=8` `1,875.74 -> 2,131.39` (`+13.6%`), `Q4 B=1` `424.02 -> 447.05 tok/s` (`+5.4%`).

### Changed

- [patch] wgpu (`q4_seam.rs`): deduplicate `q8_a_load_pair_snippet` into `a_load_snippet`, update module docs to mention `Q8Group64`, and expand `q4_q8_active_row_shaders_validate_under_naga` to cover all 8 `(shader, dtype)` combinations.

## [0.52.0] - 2026-12-28

`hephaestus-core` 0.52.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.50.0, `hephaestus-host` 0.49.0.

### Added

- [minor] core, host, wgpu, metal: `FlashAttentionDecodeOps::{flash_decode_multi_query_bidirectional_into, flash_decode_multi_query_head_masked_bidirectional_into}` for semi-autoregressive / block-diffusion multi-query intra-block bidirectional attention (`1 <= seq_q <= 8`, every query `qi in 0..seq_q` attends over `0..kv_len` including committed causal prefix + full active block, honoring sliding windows, sinks, and SparseMoH zero-weight early exit).
  - Reuses `_pad1` inside `FlashDecodeMultiQueryMeta` (stays 48 bytes) and extends `MohFlashDecodeMeta` `64 -> 80` bytes with `bidirectional_block: u32` across both subgroup vec4 and scalar WGSL shaders.
  - `hephaestus-cuda` and `hephaestus-rocm` cleanly inherit default `HephaestusError::Unsupported`.

## [0.51.0] - 2026-12-27

`hephaestus-core` 0.51.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.49.0, `hephaestus-host` 0.48.0.

### Added

- [minor] core, host, wgpu, metal: `SparseDepthLoopOps::{init_mol_state_into, scatter_add_weighted_scaled_rows_into}` and `RotaryEmbeddingOps::q_norm_rope_into` (in-place `QNormRopeInPlace` and out-of-place `MohRouterWeights` layouts) with strict fixed-32 subgroup specialization and aliasing/capability guards.
- [minor] wgpu: `CanonicalLayoutKind::{DynRw5, DynRwRo3}` and `DynamicLayoutKind::{InitMolState, QNormRopeInPlace}` bind-group layouts (`<= 8` storage buffers across all active-row ops).

### Performance

- [patch] wgpu: eliminate `prepare_indirect_grid` / `submit_indirect_pass_or_batch_retained` compute-pass splits across all active-row ops (single continuous Metal compute pass with uniform in-kernel `m_eff = min(active_count[0], params.m)` early exit), retaining `m_tile = 4` for active-row Q4/Q8 matmul & SwiGLU.
- [patch] wgpu: upgrade `mol_halt_step_shader` and `mod_route_tokens_shader` to `@workgroup_size(256)` with parallel workgroup reductions and statically uniform barriers.
- [patch] wgpu: upgrade `matmul_head_masked_shader` to `m_tile = 4, n_per_sg = 2, wg_y_threads = 4` (`8 cols/WG`) with tile-level zero-weight skipping, and add expert-grouped dynamic-skip MoE kernels (`2 <= m <= 8, num_experts <= 32, m * top_k <= 64`) reading each active expert once per 4 matched `(row, k_slot)` pairs and skipping unused experts (`0` DRAM reads). Measured `133.98 us/layer` at `B=8` (Q4 4D sparse active-row benchmark) and `1,714.4 tok/s` dense 28L Q4 at `M=8` on Apple M4 Max.

### Fixed

- [patch] host: fix `quant_matmul_head_masked_active_rows_into` (`mask_output_heads = false`) double-multiplying activations by `head_weights`, matching `sparse_routing_ops::matmul_head_masked_host` and GPU shaders.
- [patch] wgpu: add `zero_active_rows_shader` for `top_k == 0 && !accumulate` with `active_count` so sentinel rows `n_act..max_rows` stay untouched and 1-element dummy buffers remain valid; add `out` vs `active_count`/input aliasing checks and grid/storage-limit guards across all active-row dispatchers.
- [patch] wgpu: guard `dispatch_qk_norm_rope_kv_write` and `dispatch_q_norm_rope` subgroup specialization with `device.has_fixed_32_subgroups()`.

## Unreleased

### Added

- [minor] core: `C_FAMILY_RAY_INTEGRAL_SOURCE`, the ray-integral kernel that the CUDA and ROCm crates each carried a copy of, and `FieldGeometry::far_corner`, the position of the last node.

### Fixed

- [patch] core: `validate_csr` rejects a `row_ptr` whose interior entry passes the nonzero count and later decreases, such as `[0, 5, 2]` for two values. It panicked on an out-of-range slice (#608).
- [patch] host: `HostDevice` allocations and uploads return `HephaestusError::AllocationFailed` when the size is impossible or the allocator refuses it. `alloc_zeroed` panicked with `capacity overflow` (#597), and still takes its pages from the system already zeroed (#597).
- [patch] python: `Array.reshape` raises `ValueError` for a shape whose element count passes `usize::MAX`. A release build wrapped the product and accepted shapes such as `[2**63 + 1, 16]` for 16 elements (#621).
- [patch] host, wgpu, metal, cuda, rocm: `ray_line_integrals_into` integrates a ray along a face, edge or corner of the node box in full. The slab test formed `0 * inf` there and returned 0, while a ray 1e-6 inside returned the whole chord. A ray parallel to an axis is now decided by its coordinate, which forms no infinity or NaN; WGSL defines neither. The kernels take the far corner from the host, because a device compiler may fuse its product and sum and move the face one ULP inward (#605).
- [patch] host, wgpu, metal, cuda, rocm: a ray midpoint that rounds just outside the node range is clamped to it instead of contributing 0.
- [patch] wgpu, metal: `ErfOp` keeps its relative accuracy near zero. The rendering cancelled there: 1.7% off at 1e-5 and exactly 0 at 1e-7. Below 0.5 it is now an odd polynomial within 1.7e-7; from 0.5 up its values are unchanged. The WGSL spelling reports `SUPPORTS_F64 = false`, since both arms are f32-graded (#604).
- [patch] wgpu, metal, cuda, rocm: `J0Op` and `J1Op` use the right Hankel coefficients for arguments of 8 and above. Nine were wrong, eight of them by a factor of 10 or 100, for errors up to 7e-6 and a jump at 8. In binary64 the arm is now within 4e-11 (#603).

## [0.49.0] - 2026-12-26

`hephaestus-core` 0.49.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.47.0, `hephaestus-host` 0.46.0.

### Added

- [minor] Add `SparseRouterOps` (`SparseRouterScoreKind`, `SparseRouterConfig`, `MohHeadExpandConfig`, `HeadMaskedFlashDecodeConfig`, `sparse_router_topk_into`, `moh_router_weights_into`) with fused GPU top-K gating, clamped `tanh` softcap, deterministic lower-index tie-breaking, and MoH head-weight expansion across `hephaestus-core`, `hephaestus-host`, `hephaestus-wgpu`, and `hephaestus-metal`.
- [minor] Add zero-KV-bandwidth head-masked SparseMoH Flash-Decoding (`FlashAttentionDecodeOps::{flash_decode_head_masked_into, flash_decode_multi_query_head_masked_into}`) with optional head-tiered `routed_window_size` / `routed_sink_tokens` and Split-K merge reuse (`o_total * hw` scaling in stage 1).
- [minor] Add indexed quantized sparse MoE and head-masked quantized matmul methods (`QuantizedMatmulOps::{q4,q8}_moe_gate_up_swiglu_indexed_into`, `{q4,q8}_moe_down_reduce_indexed_into`, `{q4,q8}_matmul_head_masked_into`) with `DynRo4Rw`, `DynRo4Rw2`, and `DynRo6Rw` `BindGroupCache` canonical layouts.

## [0.48.0] - 2026-12-25

`hephaestus-core` 0.48.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.46.0, `hephaestus-host` 0.45.0.

### Added

- [minor] Add `Q8Group64` affine 8-bit group-64 quantized GEMV and fused Gate+Up SwiGLU (`Q8_GROUP_SIZE = 64`, `Q8_WEIGHTS_PER_U32 = 4`, `Q8Group64Packed`, `quantize_q8_group64_f32`, `quantize_q8_group64_f16`, `dequantize_q8_group64_f32`, `validate_q8_matmul_shapes`, `validate_q8_gate_up_swiglu_shapes`, defaulted `QuantizedMatmulOps::{q8_matmul_into, q8_gate_up_swiglu_into}`) across `hephaestus-core`, `hephaestus-host`, `hephaestus-wgpu`, and `hephaestus-metal` (`8.50` bpw, `256×` lower quantization variance than Q4, `426.9 tok/s` `M=1` / `1,258.7 tok/s` `M=4` / `1,832.7 tok/s` `M=8` with `270.4 GB/s` effective bandwidth on Apple M4 Max 28L 0.6B benchmark).
- [minor] Expose `WgpuDevice::evict_bind_group_cache_buffers` and `MetalDevice::evict_bind_group_cache_buffers` for selective zero-leak bind-group cache eviction on persistent non-pooled GPU workspaces.

### Fixed

- [patch] Add explicit `max_storage_buffers_per_shader_stage` capability guards (`>= 5`/`6`/`8`) in `dispatch_rms_norm_residual`, `dispatch_q4_gate_up_swiglu`, `dispatch_q8_gate_up_swiglu`, and `dispatch_qk_norm_rope_kv_write` so downlevel adapters return `HephaestusError::Unsupported` cleanly instead of failing WGPU validation.

## [0.47.0] - 2026-12-25

`hephaestus-core` 0.47.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.45.0, `hephaestus-host` 0.44.0.

### Added

- [minor] Add `QuantizedMatmulOps` (`q4_matmul_into`, `q4_gate_up_swiglu_into`), `Q4Group64` affine 4-bit group-64 quantization/dequantization (`quantize_q4_group64_f32`, `dequantize_q4_group64_f32`, `Q4_GROUP_SIZE = 64`), and shape validators across `hephaestus-core`, `hephaestus-host`, `hephaestus-wgpu`, and `hephaestus-metal`.
- [minor] Add fused LLM decode primitives `RmsNormOps::rms_norm_residual_into`, `RotaryEmbeddingOps::qk_norm_rope_kv_write_into` (`QkNormRopeKvWriteConfig`), and `FlashAttentionDecodeOps::flash_decode_multi_query_into` (causal multi-query decode for `1 <= seq_q <= 8` with optional sliding-window + sink) across `hephaestus-core`, `hephaestus-host`, `hephaestus-wgpu`, and `hephaestus-metal`.

### Performance

- [patch] Add zero-smem fixed-32-subgroup multi-column branchless `Q4Group64` GEMV/SwiGLU kernels (`n_per_sg = 2`, `m_tile in {1, 4}`), 8-simdgroup `vec4` `flash_decode` and per-query causal `flash_decode_multi_query` kernels, and selective per-buffer `BindGroupCache` eviction on `StorageSlabPool` slab recycling (`409.8 tok/s` at `M=1`, `1,229.6 tok/s` at `M=4`, `1,801.7 tok/s` at `M=8` on synthetic 28L Qwen3-0.6B Q4 decode on Apple M4 Max).

## [0.46.0] - 2026-12-24

`hephaestus-core` 0.46.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.44.0, `hephaestus-host` 0.43.0.

### Added

- [minor] Add `EmbeddingOps::scatter_add_into_unchecked` to `hephaestus-core`, eliminating the `error_flag` storage buffer and synchronous host readback (`download`/`wait_for_queue`) on the WGPU/Metal backward path while preserving in-kernel `idx < num_embeddings && !is_padding` guards and validation across `host`, `wgpu`, `metal`, `cuda`, and `rocm`.
- [minor] Add `ElementwiseOps::copy_strided_into` (disjoint strided slice-write preserving elements outside `dst.layout`) and `ElementwiseOps::binary_update_inplace_into` (atomic-free non-aliasing in-place strided RMW update `dst[idx] = op(dst[idx], rhs[idx])` with strict alias and zero-stride rejection) across `hephaestus-core`, `hephaestus-host`, `hephaestus-wgpu`, `hephaestus-metal`, `hephaestus-cuda`, and `hephaestus-rocm`.

### Performance

- [patch] Add register-blocked 2D-tiled `f32`/`F16` matrix multiplication and batched matrix multiplication kernels (`64x64` output tile with `4x4` `f32` accumulators and `8,512 B` bank-padded shared memory, plus `32x32` small-tile variant for `M <= 32 && N <= 32`) on `hephaestus-wgpu`, preserving `M <= 4 && K >= 64` GEMV fast paths and dispatching per-operand guarded `vec4<f32>` / `vec2<u32>` (`unpack2x16float`) vectorized global loads separately from scalar fallbacks, along with `DeviceFeature::ShaderF16` and `MAX_WORKGROUPS_PER_DIM` dispatch checks.
- [patch] Migrate `stateful_update` (`DynamicLayoutKind::{StatefulUpdate1, StatefulUpdate2}` mapped to `CanonicalLayoutKind::{Dyn2RwRoRw, Dyn2RwRoRw2}`) and `strided/{binary,unary,scalar}` to `BatchUniformArena` (`stage_uniform` / `stage_uniform_pair`), `cached_dynamic_bind_group`, `cached_pipeline_with_layout`, and `submit_pass_or_batch_retained`.

## [0.45.0] - 2026-12-24

`hephaestus-core` 0.45.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.43.0, `hephaestus-host` 0.42.0.

### Added

- [minor] Add `LinearAttentionOps::invert_unit_lower_tri_into`, `validate_unit_lower_tri_shape`, and `invert_unit_lower_tri_f64_slice` in `hephaestus-core`; `f64` reference impls (`f32`, `F16`, `f64`) in `hephaestus-host`; fused `f32`/`F16` WGSL unit-lower-triangular inversion kernel (`n <= 64`, `n_cap = 32 | 64`, `DynamicLayoutKind::ElemUnary`, `workgroups_2d`, `DeviceFeature::ShaderF16` guard, aliasing checked before zero-dim early return) on `hephaestus-wgpu`/`hephaestus-metal`; and `f64` snapshot fallbacks on `hephaestus-cuda`/`hephaestus-rocm`.

### Performance

- [patch] Add a bounded best-fit `scratch_pool` (`SCRATCH_POOL_MAX_BUFFERS = 4`, evicting smallest buffer when a larger one is recycled) and batch-owned `batch_scratch` / `retired_scratch` with post-submit recycling and `BindGroupCache` invalidation on eviction/drain, backing Split-K Flash-Decoding `partials` and 2-stage Quest `scores` for `BindGroupCache` reuse inside batches.
- [patch] Make Flash-Decoding Split-K `choose_num_splits(total_visible, batch_q_heads)` occupancy-aware (threshold `128` / target `64` for `batch_q_heads < 64`; threshold `512` / target `128` for `>= 64`).
- [patch] Route `!per_kv_head && middle_avail * bh >= 16` GPU Quest calls to a parallel 2-stage `(middle_avail, n_kv, batch)` dispatch backed by `batch_scratch`, with a workgroup pre-reduction variant for `middle_avail <= 1024`.

### Fixed

- [patch] Stage uniforms before acquiring `batch_scratch` across Split-K Flash-Decoding and 2-stage Quest call sites so arena-overflow auto-flushes complete before attaching scratch to the new batch.

## [0.44.0] - 2026-12-23

`hephaestus-core` 0.44.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.42.0, `hephaestus-host` 0.41.0.

### Added

- [minor] Add `QuestSelectConfig` (with `blocks_per_head()`), `validate_quest_select_config`, and defaulted `FlashAttentionDecodeOps::quest_select_blocks_into` in `hephaestus-core`; `f64` reference impls (`f32`, `F16`, `f64`) in `hephaestus-host`; zero-D2H fused GPU Quest block-selection WGSL kernel (`middle_avail <= 1024`, pinned fast path, and unbounded 2-stage fallback with `BindGroupCache` bypass and `max_storage_buffer_binding_size` guard) with bit-exact IEEE-754 total-order `NaN < -inf` ranking on `hephaestus-wgpu`/`hephaestus-metal`; and `f64` snapshot fallbacks with pinned fast-path short-circuiting on `hephaestus-cuda`/`hephaestus-rocm`.

### Performance

- [patch] Enlarge `BindGroupCache` from 512×4 (2,048 entries, single mutex) to an 8-shard × 128-set × 8-way (8,192-entry) 8-way second-chance CLOCK cache with per-shard draining on `clear()`, `SHARD_SHIFT` derived from `NUM_SHARDS.trailing_zeros()`, and deduplication of 19 `DynamicLayoutKind` variants into 11 `CanonicalLayoutKind` layouts and cache keys.

### Fixed

- [patch] Normalize `quest_max_nan_prop(-0.0, +0.0)` to `+0.0`, propagate `NaN` across `max` operations so `NaN` scores consistently rank strictly below `-inf`, and check `out_indices` aliasing before zero-dimension early returns on GPU backends.

## [0.43.0] - 2026-12-23

`hephaestus-core` 0.43.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.41.0, `hephaestus-host` 0.40.0.

### Added

- [minor] Add defaulted `FlashAttentionDecodeOps::{flash_decode_two_tier_into, flash_decode_paged_two_tier_into}` plus `validate_flash_decode_two_tier_config` and `validate_flash_decode_paged_two_tier_config` in `hephaestus-core`, exact `f64` references in `hephaestus-host`, fused 2-tier (`>= 6` storage buffers) and paged+tail (`>= 7` storage buffers) Split-K WGSL kernels with downlevel 2-pass Stage 1 + Merge fallback on `hephaestus-wgpu`/`hephaestus-metal`, and `f64` snapshot fallbacks on `hephaestus-cuda`/`hephaestus-rocm`.
- [minor] Add `BindGroupCacheStats`, `WgpuDevice::bind_group_cache_stats`, and `WgpuDevice::clear_bind_group_cache` backed by a 512-set × 4-way dynamic-uniform `BindGroupCache` with 17 explicit `DynamicLayoutKind` layouts cached via `OnceLock`, true CLOCK replacement (`ref_bits`), clear-generation race guards, folded 64-bit hashing, and zero `wgpu::Buffer::clone()` on cache hits.

### Performance

- [patch] Route hot compute paths (`matmul`/`batched_matmul`/GEMV, `rms_norm`, `rope`, `swiglu`, non-split `flash_decode`, and direct contiguous/strided elementwise) through explicit dynamic-uniform `PipelineLayout`s and `BindGroupCache` with dedicated `DirectStrided*Kernel` markers so `PreparedElementwise` static layouts never collide.

### Fixed

- [patch] Bypass `BindGroupCache` for all Split-K dispatches binding ephemeral `partials` buffers, return eviction status from `StorageSlabPool::recycle` to clear `bind_group_cache` on byte-cap eviction, clear `bind_group_cache` before releasing uniform/arena pools in `clear_transient_pools()`, and bind exact padded payload sizes for `UniformBinding::Pooled`.
- [patch] Harden `flash_decode_two_tier` (`to_u32` bounds checks on `block_indices` and `partial_len`, `max_storage < 5` checked after empty-Tier-1 contiguous delegation, `# Aliasing` docs, and validating all visible `phys_block` bounds before mutating `out` in `hephaestus-host`).

## [hephaestus-wgpu 0.40.1] - 2026-12-23

### Performance

- [patch] Add `BatchUniformArena` to coalesce transient per-dispatch uniform writes inside active `begin_batch()` / `with_batch()` scopes into a single host staging buffer uploaded via one `queue.write_buffer()` call per batch flush, avoiding `wgpu-core 30.0.2` Metal per-write staging buffer and blit-overlap tracker saturation during LLM decode.
- [patch] Add a 4-buffer pooled `UNIFORM | COPY_DST` arena (`512 KiB` per buffer, cleared in `clear_transient_pools()` and OOM retry), `UniformBinding::{Pooled, Arena}`, `WgpuDevice::stage_uniform`, and atomic `WgpuDevice::stage_uniform_pair` with overflow auto-flush strictly releasing the batch mutex before `queue.write_buffer` + `queue.submit` and recycling strictly after `queue.submit()` returns.
- [patch] Route hot batched dispatchers through `stage_uniform` / `stage_uniform_pair` with zero shader or `BindGroupLayout` changes (`linalg/{dispatch, matmul}`, `llm_seam`, `flash_decode_seam`, `arg_reduce_seam`, `cat_seam`, `embedding_seam`, `elementwise_seam/ops`, and `reduction/dispatch`); `Prepared*` structs retain `PooledBuffer` / `Arc<PooledBuffer>` and `kron.rs` retains `upload_binary_op_layouts`.

## [0.42.0] - 2026-12-23

`hephaestus-core` 0.42.0, `hephaestus-{wgpu,cuda,rocm,metal}` 0.40.0, `hephaestus-host` 0.39.0.

### Added

- [minor] Coalesced single open `ComputePass` deferred batching (`BatchInner::compute_pass` via `ComputePass::forget_lifetime()`, strictly closed before raw encoder ops, clears, flushes, and auto-flush), `BATCH_AUTO_FLUSH_OPS` raised `256 -> 2048`, `UNIFORM_POOL_MAX_BUFFERS` raised `512 -> 8192` (`UNIFORM_POOL_MAX_BYTES` `1 MiB -> 2 MiB`), and batch-aware `WgpuDevice::clear_buffer_zero` / `MetalDevice::clear_buffer_zero`.
- [minor] 16-byte-aligned 4-sub-bin log2 size-class storage slab pooling (`StorageSlabPool`, min 64 B, default 256 MiB cap, double-recycle guard, OOM retry draining storage/staging/uniform pools) exposed via `StoragePoolStats`, `allocate_uninitialized_slab`, `recycle_storage_buffer`, `storage_pool_stats`, and `drain_storage_pool` on `WgpuDevice`/`MetalDevice`, plus `WgpuBuffer::logical_binding`.
- [minor] Direct `ElementwiseOps::{unary_into, binary_into, scalar_into, typed_binary_into}` overrides on `WgpuElementwiseOps` (bypassing `PreparedElementwise`, `Arc::new`, and bind-group error scopes) with fast contiguous 1D WGSL kernels (explicit `len` uniform and `max_g` guard) and pure-CPU `validate_buffer_owner` checks.
- [minor] Packed 96-byte `GpuMatrixLayouts` / `GpuBatchedMatrixLayouts` uniform buffer across `matmul`, `batched_matmul`, and `kron` (3x fewer uniform allocations and `write_buffer` calls).
- [minor] 16B-wide `F16` GEMV (`GemvTransposedVec8Kernel` using `array<vec4<u32>>` + `unpack2x16float` with `f32` accumulation and `vec4`/scalar fallbacks) and 2-stage multi-workgroup `argmax`/`argmin` (`lanes <= 8 && axis_len >= 4096`) preserving exact lowest-index tie-breaking.
- [minor] `RmsNormOps::rms_norm_offset_into` (defaulted in `hephaestus-core`, native on `hephaestus-wgpu`/`metal`, reference on `hephaestus-host`) plus `FlashAttentionDecodeOps<D, T>` and `FlashDecodeConfig` (single-pass and Split-K, native GQA, `f32` online-softmax accumulation, `Full`/`SlidingWindow`/`Sink+Window` contiguous mode within 4 storage buffers, and paged/block-sparse mode with checked block-table bounds) across all 5 backends.

### Fixed

- [patch] Fix oversized-slab safety before pooling: explicit `ReductionMeta` (`num_elements` uniform) for full-buffer reductions (prevents odd-length `F16` tail corruption), `logical_binding()` on `arrayLength(&...)` shaders, `stream::copy` copies `padded_size::<T>(src.len())?`, and `fill_zero` clears `Some(padded_size)`.
- [patch] Replace $O(S^3 \cdot D)$ `sdp_attention` score-gradient recomputation with an $O(S \cdot D)$ `BackwardStage::RowDot` pre-pass packed into `score_workspace[score_elements..]` (stays within 4 storage buffers and validates `address_limit()`).
- [patch] Harden `flash_decode` (`out.aliases(block_indices)` rejection, guarded `q_reg` load, `-inf`-safe online softmax update, workgroup/`u32` limits, `n_kv == 0` rejection, `kv_len > kv_stride` permitted for paged mode) and `rms_norm_offset_into` (`u32` end check, `weight`/nonzero-offset `x` aliasing rejection).

## [hephaestus-wgpu 0.39.1] - 2026-12-23

### Fixed

- [patch] Retain pooled uniform buffers strictly past `queue.submit()` across all six deferred command-encoder batching paths (`begin_batch()` / `with_batch()`) via `RetainedUniform::{Owned, Shared}` and `submit_or_batch_shared`:
  - `elementwise_seam`: `PreparedElementwise::{_meta_buffer, _scalar_buffer}` stored as `Option<Arc<PooledBuffer>>` and cloned into `submit_or_batch_shared`.
  - `elementwise/dispatch`, `parameterized_elementwise`, and `stateful_update`: `encode_elementwise` accepts and retains pooled uniforms (`[meta_buffer, parameter_buffer]` for parameterized unary and 1-/2-state stateful updates).
  - `strided/encode` and `strided/scalar`: `encode_strided` chains `extra_uniforms` with `[meta_buffer]` (`[scalar_buffer]` for strided scalar dispatches).
  - `reduction/dispatch`: `PreparedAxisReduction::_meta_buffer` stored as `Option<Arc<PooledBuffer>>` and cloned into `submit_or_batch_shared`.
  - `attention/prepared`: `PreparedKernelState::Ready::_metadata` stored as `Arc<PooledBuffer>` and cloned in `dispatch_kernels`.
- [patch] Guard `llm_seam` subgroup reduction with `sg_size > 0u && sg_size <= 256u && (256u % sg_size) == 0u` so non-divisor subgroup sizes fall back cleanly to the workgroup tree reduction.
- [patch] Clarify `UNIFORM_POOL_MAX_BUFFERS` per-shard effective capacity comment (`512` nominal = `128` buffers / `256 KiB` per shard after `/4` split).

## [0.41.0] - 2026-12-23

### Added

- [minor] `hephaestus-core` 0.41.0 (with `hephaestus-{wgpu,cuda,rocm,metal}` 0.39.0 and `hephaestus-host` 0.38.0) adds `DeviceFeature::Subgroups` mapped to `wgpu::Features::SUBGROUP` (optional on WGPU/Metal; `false` on CUDA/ROCm).

- [minor] High-bandwidth `M <= 4 && K >= 64` GEMV auto-routing in `hephaestus-wgpu::matmul_into` for `f32` and `F16`: `@workgroup_size(32, 4, 1)` coalesced `vec4` K-reduction (with strict host alignment guard and scalar fallback) for transposed `B` using native `subgroupAdd` (without `enable subgroups;` on `naga 30.0`, automatic shared-memory tree fallback) and `@workgroup_size(256)` output-parallel row-major `B` GEMV sharing an `M x 256` `f32` tile of `A`, plus `f32` accumulation across `F16` tiled GEMM and single-dispatch 3D `batched_matmul_into` (`GpuBatchedMatrixLayout`, with grid-limit and injective-stride validation).

- [minor] Thread-safe deferred command-encoder batching on `WgpuDevice` and `MetalDevice`: `BatchGuard`, `begin_batch`, `flush_batch`, `with_batch`, and internal `submit_or_batch` (mutex never held across `queue.submit()`, panic-safe encoder ownership, pooled uniforms retained past submit with `UNIFORM_POOL_MAX_BUFFERS = 512`, auto-flush at 256 ops). Hot seams (`matmul`, `cat`, `elementwise`, `elementwise_seam`, `strided`, `reduction`, `arg_reduce`, `embedding`, `attention`, `fusion`, `llm`) route through `submit_or_batch`, and all 40 direct `queue().submit` / `queue.submit` sites (including `read_staging`, `write_bytes`, `wait_for_queue`, `WgpuCommandStream::submit_indexed`, `checked_submit_indexed`, and raw `status` resets) flush pending batches first.

- [minor] Zero-readback parallel `EmbeddingOps::gather_into_unchecked` (defaulted in `hephaestus-core`; overridden in `hephaestus-wgpu`/`metal` with `vec4` fast path, scalar fallback, zero `error_flag` alloc/download, and `submit_or_batch`).

- [minor] Single-role fused LLM seams in `hephaestus-core` (`RmsNormOps`, `RotaryEmbeddingOps`, `SwiGluOps` plus shape validators) implemented for `f32` and `F16` with `f32` internal math in `hephaestus-wgpu`/`metal` (including `vec4` fast paths, `subgroupAdd` with `sg_size <= 256u` guard and shared-memory fallback, illegal `weight`/`cos`/`sin` alias rejection, and zero-copy single-binding `read_write` in-place variants), `hephaestus-host`, `hephaestus-cuda`, and `hephaestus-rocm`.

### Fixed

- [patch] Fix `F16` literal overflow (`-3.402823466e+38`) in `SiluOp`, `SiluGradOp`, `GeluTanhOp`, and `GeluTanhGradOp` WGSL (`f32(x)` tail comparisons) and guard `GeluTanhGradOp` polynomial inputs for `|f32(x)| > 12.0` so `|x| >= 256.0` in `F16` returns exact `0.0`/`1.0` instead of `NaN` while preserving `NaN` propagation.

- [patch] Emit `{prelude}` (`enable f16;`) at byte 0 in `ArgReduceOps` and add a 256-thread workgroup tree reduction kernel for `axis_len >= 256` preserving exact lowest-index tie-breaking.

- [patch] Retain `meta_buffer` across both passes of `embedding_seam::scatter_add_into_with_padding` by encoding Pass 1 and Pass 2 in a single `submit_or_batch` call (preventing premature recycling when `num_embeddings == 0`).

- [patch] Validate `rows * dim_items` (`embedding_seam`) and `total_pairs * 2` (`llm_seam`) fit in `u32`.

## [0.40.0] - 2026-12-22

### Breaking

- [minor] `hephaestus-core` 0.40.0 (with `hephaestus-{wgpu,cuda,rocm,metal}` 0.38.0 and `hephaestus-host` 0.37.0) adds `pub max_storage_buffer_binding_size: Option<u64>` and `pub max_uniform_buffer_binding_size: Option<u64>` to `DeviceLimits` (with `with_max_storage_buffer_binding_size` and `with_max_uniform_buffer_binding_size` builders), lifting WGPU/Metal's 128 MiB storage-buffer binding cap when requested.

### Added

- [minor] `EmbeddingOps::scatter_add_into_with_padding` (defaulted) and `validate_embedding_padding_idx`, packing optional `padding_idx` into `EmbeddingMeta.offsets[3]` (`u32::MAX` sentinel) for zero-copy GPU `padding_idx` masking across all dtypes including odd-width `F16`.

- [minor] Native rank-3 `[outer, r, inner]` axis reduction kernels and defaulted `AxisReductionOps::{reduce,prod,mean,min,max}_axis3_into` seam methods (`AxisReduction3Meta`, `AxisReduction3Dispatch`, `plan_axis_reduction_3d`) with 2D-grid tiled and parallel WGSL dispatch (`workgroups_2d`).

### Fixed

- [patch] Preserve all-`-inf` / all-`+inf` slices in rank-2 and rank-3 `min`/`max` axis reductions via valid-lane initialization across WGPU/Metal, Host, CUDA, and ROCm.

- [patch] Emit `T::PRELUDE` (`enable f16;`) at byte 0 across WGPU/Metal `embedding_seam`, `strided`, `elementwise_seam`, `elementwise`, `linalg/matmul` (plus `MatmulZero for eunomia::F16`), and `cat_seam`; pad scalar uniform uploads to `>= 4` bytes for `F16`.

- [patch] Upgrade `encode_strided` and `PreparedElementwise` to 2D workgroup grid dispatch (`>16.77M` elements) with `g >= max_g` / `tile_idx >= max_tiles` phantom-workgroup guards preventing `u32` wraparound near `u32::MAX`.

- [patch] Enforce explicit `max_{storage,uniform}_buffer_binding_size` requests against `actual.max_buffer_size` on CUDA/ROCm, validate signed reduction offsets via `to_shader_offset_u32`, reject empty reduced axes in default `min_axis3_into`/`max_axis3_into`, drop unused `axis`/`width` fields from CUDA/ROCm `PipelineKey::AxisReduction3`/`MeanAxis3`, and remove unused `IdentityToken<SumOp, Wgsl>` bound in `hephaestus-metal/src/application/embedding_seam.rs`.

## [0.39.0] - 2026-12-21

### Breaking

- [major] Core 0.39.0, WGPU, CUDA, ROCm and Metal 0.37.0 and Host 0.36.0
  use Aequitas 0.12.0, Eunomia 0.13.6, Leto 0.55.0 and Leto Ops 0.56.0.
  Their quantity, scalar and layout types appear in the Hephaestus API, so
  upgrade these providers together. Core 0.38 and the 0.36 backends require
  Aequitas 0.11 and Leto 0.53, so a consumer already on Aequitas 0.12
  resolved both Aequitas versions side by side, with two distinct quantity
  types; this release carries one Aequitas and one Leto.

### Changed

- [patch] Host and the conformance oracles build Leto Ops 0.56's typed
  spacing. The fixed finite-difference sweep passes `Spacing3`, and the
  staggered pair passes the parameter block's reciprocal spacings as
  `InverseSpacing3` to `StaggeredLeapfrog3D::from_parts`, so the host still
  applies exactly the reciprocals a device kernel reads.
- [patch] CUDA requires libloading 0.9.1. libloading 0.9 reports the
  platform loader's text as the error's source instead of its message, so
  driver-absence classification reads `dlerror` from the source on Linux
  and macOS. Windows no longer exposes the Win32 code; absence there is a
  failed `LoadLibraryExW` with the requested System32 DLL missing, the same
  existence check that already decided it. NVRTC loader diagnostics print
  the platform text. Without this, a machine with no CUDA driver reported
  `DeviceUnavailable` instead of `AdapterUnavailable`.
- [patch] Raise the remaining requirements to their newest releases:
  WGPU 30.0.2, smallvec 1.16.7, thiserror 2.0.21, tracing 0.1.45,
  tracing-subscriber 0.3.24, PyO3 0.30.1, numpy 0.30.0, and for tests and
  benches pollster 1.0.3, syn 3.0.10 and loom 0.7.3.
- Not moved: Moirai stays at 0.12 (see the root manifest; Moirai 0.13 would
  add Mnemosyne Memory 0.12 beside Leto's 0.11). WGPU 31 is a separate
  migration: every generated WGSL shader that uses `f64` must declare
  `enable wgpu_f64;`, and `Queue::submit` returns an optional index.
  `windows` stays `=0.62.2`, the newest release WGPU HAL 30 and
  gpu-allocator 0.28 accept. The cubecl-hip-sys floor rises to
  7.14.6085002, the newest release and the one the lock already used.

## [0.38.0] - Unreleased

### Breaking

- [major] FDTD accessors return aequitas quantities. `FdtdMedium::density`
  is `MassDensity<f32>`, `sound_speed` is `Velocity<f32>`, and
  `Fdtd3dParams::{dx, dy, dz, dt}` are `Length<f32>` and `Time<f32>`.
  `FdtdVelocity::new` takes `[Velocity<f32>; 3]` and `components` returns
  the same; the raw lanes are private and the 16-byte `Pod` layout is
  unchanged. Core is 0.38.0. Callers that read these accessors as `f32`,
  including kwavers GPU/CPU equivalence, use the quantity or `into_base`
  at the kernel boundary. WGPU uses these FDTD types, and its 0.36.0 release
  carries this change.

## [0.37.0] - Unreleased

### Breaking

- [major] `FixedFd3DParams::new` and `Staggered3DParams::new` take
  `[Length<f32>; 3]` grid spacing. Each lane is reduced once to metres, and
  the reciprocal scales stay the provider's `f32` formula
  (`1.0 / (12.0 * h)` and `1.0 / h`) before one unwrap into the POD block.
  Core is 0.37.0. WGPU, CUDA, ROCm and Metal re-export both types, so their
  0.36.0 releases carry this change too. Callers that passed a raw `[f32; 3]`
  spacing pass lengths.

## [0.36.0] - Unreleased

### Breaking

- [major] Volume ray integrals take aequitas lengths. `FieldGeometry::new`
  accepts an origin and a spacing of `[Length<f32>; 3]`, `Ray::new` packs a
  length origin with a dimensionless direction, and the march `step` on
  `validate_ray_line_integrals`, `RayIntegralOps`, and the host, WGPU, CUDA,
  ROCm, and Metal entry points is `Length<f32>`. Values are reduced once to
  metres; the packed parameter block and ray lanes stay `f32`. Origin is a
  position, so it remains `Length` until aequitas#212. Core, WGPU, CUDA,
  ROCm, and Metal are 0.36.0. Host is 0.35.0. Callers that built
  `FieldGeometry` with a struct literal, or that passed a raw `f32` step,
  construct `Length` values instead.

## hephaestus-wgpu [0.35.1] - Unreleased

### Changed

- [patch] Require Moirai Executor 0.12.1 instead of 0.12.0. Moirai 0.12.1
  moves onto Mnemosyne Memory 0.11, so the graph carries a single Mnemosyne
  Memory 0.11 instead of 0.10.2 beside 0.11.0. Moirai Sync stays at 0.12.0:
  it has no 0.12.1 release and does not depend on Mnemosyne.

## [0.35.0] - 2026-12-14

### Breaking

- [major] Core, WGPU, CUDA, ROCm and Metal 0.35.0 and Host 0.34.0 use
  Eunomia 0.13.1, Aequitas 0.11.0 and Leto and Leto Ops 0.53.0. Their
  scalar, quantity and layout types appear in the Hephaestus API, so
  upgrade these providers together; earlier versions are distinct Rust
  types. Hephaestus integer division keeps the WGSL rule of ADR 0061
  (the dividend on a zero divisor) on every backend, including Host.

### Fixed

- [patch] Require Eunomia with a caret again instead of the exact
  `=0.12.1` pin. The pin covered two gaps. Crates that derive `Pod` and
  `Zeroable` relied on the derive being always on, but it is an opt-in
  Eunomia feature since 0.12.2; each such crate now enables `derive`.
  Leto Ops 0.52.0 also failed under the narrowed `Complex` bound of
  Eunomia 0.12.2, which Leto Ops 0.53 now states.
- [patch] Require Eunomia 0.13.1 as the floor, not 0.13.0. Eunomia 0.13.0
  multiplies complex floats about 19 times slower than 0.13.1, so a
  consumer resolving 0.13.0 would slow every complex product Hephaestus
  computes on the host. Eunomia Derive stays at 0.13.0.

## [0.33.0] - 2026-12-11

### Breaking

- [major] CUDA and ROCm convolution now share one generic provider,
  `hephaestus_core::CFamilyConvolutionOps<D>`. `CudaConvolutionOps` and
  `RocmConvolutionOps` are type aliases of it, so construct them with
  `::new()` or `::default()` instead of the unit-struct literal. Code that
  names them only as types, as Coeus does, needs no change. The ROCm
  provider is now available in every build, like pooling and sliding
  windows; without the `rocm` feature it reports the backend unavailable at
  device acquisition.
- [major] `DeviceApi` gains `same_device` and `owns_buffer`, which the
  generic convolution family uses to keep its device-membership checks.
  Out-of-tree `DeviceApi` implementors must add both.

## [0.32.0]

### Breaking

- [major] Use published Aequitas 0.5 and Leto 0.52 with the typed FFT
  resource preflight. Kwavers can validate enabled device limits before
  allocating accelerator buffers. Use `hephaestus-core`, `hephaestus-wgpu`,
  and `hephaestus-cuda` at 0.32.0 when sharing the same backend types.
- [major] Metal and ROCm now use the same published Core 0.32 device and
  operation traits as WGPU and CUDA. Consumers sharing device buffers or
  backend traits must upgrade these packages together. Keep the existing
  Metal forwarding API and ROCm feature choices. A mixed 0.30/0.32 graph
  cannot satisfy the Coeus accelerator trait bounds.
  See [ADR 0090](docs/adr/0090-fft-resource-preflight.md).

## [0.30.0] - 2026-11-20

### Breaking

- [major] Public GPU buffer and layout contracts share Leto 0.52.0.
  Typed accelerator quantities use Aequitas 0.5.0. Update callers that
  exchange quantities or array layouts across the provider boundary.

## [0.29.0] - 2026-11-20

### Breaking

- [major] Move the six Rust libraries to Aequitas 0.4.0, Eunomia 0.12.1,
  and Leto/Leto Ops 0.51.0. Migrate those provider requirements with the
  Hephaestus dependencies wherever quantities, layout, or scalar types
  cross the crate boundary.
- [major] Import ROCm axis reductions from crate-root exports instead of
  the removed public `axis_reduction` module.

### Fixed

- [patch] Correct overflow checks in WGPU scan and matrix tiling and in
  ROCm product addressing. Keep the supported shape ranges verified by
  their backend contracts.

## [0.28.0] - 2026-10-26

### Fixed

- [minor] Type the FDTD grid and medium constructors with aequitas
  quantities: `Fdtd3dParams::new` takes `Length` spacings and a `Time`
  timestep, `FdtdMedium::new` takes `MassDensity` and `Velocity`, each
  reduced once to SI base `f32` at the boundary. Plain-`f32` `Pod`
  storage is unchanged for parameter-block upload, and CFL analysis
  stays caller-side.

## [0.27.0] - 2026-10-20

### Added

- [minor] Implement `RetainedReductions` on all five backends
  (HEPH-RETAINED-REDUCTIONS-1): host, WGPU, CUDA, ROCm, and Metal
  retain dense map-reduction plans (`into_retained`,
  `retain_dense_dot`/`retain_dense_norm_l2`, `dispatch_with` with
  allocation verification), with the shared
  `hephaestus_conformance::retained_reduction` oracle and one
  conformance test per backend.

## [0.26.0] - 2026-10-20

### Added

- [minor] Port the HEPH-KERNEL-TAIL-ACCURACY sweep oracle
  (`hephaestus_conformance::accuracy`, 17 files): per-operator ULP sweeps
  over the failing ranges against the `f64` value-function reference, with
  vendor-table-derived bounds, plus sweep drivers for CUDA, ROCm, Metal,
  and WGPU.

### Fixed

- [minor] Stabilize the tail-sensitive unary renderings the sweeps grade:
  two-sided sigmoid/softplus-grad C forms (the one-sided form overflowed
  to `0` past `x = -88.73`); `±inf` guards on the gelu/silu/mish/gelu-tanh
  families in all dialects; Numerical Recipes `erfcc` Chebyshev core for
  WGSL `erfc`/`gelu`/`gelu-grad` (the retired `1 - erf` spelling cancelled
  to `25k` ULP); musl `log1pf` four-band core for WGSL `log1p`. All 16
  sweeps pass on CUDA and Vulkan; ROCm/HIP shares the C spellings.

## [0.25.0] - 2026-10-20

### Added

- [minor] Implement the `EmbeddingOps` seam on CUDA, ROCm, and Metal:
  `CudaEmbeddingOps`/`RocmEmbeddingOps` run native gather + scan-based
  scatter-add kernels with the seam's error-flag discipline;
  `MetalEmbeddingOps` forwards to the WGPU implementation. All three run
  the five shared conformance clauses (gather, scatter-add, position-order
  accumulation, both out-of-range rejections).

## [0.24.0] - 2026-10-20

### Changed

- [minor] Own the C-dialect fusion generator and scalar vocabulary once in
  `hephaestus_core::fusion`: `FusionScalar<L>`, `elementwise_source`,
  `reduction_source`, `FusionLayoutInfo`, `FusionPipelineKey`, and the shape
  helpers are monomorphized per backend dialect. CUDA and HIP compile
  byte-identical kernels from the single generator (pinned by tests).
  Removes `CudaFusionScalar`, `RocmFusionScalar`, `WgpuFusionScalar`, and the
  per-backend source twins. Consumers rebind to `FusionScalar<CudaC/HipC/Wgsl>`
  (coeus follow-up). WGSL keeps its own generator (separate ABI).

## [0.22.2] - 2026-10-19

### Changed

- [patch] Require Leto/Leto-ops 0.46.1 while admitting the reviewed 0.47 provider.
  The 0.46.0 normalized packages fail against Eunomia 0.11.
- [patch] Admit Eunomia 0.10 and 0.11 during the coordinated provider transition.
  Keep the current locked 0.10 graph buildable; tighten final provider floors
  after the approved releases and canonical consumer checks complete.
- Require the Aequitas 0.3.1 compatibility bridge and admit the approved 0.4 cohort.
- Keep NumPy, PyO3 and pyo3-build-config on matching 0.29/0.30 families as
  selected by Eunomia's optional NumPy boundary; preserve all Python/GPU features.

SemVer 2.0.0; pre-1.0 minor bumps may include breaking changes (documented).

## [0.22.0] - 2026-10-15

### Breaking

- [minor] Advance the public provider cohort to Eunomia 0.10, Aequitas 0.3,
  Leto/Leto-ops 0.46 and Moirai-sync 0.9.3. Direct Rust consumers must align
  those requirements with Hephaestus 0.22 so layout and scalar types share
  one identity. Existing trait signatures and all Rust implementations/tests
  remain unchanged; ADR 0086 records the pre-1.0 migration boundary.

### Changed

- Run backend CI against the committed Git provider graph under `--locked`.
  Remove obsolete sibling-provider checkouts, path overrides and lock rewrites;
  preserve every feature, device contract, assertion and timeout. Exact-source
  API comparison uses the actual committed base/head locks. Its ROCm
  all-feature comparison runs inside the Linux SDK lane; the five portable
  package comparisons remain in the shared gate.

## [0.21.0] - 2026-10-15

### Changed (breaking, pre-1.0)

- Correct the release boundary for the existing generic vector traits and
  removed CUDA/ROCm CTC and WGPU QR implementation structs. Consumers
  supply the scalar type parameter and use current provider operation
  entry points. No algorithm or test changes accompany this version fix.
  See ADR 0086. The ordinary package gate still requires published Eunomia
  Bessel methods; a source checkout alone does not validate publication.


- [patch] Render the `CeluOp` negative arm through the shared
  degree-8 `expm1` fragment (WGSL, re-rooted at `x / first`) and the
  native `expm1` builtin (C dialects), replacing the naive `exp - 1`
  transcription that cancels to zero near `x = 0`; the GPU spellings
  now match the host value function. Generalize the `wgsl_expm1_expr`
  composer over its input expression with a byte-identical default
  expansion. Add paren-balance pins for the erfc and self-gated
  expression families plus a `CeluOp` rendering test. (Rescued from
  #427, slice 11g.)
- [minor] Generalize `RollOps` from rank-2 `roll_axis_into` to n-D
  multi-shift `roll_into` (`shifts`/`dims` parallel slices, `torch.roll`
  semantics): per-axis shifts fold in `i128` and reduce once per axis,
  empty shapes roll vacuously, and aliased outputs are rejected before
  mutation. New `CudaRollOps`/`RocmRollOps` C-dialect kernels (keyed by
  `PipelineKey::Roll`) and `MetalRollOps` over the shared WGSL
  implementation; the shared oracle pins value, identity, empty,
  geometry-rejection, aliasing, and offset/stride-view clauses (the
  strided clause is new: the rescue oracle only covered contiguous
  views, regressing the rank-2 oracle's non-contiguous case). (Rescued
  from #427, slice 11f.)
- [patch] Emit the scalar header prelude from the CUDA unary and all
  three strided elementwise shader builders: without it, `F16`/`BF16`
  dispatches fail NVRTC compilation (dense binary/scalar already
  emitted it). Cover with a PTX oracle asserting native `.f16`/`.bf16`
  instructions and rejecting widened `.f32` arithmetic, plus a
  required-device exact-bits scalar matrix over dense/strided
  binary/unary/scalar forms. (Rescued from #427, slice 11h.)
- [patch] Fix the ray-integral direction contract on every backend: clamp
  the line chord to the forward half-line (`t >= 0`), scale the
  parameter chord by `|d|` into world units (midpoints advance by the
  parameter segment, samples weigh the world segment), and integrate
  zero directions to zero instead of forming `0 * inf` NaNs. Unit
  directions from outside march bitwise-identically to before. The
  shared oracle pins non-unit, inside-origin, backward, and zero cases.
  (Rescued from #427, slice 11i.)
- [patch] Correct the `InterpolationMode::Nearest` tie-break contract:
  `frac >= 0.5` advances to the upper index on every backend (host,
  WGSL, CUDA C++, HIP C++) and in the shared oracle; the domain doc
  previously claimed ties round toward the lower index. (Rescued from
  #427, slice 11d.)
- [patch] Range-check CUDA rank-2 product addresses host-side
  (`validate_signed_address_range` rejects maximum corner addresses
  past `i32::MAX`, keeping every kernel address term in signed range;
  negative strides still pass when they fit; batched needs no bound —
  it widens to `long long`), and write zeros (not success-without-write)
  for empty shared extents in `matmul`/`batched_matmul`, covered by a
  host-side metadata oracle and a required-device empty-product matrix.
  Record the dense-product evidence and the slice-6 seam parity in
  ADRs 0044/0062–0064/0066–0068/0070. (Rescued from #427, slice 11j.)
- [minor] Generalize `DenseVectorOps` over a compiler-enforced
  `VectorScalar`/`VectorFactor` dialect matrix (CUDA C, HIP C, WGSL;
  `f32` + `f64`), monomorphizing one kernel spelling per
  backend/scalar instead of `f32`-only implementations. The shared
  dense-vector oracle runs per scalar over exactly representable
  fixtures; host and CUDA/ROCm run both widths, WGSL gates `f64` on
  `ShaderF64`, and Metal stays `f32` on hardware. The trailing
  `RetainedReductions` implementor blocks are omitted: they belong to
  the retained-reduction program, not this port. (Rescued from #427,
  slice 11e.)
- [minor] Add thirteen device-neutral shape/indexing seams — `CatOps`,
  `DotOps`, `GatherOps`, `IndexPutOps`, `IndexSelectOps`, `MaskedFillOps`,
  `NonzeroOps`, `ScatterOps`, `SortOps`, `SplitOps`, `StackOps`, `TileOps`,
  `WhereOps` — with conformance clauses differentially oracled against leto
  and host reference implementors. Generalize `HostBuffer::aliases` across
  element types via allocation identity. (Rescued from #427, slice 1.)
- [minor] Implement the thirteen shape/indexing seams over CUDA C++
  (`CudaCatOps` … `CudaWhereOps`) with thirteen `PipelineKey` variants
  and per-seam contract suites. (Rescued from #427, slice 3.)
- [minor] Implement the thirteen shape/indexing seams over HIP C++
  (`RocmCatOps` … `RocmWhereOps`) with thirteen `PipelineKey` variants
  and per-seam contract suites. (Rescued from #427, slice 4.)
- [minor] Implement the thirteen shape/indexing seams over WGSL
  (`WgpuCatOps`, `WgpuDotOps`, `WgpuGatherOps`, `WgpuIndexPutOps`,
  `WgpuIndexSelectOps`, `WgpuMaskedFillOps`, `WgpuNonzeroOps`,
  `WgpuScatterOps`, `WgpuSortOps`, `WgpuSplitOps`, `WgpuStackOps`,
  `WgpuTileOps`, `WgpuWhereOps`) with `*_into` caller-storage entry
  points, registered as 14 cases in the consolidated integration
  contracts (156 unconditional). (Rescued from #427, slice 2.)
- [patch] Move flat `tests_*` suites into their owning module hierarchies
  (`reduction/tests`, `canary/tests`, `stream/tests`, `col_piv_qr/tests`,
  `decomposition/tests`, `convolution/plan/tests`), rename
  `reduction/axis_ops` to `reduction/seams`, and rename the CUDA strided
  suites to `binary`/`common`. Module paths are unchanged; `#[path]`
  attributes removed. (Rescued from #427, slice 5.)
- [minor] Implement seven advanced seams (`AdaptivePoolingOps`,
  `ArgReduceOps`, `CrossProductOps`, `InterpolationOps`, `PadOps`,
  `TopKOps`, `TriangularOps`) over CUDA C++, Metal, and HIP C++ with
  `PipelineKey` variants and per-seam contract suites, closing the
  backend-parity gap behind the device-neutral traits. Strengthen the
  shared conformance oracles: a strided-output top-2 clause (transposed
  values at nonzero offset alongside dense indices), full
  triangular-solve clauses over the host oracle with a packed-input
  rejection clause, and a degenerate-shape clause that also pins the
  column-major path. Fix the WGSL top-k kernel to address each output
  through its own strides and offset (the uniform already carried them;
  the shader ignored them and always wrote dense), extending `TopKMeta`
  with independent values/indices stride fields; Metal inherits the fix
  through delegation. Publicize `TriangularStorage` for cross-backend
  test reuse; widen the ROCm linalg integer conversions to `pub(crate)`
  for seam dispatch. (Rescued from #427, slice 6.)
- [patch] Split the 572-line `accelerator/scan.rs` into a `scan/`
  hierarchy (`dialect`, `entry`, `launch`, `ops`) following the
  `window/` precedent, and move `tests_scan.rs` to `scan/tests.rs`,
  removing the `#[path]` attribute. Module paths and the public
  surface are unchanged. (Rescued from #427, slice 7.)
- [patch] Split the 564-line `domain/decomposition.rs` into a
  `decomposition/` hierarchy (`cholesky`, `lu`, `qr`, `validate`) with
  `mod.rs` re-exporting the unchanged public surface, including the
  `blocked` re-exports. The shared `validate_finite` helper widens to
  `pub(super)` for the family modules. Module paths are unchanged.
  (Rescued from #427, slice 8.)
- [minor] Implement the thirteen shape/indexing seams over Metal
  (`MetalCatOps` … `MetalWhereOps`) by delegating to the WGSL
  implementors, with per-seam contract suites. (Rescued from #427,
  slice 11a.)
- [docs] Record the thirteen shape/indexing seam decisions as ADRs
  0073–0085 (renumbered from the #427 tip's 0071–0078/0080–0084; the
  roll record is superseded by ADR 0069), each with a revision note
  marking the landed CUDA/ROCm/Metal coverage. (Rescued from #427,
  slice 11b.)

### Added

- [minor] Add ROCm and Metal runtime-rank expression fusion over the shared
  `FusedElementwiseOps`/`FusedReductionOps` seams. `RocmFusionOps` emits HIP
  C++ through the `HipC` dialect for `f32`/`i32`/`u32`/`f64` (halves join
  when the dialect gains them); `MetalFusionOps` delegates to the inner WGPU
  device in WGSL. A new `assert_fusion_contract` conformance suite pins
  broadcast, reduction, signed-stride, empty-axis, and rejection semantics
  identically across WGPU, CUDA, ROCm, and Metal.

## [0.20.4] - 2026-10-13

### Added

- [patch] Direct canonical-provider Metal acquisition contracts for native
  adapter identity, optional features, both device preferences, enumeration
  bounds, impossible-limit rejection, and exact integer dispatch across a
  workgroup boundary. Test diagnostics use structured tracing spans.

### Fixed

- [patch] Correct canary precision classification with operation/precision
  calibration envelopes derived from portable builtin accuracy. Preserve
  native probe values, raw errors, live assertions, and kernel value oracles;
  prove bound arithmetic with exact rationals. Reject nonzero exact-zero
  results and invalid errors, and enforce required Metal canary acquisition.


- [patch] Replace moved upstream casts with lossless pointers, checked kernel
  count words, validated launch dimensions, native canary inputs with an
  associated CPU reference precision, and native Python permutation indices.
  Reject oversized CUDA counts before dispatch. Preserve fixture bits and
  numerical oracles; add bit-pattern, reference, and count-boundary tests.
- [patch] Include Python in workspace doctests under the restored embedding
  link contract; Maturin retains environment-selected extension-only linking.

- [patch] Integrate current upstream QR routing and source partitions; separate
  typed comparison/arithmetic dispatch and host decomposition type/solve
  responsibilities, and replace the internal upload helper with direct device
  uploads. Numerical operations and the existing publication baseline remain
  unchanged.
- [patch] The macOS Metal workflow now triggers on WGPU, shared conformance,
  facade, and verification-policy changes and runs the complete minimal and
  default WGPU suites on required Metal hardware. Both facade configurations,
  strict Clippy, doctests, and warning-denied rustdoc join that lane.
  Its Hermes checkout matches the current 0.8 dependency floor instead of
  supplying an incompatible 0.4 patch.
- [patch] Document `WgpuDevice::try_metal` as the full Metal operation surface
  per ADR 0047, and distinguish verified WGPU-on-Metal families from pending
  CUDA/ROCm implementations in the backlog. Public APIs remain unchanged.
- [patch] Gate decomposition/sparse contract modules at their ownership
  boundaries and update the independent consolidated-case inventory for all
  four feature combinations. No registered operation clause is removed.
- [patch] Separate required adapter availability from optional native FP64
  support in fusion, stateful-update, and cross-entropy backward tests.
  Unsupported precision now executes typed rejection and unchanged-operand
  checks; supported devices retain the complete shared value oracles.
- [patch] Partition decomposition aggregation, WGPU device state and lifecycle,
  and CTC dispatch out of module manifests. Replace decomposition `common`
  with identity/tolerance leaves and stream `helpers` with storage bindings;
  update every caller and remove both old modules. Public paths, computation,
  ownership, pool capacities, and deadlines retain their contracts.
- [patch] Restore Python Rust-test linking by removing the deprecated global
  PyO3 extension feature. Maturin >= 1.9.4 retains extension-only wheel linking
  through its build environment; PyO3's build helper owns macOS cdylib flags.
  Binding tests and a real extension import/value check run on native Metal.
- [patch] Classify a missing requested CUDA driver image from native macOS
  dyld diagnostics as adapter absence while preserving dependency, invalid
  image, and required-symbol faults. Driver/NVRTC symbol contracts use the
  real macOS system library. Required hardware enforcement remains active.
- [patch] Replace inherited unchecked conversions across CTC/FD/window
  metadata, host/conformance arithmetic counts, prepared-buffer identity,
  Metal Laplacian fixtures, and pool timing with checked or lossless forms.
  Native precision, fixture values, tolerances, workloads, and operation
  order remain unchanged; integer deadlines no longer truncate.

## 0.20.3 — 2026-10-13

### Fixed

- [patch] WGPU readbacks wait for mapping callback publication after submission
  completion, including when another polling thread owns the callback (#407).
  Retained and overflow slots use guarded notification under one elapsed-time
  budget; pending callback expiry returns `DeviceWaitTimeout`, mapping failures
  retain `TransferFailed`, and both owners preserve completion-slot quarantine.
  Staging unmap, error, and unwind cleanup remain in the shared transfer path.
- [patch] Add exact-value concurrent full, owned, subrange, and odd packed
  readbacks on the process-shared device, plus callback deadline/reuse contracts
  and a Loom notification model. The contract harness retains parallel execution.

## [0.20.0] - 2026-10-12

- [minor] **Breaking:** precision-generic stateful updates over one
  `UpdateWidth` seam (ADR 0071). The `*ParametersF64` twins, `update_f64`
  methods, per-width backend entries, and
  `assert_stateful_update_contract_f64` are deleted; callers use
  `SgdParameters::<f64>`, `stateful_update::<Rule, f64, N>`, and
  `assert_stateful_update_contract::<_, _, f64>`. f32 layouts and values are
  bit-identical; f64 fixtures widen from f32-rounded lifts shared with the
  Leto oracle. Five reasoned `allow(unsafe_code)` Pod impls (the Eunomia
  derive rejects generic `repr(C)`) replace the derived twins under
  crate-wide `deny(unsafe_code)`. Checker `type_suffixed_fns` falls 7 -> 0.

## [0.19.1] - 2026-10-05

- [patch] Add the zero-cost `DenseMatrixFunctionOps` role for host-delegated
  `f32` matrix exponential and pseudoinverse, with one shared conformance clause
  across WGPU, CUDA, ROCm, and Metal. Diagonal, nilpotent, rotation, general,
  rank-deficient, rectangular, strided, empty, and rejection behavior now has
  one SSOT; provider-local matrix-function differentials are removed while exact
  WGPU diagnostics remain. The role is separate because WGPU's existing pair is
  feature-gated; public entry points and allocation behavior are unchanged. See
  ADR 0044.

- [patch] Add the zero-cost `DenseCompositionOps` role for `f32` matrix power,
  determinant, and numerical rank, with one shared conformance clause across
  WGPU, CUDA, ROCm, and Metal. Dense/strided traversal, identity and empty
  powers, regular/singular/strided determinants, relative rank thresholds,
  deficient/rectangular rank, and rejection edges now have one SSOT; provider
  tests retain only exact diagnostics, alternate identity sentinels, and
  backend-specific near-singular behavior. Existing public entry points and
  allocation behavior are unchanged. See ADR 0044.

- [patch] Consolidate blocked LU, QR, and Cholesky host orchestration in
  `hephaestus-core`, with monomorphized backend extension traits and shared
  conformance clauses. WGPU and CUDA now share the same panel walks, scratch
  reuse, reflector bookkeeping, and reconstruction oracles; provider-local
  tests retain only wrapper behavior such as solves and invalid-input
  rejection. The shared QR clause now owns the tall rectangular Leto
  differential, while each provider keeps its least-squares solve check.

- [major] WGPU transient pool acquisition/recycling and exported staging/uniform
  guard types are no longer public. Transfers and kernels retain pool ownership
  internally; custom WGPU interop owns its allocations outside provider pools.
  See [ADR 0060](docs/adr/0060-pooled-buffer-ownership.md) for migration.

- [patch] WGPU and CUDA launch sizing now construct
  `moirai_gpu::KernelResourceBudget` through Moirai's planner facade and no
  longer carries a direct `mnemosyne-memory-core` dependency. This keeps the
  budget type identity paired with `moirai_gpu::plan_launch` in fresh provider
  graphs.

- [minor] CUDA `DeviceLimits::max_buffer_size` now reports the device's total
  memory — a stable per-device capacity, as the WGPU backend's hard limit is —
  instead of the free-memory snapshot taken at acquisition, which went stale
  after the first allocation and let `require_limits` reject busy devices.
  `CudaDevice::free_memory_bytes` exposes the point-in-time free memory as a
  runtime query.
- [patch] WGPU `GpuCholesky::solve` substitutes on the device: blocked
  forward and backward triangular solves against the resident factor
  (`2·⌈n/256⌉` block solves plus trailing updates in one pass) replace the
  `4n²`-byte host-factor download and the per-solve right-hand-side
  round trip. `GpuCholesky::host_factor_materialized` reports host
  residency, which now only `inv` triggers.
- [minor] Add CUDA's device-resident packed-LU split. The Python `lu` and
  `full_piv_lu` paths no longer download `n²` packed values and upload `2n²`
  explicit-factor values (12 MiB of avoidable PCIe traffic at `n = 1024`).
  CUDA QR now lazily accumulates **Q** on the device from the compact
  Householder factor and consumes its already-device-resident **R** buffer.
  The Python `qr` path therefore removes the `m²`-element host Q allocation,
  its `4m²`-byte upload, and the device-to-device R clone. Forming Q uploads
  only the packed `m × n` factor and `2·min(m,n)` reflector scalars; callers
  that do not request Q retain the existing lazy allocation behavior. Exact
  LU boundary tests compare CUDA's copy-and-mask output bitwise with the host
  oracle; QR tests compare both entry routes with the host accumulation under
  a derived rounding bound, independently check blocked-route orthogonality,
  and reject foreign-device values before dispatch.

- [patch] Defer the WGPU blocked Cholesky's host factor. PR #236 moved the
  factorization's closing strict-upper zeroing onto the device but left
  `cholesky_decompose_blocked` building an eager `n × n` host copy of the
  factor, because `det`, `solve`, and `inv` read it. `det` needs only the
  factor's diagonal, so the blocked path now retains those `n` elements —
  extracted from panels it already downloads, costing no transfer and no
  dispatch — and defers the full array to the first `solve`/`inv`, which
  downloads it from the device factor and caches it. A factorization that is
  consumed on the device or through `det` no longer materializes
  `4·n·(n−1)` host bytes (255 KiB at n = 256), and no longer scatters
  `≈ n²/2` host writes across the panel loop. `det` remains bitwise equal to
  `leto_ops::CholeskyDecomposition::det`: it folds the same product in the
  same order. `cholesky_decompose`'s host-delegating path is unchanged and
  still publishes its factor eagerly. No signature or error-variant change.

- [major] Bound every default WGPU device wait. `synchronize`, `download`,
  `download_owned`, `download_sub_buffer`, `copy_buffer`, and the
  decomposition region readback previously polled with `timeout: None` and
  could block the calling thread indefinitely on a lost device or a wedged
  driver. They now carry `DEFAULT_DEVICE_WAIT` (30 s, derived from the Windows
  TDR envelope so the host deadline is the backstop rather than the first
  reporter — see ADR 0054), and an elapsed deadline surfaces as the new
  `HephaestusError::DeviceWaitTimeout { deadline, message }` rather than being
  collapsed into `TransferFailed`. Success-path behaviour is unchanged.
  Callers needing a different bound continue to use `download_with_timeout` or
  `WgpuCommandStream::submit_with_timeout`. Breaking only as
  `enum_variant_added` on `HephaestusError`: every match in this workspace and
  in stack consumers names specific variants under a catch-all, so no
  consumer source change is required.

- [minor] Add the provider-owned dense split-complex FFT seam and prepared WGPU
  implementation for ranks one through three. The sealed `WgpuFftScalar`
  contract instantiates the same rank-generic power-of-two/Bluestein plan for
  `f32` and native `eunomia::F16`; binary16 preparation requires `ShaderF16`
  and fails before allocation or mutation when unavailable, with no host or
  wider-precision fallback. Repeated encoding reuses caller-owned operands,
  provider scratch, pipelines, immutable parameters, bind groups, and dispatch
  grids, and can compose into an existing command stream without an intermediate
  submission or into a provenance-carrying WGPU compute-pass sequence. Plans
  own cloned fixed operand handles and bind them directly, removing two
  full-volume allocations (`2N * size_of::<T>()`) and four full-volume device
  copies (`4N * size_of::<T>()` per warm transform). Consumers that must upload
  before opening a command stream can call `WgpuPreparedFft::validate_device`;
  a foreign device returns the same typed ownership failure as dispatch and
  sequence encoding.
  `WgpuBoundGroupedDispatch::update_params` rewrites a retained parameter
  uniform through the owning device queue without rebuilding its pipeline,
  bind groups, fixed buffers, or launch geometry. A mutable dispatch borrow
  serializes updates, and foreign-device updates fail before writing.
  Callers may prepare a nonempty set of unique transform axes while retaining
  the full dense operand shape. This supports batched row transforms such as
  `[frame_count, frame_len]` on axis 1 without transforming across frames;
  inactive axes allocate no FFT state or commands, and inverse normalization
  uses only the selected extents.
  Device-limit-qualified power-of-two axes up to 1,024 elements now
  execute as one fused workgroup-local dispatch per non-singleton axis, with no
  full-volume workspace, pack, or unpack pass. On the 256x128x128 lossless PSTD
  workload, six forward/inverse pairs decrease from 13.810 ms to 7.9974 ms
  median and remove 64 MiB of paired-plan workspace; singleton axes allocate no
  workspace and emit no command. Bluestein phases are range-reduced before one
  scalar narrowing and upload so large non-power-of-two transforms do not
  accumulate shader-side phase-construction error. The fused kernel expresses
  complex butterflies as scalar-generic two-lane vectors. Fused and staged
  roots plus inverse scales are prepared once in the selected storage scalar;
  staged radix-four reconstructs the second half-circle by sign reflection so
  plans do not retain a duplicate root table. On an RTX 5080 via Vulkan,
  paired forward/inverse Criterion regression-slope time estimates are
  162.71/171.31 microseconds for binary32/binary16 at 65,536 elements and
  221.64/215.52 microseconds for a
  64-cubed transform; the respective 95% confidence intervals are
  [161.25, 164.67]/[168.20, 174.41] and
  [219.22, 225.42]/[212.69, 218.68]. WGPU command streams and readback also
  expose explicit deadline-aware forms for bounded host and benchmark
  integration. Device construction now retains eight independent map-callback
  completion slots, replacing the per-readback host channel allocation while
  preserving concurrent readbacks. Readback acquires completion state before
  queue submission; reader and callback ownership quarantine a pending slot
  until both terminate, including poll-error and unwind exits. Excess
  concurrency allocates an unpooled slot before submission instead of
  serializing device work. A bounded one-slot Loom model exhaustively checks
  concurrent reader/callback release, callback completion publication,
  cancellation, overflow, and reuse only after both owners terminate. Retained
  grouped dispatches additionally
  bind fixed buffers, parameters, and launch geometry once, then encode beside
  prepared FFT commands without warm-path Hephaestus allocation or bind-group
  construction.

- [patch] WGPU device acquisition now reports why it failed. Every
  `request_adapter` and `request_device` error was discarded behind
  `if let Ok(...)` and replaced with one generic "No compatible GPU adapter or
  device could be acquired", which hides three distinct causes: the backend
  enumerates no adapter, the adapter rejects the requested features or limits,
  and the operator selected a backend that is not compiled in. The error now
  names each attempted backend, whether it was the hardware or fallback
  adapter, and the backend's own message. The missing diagnostic cost a
  bisection downstream: `coeus-wgpu` set `WGPU_BACKEND=dx12` and its whole GPU
  suite failed at device construction because this workspace builds `wgpu`
  without the `dx12` feature, which the old message could not say.

  Backend selection also now reads `wgpu::Backends::from_env`, the single
  variable wgpu itself consults, instead of testing for `WGPU_BACKENDS` as
  well. Testing for a variable wgpu does not read sent acquisition down the
  operator-selected path while wgpu quietly used its defaults.

- [patch] Re-ground the accelerator book's device, capability, buffer,
  elementwise, reduction, decomposition, backend, and stack chapters against
  the current Hephaestus contracts; remove fabricated API claims and retain
  executable host examples.

- [minor] Add the provider-owned typed f32 3D FDTD contract and WGPU
  velocity/pressure implementation with validated geometry, storage checks, and
  an independent one-step value contract.

- [minor] CUDA now provides all six typed `f64` comparison expressions through
  the provider-owned operation vocabulary, with exact backend CI recorded at
  the merged default head `b34b507`.

### Fixed

- [patch] Split the provider attention contract's shared download assertion
  into a dedicated module, restoring the implementation-file size target at
  merged provider default `4714b8c`.

## [0.19.0] - 2026-08-11

Target release: 0.19.0 (the current workspace version).

### Added

- [minor] Add one statically dispatched mean cross-entropy contract across
  WGPU/Metal, CUDA, and ROCm with provider-resident tensors, shared semantic
  preflight, stable forward probabilities, and additive backward gradients.

- [minor] Metal implements the backend-neutral `ComputeDeviceAcquisition` seam,
  including Metal-only adapter selection, device-preference ordering, optional
  feature intersection, required limits, and bounded multi-device enumeration.
  The shared acquisition and capability types are re-exported from the Metal
  crate root alongside the existing compute seam.

### Fixed

- [patch] WGPU prepared scalar reductions encode empty, singleton-copy, and
  reduction-tree work as mutually exclusive states; direct empty dispatches
  now return without allocating an encoder or submitting an empty command
  buffer.

- [patch] WGPU rank-2 axis-zero reductions use a 64-column tile at the default
  block width, halving workgroups and reducing tree barriers for the measured
  256x256 workload without changing buffers or arithmetic.

- [patch] CUDA device-local copies replace context-wide synchronization with a
  default-stream wait after `cuMemcpyDtoD_v2`, preserving host completion while
  avoiding a whole-context barrier.

- [patch] CUDA zero-sized POD buffers preserve logical element counts without
  issuing zero-byte device allocation or transfer calls.

- [patch] ROCm synchronous device-local copies no longer issue a redundant
  whole-device synchronization after `hipMemcpyDtoD` has completed.

- [patch] ROCm CSR reconstruction routes values, column indices, and row
  pointers through provider-owned host allocation, eliminating three
  initialized host-vector passes before synchronous full-buffer HIP readback.

- [patch] WGPU and Metal non-blocked decomposition paths route 16 full-vector
  host readbacks through provider-owned allocation, eliminating the initialized
  host-vector pass that mapped staging immediately overwrote.

## [0.18.0] - 2026-08-02

### Fixed

- [patch] Bind the `moirai` dependency to its `moirai-runtime` registry package
  identity while retaining the `moirai` Rust crate name, add registry versions
  to every normal path and Git dependency used by publishable packages, and
  align CI's local Mnemosyne patches with the published package identities.

- [patch] WGPU and Metal owned device readback now copy mapped staging bytes
  directly into reserved host result capacity and publish vector length only
  after the synchronous transfer succeeds. Borrowed and owned transfers share
  one staging/map implementation, including explicit zero-sized POD handling.

- [patch] CUDA and ROCm decomposition paths route 53 heap-vector readbacks
  through provider-owned host allocation, eliminating the initialization pass
  that previously zero-filled each vector immediately before a synchronous
  device transfer wholly overwrote it.

- [patch] Accept finite zero learning rates in every stateful-update rule so
  warmup schedules preserve optimizer-state transitions without mutating the
  parameter.

### Breaking

- [arch] `DenseVectorOps` prepared dot and L2-norm handles now use operand
  lifetime generic associated types. CUDA and ROCm implementations borrow the
  fixed device allocations instead of requiring cloneable buffer handles.

- [minor] `ColPivQrHandle` gains the `shape()` accessor returning `(rows,
  cols)` of the factored matrix. The Python `col_piv_qr` binding derives the
  result shapes from the seam instead of reconstructing them from factor-buffer
  lengths on the host.

- [arch] General-eigenvalue device buffers now expose
  `eunomia::Complex<f32>` instead of `num_complex::Complex<f32>`.

- [arch] The new provider-owned 2D Laplacian accepts Aequitas `Length<f32>`
  grid spacing and derives its raw metre-based inverse-square coefficients once
  at parameter construction.

### Migration

- Update `DenseVectorOps` implementations to define `PreparedDot<'a>` and
  `PreparedNorm<'a>` and to return handles borrowing the input buffers. The
  existing WGPU implementation remains source-compatible at call sites; CUDA
  and ROCm now expose `CudaVectorOps` and `RocmVectorOps` for the complete f32
  operation contract.

- Import `eunomia::Complex` for WGPU, CUDA, Metal, and Python complex buffer
  APIs. The layout remains `repr(C)` real/imaginary pairs and is pinned by
  Eunomia 0.4.0 compile-time assertions.
- Pass `LaplacianPolarity::Laplacian` or
  `LaplacianPolarity::NegativeLaplacian` as the final
  `Laplacian2DParams::new` argument.

### Added

- [minor] `ComputeDevice::download_owned` allocates host-owned transfer results
  behind the provider seam while remaining source-compatible for external
  backend implementors through an initialized default. CUDA and ROCm override
  it with failure-atomic synchronous copies into reserved host capacity, and
  their pseudoinverse and matrix-exponential paths no longer zero-fill four
  host vectors immediately before those vectors are wholly overwritten.

- [minor] `StatefulUpdateOps` adds one provider-owned, monomorphized `f32`
  kernel family for SGD, Adam, AdamW, RMSProp, and AdaGrad across WGPU, CUDA,
  ROCm, and Metal. The shared rank-eight planner validates shapes, storage
  spans, writable-layout injectivity, hyperparameters, and pairwise aliasing
  before mutation; provider dispatch remains device-resident and uses borrowed
  buffers without host fallback. One direct Leto differential suite exercises
  every rule across repeated updates, scalar and rank-eight boundaries,
  strided sentinel-backed storage, and failure-atomic rejection.

- [minor] `AttentionOps` defines provider-owned, fallible scaled dot-product
  attention preparation and dispatch over borrowed rank-3 device views. Its
  shared planner validates grouped keep masks, shapes, storage spans, exact
  writable-layout injectivity, aliases, finite scales, and backend address
  limits before mutation. Device-resident parallel preflight uses one shared
  status-code contract and one scalar readback to preserve failure atomicity;
  WGPU, CUDA, ROCm, and Metal retain monomorphized backend kernels without
  downloading operands or silently executing on the host.

- [minor] `ParameterizedUnaryExpr` and `ParameterizedUnaryOps` keep `f32`
  Hardtanh and Threshold bounds, replacement values, and gradients as runtime
  dispatch data across WGPU, CUDA, ROCm, and Metal. One shared exact conformance
  suite covers non-default parameters, kink conventions, strided layouts,
  changed parameters on cached kernels, reversed-bound dialect parity, and
  writable layout and buffer alias rejection.

- [minor] `ConvolutionOps` defines one monomorphized accelerator seam for
  regular and transposed forward/additive-backward operations. Backend-neutral
  planners share Leto's validated parameter vocabulary and reject rank, shape,
  storage, writable-layout aliasing, buffer aliasing, overflow, and
  backend-address-width violations before kernel preparation or mutation.

- [minor] `AxisReductionOps` gives rank-2 axis reductions a device-neutral seam,
  completing the set begun by `DenseVectorOps` and `SparseOperatorOps`. Every
  backend previously exposed `prod_axis_into` and `prepare_reduce_axis_into` as
  free functions over its own device and operand types, so a consumer had to
  bind to one device API to reduce along an axis. The combining operator is a
  type parameter bounded by the implementor's own `Dialect`, keeping one seam
  across backends whose kernels are written in different shader languages.

- [minor] `StridedView<'a, B, N>` pairs a device buffer with a `leto::Layout`
  without naming a backend, so a seam can accept a strided operand generically.
  `WgpuAxisReductionOps` implements the reduction seam for WGPU.

- [minor] `hephaestus-conformance` holds contract clauses generic over
  `ComputeDevice` and the operation seam, so a backend runs them by
  instantiating rather than re-authoring. Of the 112 entry points declared by
  all four backends, only 46 were exercised by all four and six by none; the
  crate exists so a clause added once is executed by every backend from then
  on. Its convolution contract differentially verifies regular/transposed
  forward and additive input/weight gradients across spatial ranks one through
  three for `f32` and `f64`, verifies bias gradients in the rank-one contract,
  and checks alias rejection before mutation.

- [patch] WGPU now covers the typed comparison dispatch entry points
  (`binary_elementwise_typed`, `binary_elementwise_typed_into`, and their
  strided forms), which no backend exercised. These paths carry per-scalar-type
  shader codegen, so `u32`, `i32`, and `f32` are each instantiated. NaN and
  infinity operands are deliberately excluded: WGSL permits implementations to
  assume they are absent, so IEEE ordering is a capability-gated clause rather
  than a universal one.

### Changed

- [patch] Implement the shared `ComputeDeviceCapabilities` seam for Metal by
  delegating limits and optional-feature queries to its Metal-selected WGPU
  context. Metal conformance tests can now capability-gate optional f64 clauses
  through the same provider-owned API as WGPU, CUDA, and ROCm.

- [patch] Gate WGPU and Metal decomposition-seam modules, re-exports, and the
  Metal decomposition conformance target with their existing `decomposition`
  feature. No-default-feature all-target builds no longer compile seam code or
  contracts that import feature-gated decomposition implementations.

- [patch] Reuse WGPU's downloaded matrix backing storage directly for
  host-delegated rank and determinant elimination when the layout is canonical
  C-contiguous at offset zero. This removes one logical-matrix host allocation
  and copy from that path. Strided views still compact into independent
  row-major storage, now without a zero-fill-before-overwrite pass. Arithmetic,
  device transfers, and public APIs are unchanged; no runtime gain is claimed
  without matched measurements.

- [patch] Allocate non-empty ROCm complete-pivot LU and column-pivot QR factor
  matrices through the overwrite-before-read device seam. Each successful
  factorization omits one matrix-sized initialization transfer before its dense
  copy or strided identity kernel assigns every logical element. Pivot,
  status, threshold, empty-output, and decomposition arithmetic contracts are
  unchanged; no runtime gain is claimed without matched hardware measurements.

- [patch] Allocate rank-2 sum, product, minimum, maximum, and mean outputs
  through the overwrite-before-read device seam across WGPU, CUDA, and ROCm,
  with Metal inheriting WGPU. Each non-empty successful CUDA and ROCm call
  omits one initialization transfer of the complete C-contiguous output before
  the axis kernel assigns every logical element. Empty-axis identities/errors,
  arithmetic, layouts, and peak allocation are unchanged; no runtime gain is
  claimed without matched hardware measurements.

- [patch] Allocate non-empty immediate scalar-reduction outputs and private
  prepared intermediates through the overwrite-before-read device seam across
  WGPU, CUDA, and ROCm, with Metal inheriting WGPU. CUDA and ROCm omit one
  initialization transfer per native immediate-reduction pass and per private
  prepared-plan intermediate; CUDA
  also omits the singleton copy destination initialization. Prepared final
  outputs remain initialized because callers may read them before dispatch.
  Empty-input identities remain explicitly uploaded, arithmetic order and peak
  allocation are unchanged, and no runtime gain is claimed without matched
  hardware measurements.

- [patch] Allocate seven reusable blocked-decomposition panel-transfer
  workspaces through the overwrite-before-read device seam. CUDA omits two
  initialization transfers before blocked QR uploads each active reflector
  vector and metadata prefix. WGPU and Metal record the same consumption
  contract while preserving WebGPU's platform-managed initialization.
  ROCm's native whole-device decomposition algorithms have no corresponding
  host-panel workspace. Arithmetic, workspace capacities, and peak allocation
  are unchanged; no runtime gain is claimed without matched measurements.

- [patch] Allocate CUDA and ROCm matrix-properties scratch, rank, and
  determinant outputs through the overwrite-before-read device seam. Each
  validated native call omits one matrix-sized initialization transfer and
  two scalar initialization transfers before its single-thread kernel copies
  every logical element and assigns both outputs. WGPU and Metal behavior,
  row-reduction arithmetic, tolerance semantics, layouts, and peak allocation
  are unchanged; no runtime gain is claimed without matched hardware
  measurements.

- [patch] Allocate non-empty fused map-reduction partials and L2 square-root
  results through the overwrite-before-read device seam. CUDA and ROCm omit
  one workgroup-count-sized initialization transfer per prepared map reduction
  and one scalar initialization operation per immediate L2 norm. Prepared CUDA
  and ROCm L2 handles retain defined zeroed output because `output()` is
  readable before first dispatch and after a failed dispatch; WGPU and Metal
  preserve platform-managed initialization behavior. Empty-input identities,
  arithmetic, layouts, and peak allocation are unchanged; no runtime gain is
  claimed without matched hardware measurements.

- [patch] Allocate ray line-integral results through the
  overwrite-before-read device seam. CUDA and ROCm omit one ray-count-sized
  initialization transfer before the validated one-work-item-per-ray kernel
  writes every output; WGPU and Metal use the same overwrite contract while
  preserving WebGPU's platform-managed initialization behavior. Ray traversal
  arithmetic, field and ray layouts, and peak allocation are unchanged; no
  runtime gain is claimed without matched hardware measurements.

- [patch] WGPU elementwise, scan, full-reduction, and convolution preparation
  share checked pipeline, bind-group, device-identity, and submission helpers.
  Full reduction honors strided scalar output offsets, writes operator
  identities for empty inputs, rejects foreign-device buffers before encoding,
  and surfaces invalid external WGSL expressions as typed errors.

- [patch] Allocate blocked Cholesky, LU, and QR full-matrix startup copies
  through the overwrite-before-read device seam. CUDA and ROCm omit one
  matrix-sized initialization transfer before a dense copy or canonical
  strided identity dispatch overwrites the validated destination extent; WGPU
  and Metal preserve platform-managed initialization behavior. Partial panel,
  reflector, status, rank, threshold, and metadata buffers retain their
  required initialization. Decomposition arithmetic, layouts, and peak
  allocation are unchanged; no runtime gain is claimed without matched
  hardware measurements.

- [patch] Allocate matrix-power base copies and multiplication scratches
  through the overwrite-before-read device seam. CUDA and ROCm omit up to
  three matrix-sized initialization transfers because the strided identity
  copy and canonical matrix multiplication fully write each destination
  before its first read; WGPU and Metal preserve platform-managed
  initialization behavior. Identity, odd-power, strided-input, and non-square
  contracts cover the allocation policy across providers. Arithmetic,
  exponentiation order, layouts, and peak allocation are unchanged; no
  runtime gain is claimed without matched hardware measurements.

- [patch] Initialize native ROCm column-pivoted QR's `Q`, permutation, and
  rank plus complete-pivoted LU's permutations and rank inside their existing
  validation dispatches. This also aligns the validation-kernel parameter ABI
  with the host launch arrays. QR no longer allocates or uploads an `O(rows²)`
  host identity, and both decompositions remove `O(n)` host permutation
  initialization; device allocation and factorization arithmetic are
  unchanged, with no runtime claim absent matched hardware measurements.

- [patch] Construct matrix-power identity results directly in device storage
  through fully assigning WGPU, CUDA, and ROCm kernels, with Metal inheriting
  WGPU. Exponent-zero calls no longer allocate or upload a matrix-sized host
  identity, reducing host peak memory and transfer volume from `O(n²)` to
  `O(1)` while preserving exact integer and floating-point identity values.
  Device allocation and arithmetic are unchanged; no runtime gain is claimed
  without matched hardware measurements.

- [patch] Place WGPU matrix-identity zero and one values in separately aligned
  ranges of one pooled uniform allocation, inherited by Metal. Each non-empty
  identity dispatch now acquires two uniform buffers instead of three while
  preserving trait-defined scalar and vector token layouts. Queue writes,
  bindings, output storage, launch count, and arithmetic are unchanged; no
  runtime gain is claimed without matched hardware measurements.

- [patch] Allocate sparse matrix-vector and sparse matrix-dense-matrix results
  through the overwrite-before-read device seam. CUDA and ROCm omit one
  output-sized initialization transfer before kernels overwrite every row or
  output cell; WGPU and Metal preserve platform-managed initialization
  behavior. Structurally empty CSR rows are explicitly covered and produce
  zero. Caller-owned outputs, arithmetic, sparse layouts, and peak allocation
  are unchanged; no runtime gain is claimed without matched hardware
  measurements.

- [patch] Allocate Kronecker-product, matrix-multiply, and batched-matrix-
  multiply results through the overwrite-before-read device seam. CUDA and
  ROCm omit one output-sized initialization transfer before kernels overwrite
  every contiguous result element; WGPU and Metal preserve platform-managed
  initialization behavior. Caller-owned outputs, arithmetic, layout semantics,
  and peak allocation are unchanged; no runtime gain is claimed without
  matched hardware measurements.

- [patch] Allocate contiguous binary, typed-binary, unary, and scalar strided
  elementwise results through the overwrite-before-read device seam. CUDA and
  ROCm omit one output-sized initialization transfer before kernels overwrite
  every logical result element; WGPU and Metal preserve platform-managed
  initialization behavior. Empty allocations, caller-owned outputs, layout
  semantics, and peak allocation are unchanged; no runtime gain is claimed
  without matched hardware measurements.

- [patch] Allocate non-empty cumulative sum/product and suffix sum/product
  results through the overwrite-before-read device seam. CUDA and ROCm omit
  one output-sized initialization transfer before the scan kernel writes every
  contiguous result element; WGPU and Metal preserve platform-managed
  initialization behavior. Empty allocations and peak allocation are
  unchanged; no runtime gain is claimed without matched hardware measurements.

- [patch] Allocate contiguous binary, typed-binary, unary, and scalar
  elementwise outputs through the overwrite-before-read device seam. CUDA and
  ROCm omit one full output-buffer initialization before kernels overwrite
  every element; this reduces modeled device traffic from four to three
  element transfers for binary operations and from three to two for unary and
  scalar operations. WGPU and Metal preserve their platform-managed
  initialization behavior. Peak allocation is unchanged, and no runtime gain
  is claimed without matched hardware measurements.

- [patch] Reuse the WGPU blocked-QR panel download pipeline, bind group,
  metadata uniform, and staging allocation across retained wide panels while
  keeping the final tail exact-sized and one-shot. Download preparation count
  decreases from five to three at 192×129 and from eight to three at 384×256
  without increasing peak staging. Back-to-back Criterion central estimates
  improve 11.796% and 7.2117%, respectively; the warmed 192×128 direct control
  has no detectable change.

- [patch] Route dense WGPU blocked QR matrices of at most four 32-column
  panels through the canonical host factorization. At 192×128 this removes
  49,664 bytes of device scratch and reduces the matched Criterion median from
  1.2046 ms to 461.24 µs (61.710%); Criterion's central change estimate is
  −62.055%, while the unchanged 70×35 control shows no detectable change.

- [patch] Route dense WGPU blocked QR matrices of at most two 32-column
  panels through the canonical host factorization. This regime has no wide
  GPU trailing update, so one dense download and one `R` upload replace paired
  region gathers, scatter kernels, and 18,432 bytes of device scratch at
  70×35. The matched Criterion median decreases from 353.68 µs to 136.95 µs
  (61.279%); Criterion's central change estimate is −61.887%.

- [minor] Finish the final two WGPU blocked-QR panels after one paired
  readback. The backend-neutral packed-panel operation applies the penultimate
  Householder reflectors to the compact tail without allocation, then both
  final regions return in one submission. Complete `R` and solve contracts
  remain Leto-equivalent across block boundaries. The matched 70×35 Criterion
  median decreases from 516.58 µs to 346.19 µs (32.984%); Criterion's central
  change estimate is −29.612%. Persistent compact scratch is unchanged, while
  the paired map holds one bounded 840-byte transient staging buffer until
  completion.

- [minor] Add unified prepared WGPU scalar- and axis-reduction submission.
  Independent plans share one command encoder and queue submission while
  scalar tree stages retain their dependency boundaries and no scratch buffers
  are added. The matched mixed-batch median decreases from 117.468 µs to
  106.640 µs.

- [patch] Return early from all-no-op prepared WGPU scalar- and axis-reduction
  batches instead of allocating command encoders and submitting empty command
  buffers. Exact empty identities and mixed-batch execution remain unchanged;
  the matched local call-pair median decreases from 27.794 µs to 46 ns.

- [patch] Encode independent prepared WGPU scalar-reduction trees stage-major,
  preserving pass boundaries between dependent stages while sharing each
  batch stage. Mixed singleton and multi-pass contracts preserve exact values
  without additional buffers; the matched eight-reduction local benchmark
  median decreases from 234.206 µs to 100.918 µs.

- [patch] Encode independent prepared WGPU axis-reduction batches in one
  compute pass instead of opening one pass per reduction. Mixed-operation
  contracts preserve output values without additional buffers; the matched
  eight-reduction local benchmark median decreases from 105.092 µs to
  32.250 µs.

- [minor] Add `ComputeDevice::alloc_uninitialized_with_hint` for producers
  that fully overwrite device storage before reading it. CUDA and ROCm avoid
  the redundant memset used by device-local COW replacement; WGPU and Metal
  implement the same contract through their existing allocation substrate.

- [patch] Add a synchronous device-local `ComputeDevice::copy_buffer` seam
  across WGPU, CUDA, ROCm, and Metal so consumers can detach shared device
  storage without a host staging allocation or transfer round-trip.

- [minor] Extend `DenseVectorOps` with caller-owned-output `add_into`,
  `multiply_into`, and `divide_into` operations so the shared f32 vector seam
  covers Leto's dense scalar-slice arithmetic across WGPU, CUDA, ROCm, and
  Metal without result-buffer allocation.

- [minor] Add `MetalVectorOps` for the complete f32 `DenseVectorOps` seam.
  Metal reuses the native-Metal-selected WGPU dispatch bundle and retains the
  prepared reduction allocation contract without extra buffer clones.

- [minor] Add shared `Mish`, `MishGrad`, `Elu`, and `EluGrad` expression
  markers with WGSL, CUDA C++, and HIP C++ forms, exported through WGPU,
  CUDA, ROCm, and Metal. Provider contracts compare forward and gradient
  values with the f32 CPU formulas; Coeus consumer routing remains open.

- [minor] Add `LgammaOp` to the shared unary vocabulary with native CUDA/HIP
  expressions and a WGPU/Metal Lanczos/reflection expression. Coeus routes
  f32 `lgamma` through WGPU, CUDA, ROCm, and Metal with Leto CPU differential
  coverage; provider and consumer CI passed on all four adapterless lanes.

- [minor] Add shared exact `GeluOp` and `GeluGradOp` expression markers for
  WGPU, CUDA, ROCm, and Metal. The forward operation uses the existing
  Abramowitz–Stegun `erf` composition and the gradient uses the analytic normal
  density term; Coeus ROCm/Metal consumer verification passed against the Leto
  CPU oracle in PR #230.

- [minor] Add shared `ErfOp` and `ErfcOp` expression markers for WGPU, CUDA,
  ROCm, and Metal. WGPU uses the existing approximation contract; CUDA and
  HIP use native device intrinsics. Exact-head provider CI passed on WGPU,
  CUDA, ROCm, and Metal; physical-device jobs were skipped. Coeus PR #228
  routes the f32 ROCm and Metal operations through these markers and passes its
  Leto differential contracts on CUDA, ROCm, Metal, and WGPU.

- [minor] Add shared dialect-specific unary math expression markers for the
  unparameterized f32 tangent, inverse/hyperbolic, logarithm/exponential, sign,
  and rounding operations across WGPU, CUDA, ROCm, and Metal.

- [minor] Add scalar-aware equality, inequality, and ordering expression
  markers for f32, i32, and u32 across WGPU, CUDA, ROCm, and Metal, including
  contiguous and strided provider entry points.

- [minor] Add shared dialect-specific ZST markers for ReLU, sigmoid, tanh,
  tanh-GELU, SiLU, and softplus forward and gradient elementwise expressions;
  WGPU, CUDA, ROCm, and Metal export the common vocabulary. Provider CI passed
  the value-semantic f32 contracts on all four backends; Coeus consumer
  routing remains in progress.

- [minor] Add allocated and caller-owned rank-2 `suffix_sum` operations to
  WGPU, CUDA, ROCm, and Metal over the shared reverse `CumSumOp` scan kernel.

- [minor] Complete rank-2 product-axis reduction parity across WGPU, CUDA,
  ROCm, and Metal. Every backend exports allocated and caller-owned
  `prod_axis` forms over the shared `ProdOp` identity contract, including
  strided input validation and multiplicative identities for empty reduced
  axes.

- [patch] Add a standalone Linux WGPU feature-and-contract CI lane covering
  minimal and default surfaces; make CUDA's `decomposition` feature include
  the CUDA substrate required by its decomposition kernels.

- [minor] Export Metal's existing rank-2 `reduce_axis_into` output-buffer
  operation at the crate root, matching WGPU, CUDA, and ROCm with a direct
  CPU-reference contract.

- [minor] Complete blocked complete-pivot LU and blocked column-pivoted QR
  capability parity across WGPU, CUDA, ROCm, and Metal. Each backend exposes
  the same dense C-contiguous validation contract and preserves its existing
  factor, permutation, rank, and host-side solve behavior; provider contracts
  cover dense value parity and typed rejection of transposed, offset, and
  broadcast views.

- [minor] Export Metal's existing generic unary dispatch for the shared fused
  `ExpNegOp` (`exp(-x)`) marker, with CPU and composed-kernel differential
  contracts matching WGPU, CUDA, and ROCm.

- [minor] Add Metal-owned storage-kernel and authored-kernel stream wrappers,
  including grouped sequencing, device copies, prefix copies, and zero fill.
  The wrappers preserve the WGPU, CUDA, and ROCm core contracts while
  delegating real execution through the native Metal-selected WGPU path, with
  value-semantic Metal contracts for storage output and stream ordering.

- [minor] Add Metal-owned fluent rank-2 matrix traits matching the WGPU, CUDA,
  and ROCm product, norm, decomposition, solve, property, and function
  contracts. Metal returns typed Metal buffers and retains the existing shared
  decomposition handles while dispatching through its selected WGPU device.

- [minor] Add Metal seeded `uniform_with_seed` and `normal_with_seed`
  initializers, matching the deterministic real-scalar and const-generic rank
  contract already exposed by WGPU, CUDA, and ROCm. Metal delegates through
  the native Metal-selected WGPU path and returns typed Metal buffers.

- [minor] Complete rank-2 cumulative-product scan convenience parity across
  WGPU, CUDA, ROCm, and Metal. Every backend exposes forward `cumprod` and
  `cumprod_into` plus reverse `suffix_prod` and `suffix_prod_into` over
  strided operands, matching the Leto direction contract; provider contracts
  cover both output forms, both directions, non-contiguous layouts, empty
  inputs, and invalid layouts.

- [minor] Add reusable prepared dot-product and L2-norm plans to CUDA, ROCm,
  and Metal with the WGPU contract as the parity baseline. CUDA and ROCm
  retain fixed map scratch, reduction trees, and scalar outputs; Metal
  delegates through the native WGPU-Metal path. Contracts cover repeated
  dispatch, changed inputs, output identity, empty/non-contiguous layouts,
  and invalid shapes/layouts.

- [minor] Add equivalent CSR sparse products and reusable prepared SpMV/SpMM
  plans with mixed batching across WGPU, CUDA, ROCm, and Metal. CUDA and ROCm
  retain native kernels and validated metadata; Metal delegates through the
  native WGPU-Metal path. Contracts cover repeated dispatch, dense and
  non-contiguous RHS layouts, CPU-reference values, and invalid shapes/layouts.

- [minor] Add reusable prepared rank-2 axis reduction plans for sum, min, max,
  and mean across WGPU, CUDA, ROCm, and Metal. Preparation retains the backend
  pipeline and validated layouts/metadata; repeated and batched dispatches
  preserve non-contiguous, empty-sum, alias, and invalid-width contracts.

- [minor] Add reusable prepared scalar reduction plans for sum, min, and max
  across WGPU, CUDA, ROCm, and Metal. Preparation retains the complete
  device-resident reduction tree, repeated dispatch reuses output storage, and
  batch submission preserves the shared value and block-width contracts.

- [minor] Extend the shared 2D Laplacian stencil contract to CUDA, ROCm, and
  Metal. `Laplacian2DParams`, boundary conditions, and polarity now live in
  `hephaestus-core`; CUDA and HIP execute device-resident native kernels,
  Metal delegates through native WGPU-Metal, and all backend lanes compare
  the boundary and polarity results with the Leto CPU reference.

- [minor] Extend the shared volume ray-integral contract to CUDA, ROCm, and
  Metal. `FieldGeometry` and `RAY_STRIDE` now live in `hephaestus-core`;
  CUDA and HIP keep field/ray storage device-resident with native midpoint
  trilinear kernels, Metal delegates through native WGPU-Metal, and the
  focused contracts plus required-device CI lanes cover the common validation
  and analytical value cases.

- [patch] Add the macOS Metal verification lane for the existing
  `hephaestus-metal` backend. The crate remains a typed WGPU-backed adapter
  configured with native `wgpu::Backends::METAL`; its required-device contract
  tests now fail when CI cannot acquire Metal instead of silently skipping.
  The workflow checks minimal/default feature builds, warning-denied Clippy,
  Nextest, doctests, and rustdoc.

- [minor] Re-export the shared unary and binary elementwise operation markers
  from the ROCm crate root, matching the CUDA and WGPU public surfaces.

- [minor] Add ROCm fluent matrix traits matching the CUDA/WGPU public contract:
  operand conversion, products, norms, properties, solves, matrix functions,
  and decomposition with the `decomposition` feature. Trait calls delegate to
  the existing validated ROCm operation families and preserve typed buffers.

- [minor] Make ROCm pseudoinverse and matrix-exponential APIs available with
  the base backend feature. ROCm uses the shared Leto provider boundary and
  uploads typed results; contracts cover closed forms, rectangular and
  rank-deficient Moore–Penrose behavior, general matrix exponentials, empty
  inputs, and invalid/non-finite cases.

- [minor] Extend the optional ROCm `decomposition` feature with the common
  Hessenberg and real Schur surfaces. ROCm uploads shared Leto Q/H and Q/T
  factors into typed buffers; contracts cover orthogonality, reconstruction,
  Hessenberg/quasi-triangular structure, spectra, empty inputs, and invalid
  square/non-finite cases.

- [minor] Extend the optional ROCm `decomposition` feature with symmetric
  Jacobi eigenpairs/eigenvalues and general complex eigenvalues. Shared Leto
  results are uploaded into typed ROCm f32 and complex buffers; contracts cover
  symmetric eigen reconstruction, complex spectra, empty inputs, and invalid
  square/symmetry/non-finite cases.

- [minor] Extend the optional ROCm `decomposition` feature with the common UDU
  and Bunch–Kaufman surfaces. ROCm uploads the shared Leto U/D and
  L/D/permutation factors into typed buffers; contracts cover symmetric
  indefinite reconstruction, solve/determinant/inverse behavior, pivot
  permutations, empty inputs, and invalid symmetry/shape cases.

- [minor] Extend the optional ROCm `decomposition` feature with the common
  bidiagonalization and SVD surfaces. The shared Leto provider computes the
  factors, which ROCm uploads into typed U/B/V and U/V/singular-value buffers;
  contract tests cover tall, empty, rank-deficient, reconstruction, and invalid
  shape cases in the hosted feature matrix.

- [minor] Extend the optional ROCm `decomposition` feature with HIP
  complete-pivot LU and column-pivoted QR. Device factors, permutations, rank,
  and Q/R buffers are exposed through the common CUDA/WGPU surfaces, while
  scalar solve, inverse, determinant, and least-squares methods retain the
  established host-side contract. CI covers the new feature combination and
  value-semantic pivot/rank cases.

- [minor] Extend the optional ROCm `decomposition` feature with HIP LU partial
  pivoting and Householder QR factorization. Device buffers retain packed
  factors while the common solve, determinant, inverse, and least-squares
  contracts are preserved; strided and dense blocked validation match CUDA and
  WGPU. CI now compiles and tests both ROCm decomposition feature combinations.

- [minor] Add the optional ROCm `decomposition` feature with HIP Cholesky
  factorization, dense blocked-entry validation, strided-input materialization,
  and the common device-factor/solve/determinant/inverse contract. CI now
  builds, lints, tests, documents, and rustdocs the ROCm decomposition feature.

- [minor] Extend ROCm parity with device-resident CSR sparse matrices and
  HIP SpMV/SpMM kernels. CSR metadata remains in typed ROCm buffers, multi-RHS
  SpMV reuses the sparse-dense kernel, and contracts cover round-trip storage,
  vector products, dense RHS products, reused outputs, and shape rejection.

- [minor] Implement ROCm's backend-neutral multi-storage kernel contracts with
  typed HIP pointer bindings, POD parameter blocks, pre-launch layout checks,
  real module dispatch, and value-semantic binary-kernel coverage.

- [minor] Implement ROCm authored-kernel `KernelDevice` and `CommandStream`
  contracts, including grouped sequencing, ordered HIP module launches,
  device-to-device copies, prefix copies, byte fills, and value-semantic
  dispatch/copy/fill coverage.

- [minor] Extend ROCm parity with seeded uniform and normal initializers.
  Random values are generated deterministically by the shared `leto-ops`
  contract and uploaded to typed ROCm buffers, matching the explicit
  host-delegated CUDA and WGPU APIs. Contracts cover deterministic repeated
  seeds, uniform bounds, and non-degenerate normal samples.

- [minor] Extend ROCm parity with HIP matrix rank estimation and determinant
  calculation over strided rank-2 inputs. One device-resident Gaussian
  elimination kernel shares layout validation with CUDA and WGPU, supports a
  relative tolerance for rank, returns zero for singular determinants, and is
  covered by CPU differential contracts for strided, tolerance-boundary,
  singular, and non-square inputs.

- [minor] Extend ROCm parity with HIP module-launched matrix powers over
  strided rank-2 inputs. Exponentiation by squaring copies non-contiguous
  inputs through the native strided identity kernel, reuses tiled matrix
  multiplication for device-resident products, returns an identity for
  exponent zero, and is covered by CPU differential contracts for shear,
  strided, and non-square inputs.

- [minor] Extend ROCm parity with rank-≤4 HIP strided binary, unary, and
  scalar elementwise operations. One packed metadata/decode contract covers
  Leto transposed, sliced, and broadcast views; allocating and caller-owned
  forms validate storage, offsets, signed strides, output aliasing, and
  zero-stride output races against CPU differential contracts.

- [minor] Extend ROCm parity with HIP module-launched strided Kronecker
  products. `kron` and caller-owned `kron_into` preserve shared rank-2 layout,
  storage, output-shape, zero-stride, and alias validation and are covered by
  CPU differential contracts for non-contiguous inputs, strided output, and
  invalid contracts.

- [minor] Extend ROCm parity with HIP module-launched strided dot products,
  traces, and L1/L2/max norms. One shared rank-four map-reduction metadata
  contract covers transposed, sliced, and diagonal views; the contract suite
  compares all five operations with CPU values and rejects invalid shapes.

- [minor] Extend ROCm parity with HIP module-launched tiled rank-2 matrix
  multiplication. The `matmul` and caller-owned `matmul_into` APIs preserve
  shared strided layout, storage, shape, and alias validation and are covered
  by CPU differential contracts across 16×16 tile boundaries.

- [minor] Extend ROCm matrix multiplication with grid-z dispatched batched
  products, singleton-batch broadcasting, checked batch strides, and one
  caller-owned output contract across the HIP grid-z limit.

- [minor] Extend ROCm parity with HIP module-launched rank-2 forward/reverse
  scans over shared Leto layouts. The tiled kernels cover cumulative sum and
  product, use the shared axis-scan planner for shape, stride, storage, and
  alias validation, and are covered by CPU differential contracts across axes,
  directions, long lines, and invalid output layouts.

- [minor] Extend ROCm reduction parity with rank-2 axis sum/min/max/mean
  operations over shared Leto layouts. The HIP kernels consume the shared
  axis planner for shape, stride, storage, alias, and empty-axis validation and
  are covered by CPU differential contracts for both axes and invalid layouts.

- [minor] Extend the ROCm backend with hipRTC/module-launched contiguous
  sum/min/max reductions. The multi-pass HIP tree keeps partial buffers on the
  device, returns typed identities for empty inputs, and is covered by CPU
  differential contracts for trailing-width, min, max, and invalid-width
  behavior; axis reductions and other operator families remain separate.

- [minor] Extend the ROCm backend with the shared `HipC` kernel dialect and
  real hipRTC/module-launched binary, unary, and scalar elementwise operations.
  The ROCm contract suite covers CPU-reference values, trailing workgroup
  coverage, output-alias rejection, and invalid lengths; the remaining CUDA
  and WGPU operator families remain separate parity increments.

- [arch] Add the Linux `hephaestus-rocm` backend. Its optional `rocm` feature
  maps HIP device acquisition, typed device buffers, zeroed allocation,
  host/device transfer, subrange writes, synchronization, driver-backed
  capabilities, and Themis topology onto the shared Hephaestus contracts.
  ROCm operator kernels remain a follow-up increment; the default build has no
  ROCm linkage and reports typed backend unavailability.

- [minor] `hephaestus-wgpu` adds fixed-buffer `prepare_dot` and
  `prepare_norm_l2` dispatch. Prepared operations reuse pipelines, bind groups,
  metadata, reduction scratch, and scalar outputs; L2 map, reduction, and
  square-root passes share one command-buffer submission. One-shot dot and L2
  norm delegate to the same canonical prepared machinery.

- [patch] GitHub Releases tagged `hephaestus-python-v<version>` now build,
  install, attest, and attach locked CPython 3.9–3.13 wheels for Linux, Windows,
  and macOS, then publish the exact wheel set to PyPI through OIDC.
- [patch] `hephaestus-python` wheels now use the CUDA crate's explicit
  unavailable backend so Linux, Windows, and macOS artifacts build without a
  host CUDA toolkit. Source builds enable native CUDA with `--features cuda`;
  WGPU remains enabled in published wheels.

- [arch] `hephaestus-wgpu` now derives its Laplacian parameter block from
  Leto's typed grid, boundary, spacing, and polarity contract. The duplicate
  local boundary enum and CPU test stencil are removed; differential tests use
  Leto Ops as the CPU provider.
- [patch] Compile CUDA pinned host staging and decomposition pipeline keys only
  when the decomposition feature is enabled, keeping the CUDA-only feature
  combination warning-clean.
- [patch] Advance Aequitas to the merged thermal-diffusivity revision so
  Hephaestus stencil quantities retain one type identity with Proteus-enabled
  consumers.
- [patch] Advance the same Aequitas source identity to the reciprocal
  temperature-dimension revision used by Proteus temperature constitutive
  laws, preventing duplicate Aequitas packages in shared consumer graphs.
- [patch] Advance Aequitas to the merged biological-response quantity revision
  so Asclepius-enabled GPU consumers retain one dimensional type identity.
- [patch] Synchronize the supply-chain source allowlist to the reviewed Git
  providers already present in the reproducible lockfile.
- [patch] Advance the reproducible provider closure to Eunomia 0.6.0, Hermes
  0.4.0, and Leto 0.39.0. This removes the obsolete raw-half SIMD dependency
  while preserving all backend contracts.
- WGPU and CUDA upload Leto's Eunomia eigenvalue vectors directly. The Python
  NumPy boundary constructs its result from the same downloaded vector,
  removing both field-wise conversions and the second allocation.
- Commit the workspace dependency lock so the PyO3 artifact and GPU providers
  resolve the reviewed Eunomia 0.4.0 default commit reproducibly, including its
  canonical round-to-nearest-even sub-byte conversion kernel.

- [patch] Remove the obsolete CPU reference dependencies from Hephaestus
  tests and comparative benches. WGPU and CUDA comparisons now use Leto/Leto
  Ops for CPU values and retain real provider measurements for elementwise,
  reduction, and matrix-product operations. The Python `numpy` bridge remains
  only at the external FFI representation boundary.

- [patch] Typed device acquisition now preserves WGPU's full downlevel limit
  baseline when converting `DeviceLimits`. Raising a mapped limit no longer
  accidentally restores stricter ordinary-default requirements for unmapped
  WGPU limits.

- [minor] `WgpuDevice::downlevel_device_limits` exposes WGPU's downlevel
  acquisition baseline through the backend-neutral `DeviceLimits` vocabulary.
  Consumers retain downlevel adapter compatibility while changing only the
  limits their kernels require, without importing WGPU limits.

- [minor] `WgpuDevice` now acquires devices with a required
  `DeviceFeature` set through the Hephaestus vocabulary. Consumers can require
  `ShaderF16` without importing WGPU or Pollster; unavailable adapters return
  the existing typed acquisition failure rather than silently dropping it.

- [minor] `CommandStream` now owns bounded prefix copies as a typed provider
  operation. WGPU and CUDA preserve the destination suffix, removing the last
  raw-device copy requirement for multilevel transform kernels.

- [minor] Direct Leto, Mnemosyne, Moirai, and Themis requirements now use the
  providers' default sources with no revision or workspace patch override.
  Every published package declares Rust 1.95, the actual minimum supported by
  the resolved Leto, Mnemosyne, and Moirai graph.

- [minor] Axis scans now dispatch one workgroup/block per scan line and use
  provider-owned shared-memory tiles on WGPU and CUDA. Contiguous lane chunks
  and an ordered chunk-prefix fold preserve associative scan semantics while
  making floating-point reassociation explicit in ADR 0009 and its derived
  tolerance policy. Core, WGPU, and CUDA value-semantic contracts cover
  lines longer than the configured block width.

- [patch] CUDA driver initialization is memoized and Windows context
  creation/bind is serialized at the provider boundary. Concurrent device
  acquisition now preserves typed failures and passes the full real-device
  concurrency contract without changing transfer/kernel concurrency.

### Breaking

- The minimum Rust version is 1.95. Rust 1.94.1 and earlier reject the
  resolved provider graph during dependency resolution.
- The provider-owned WGPU ABI advances from 26.0.1 to 30.0.0. Push constants
  become immediate data, descriptor construction and polling use WGPU 30's
  native contracts, and all public WGPU identities change with the provider.
- `WgpuDevice::new` is infallible again. Mnemosyne 0.4.0 removes the invalid
  raw-pointer WGPU allocator contract, so wrapping an owned device/queue pair
  has no process-global registration failure.
- WGPU allocation accepts only the abstract `MemoryTier::Device`. HostPinned,
  Dram, and other concrete tier requests return `AllocationFailed` because
  WGPU does not guarantee those physical placement properties.

### Migration

- Upgrade the consumer toolchain to Rust 1.95 before updating Hephaestus.
- Remove `?` or callback-registration error handling from
  `WgpuDevice::new(device, queue)` call sites. Request `Device` placement and
  use provider-owned upload/download staging for host transfers.

### Changed

- The Python boundary advances to PyO3 0.29.0 and rust-numpy 0.29.0, closing
  RUSTSEC-2025-0020 and RUSTSEC-2026-0177 without advisory exceptions.
- [patch] Updated the declared Themis dependency from the obsolete 0.6 revision
  to the exact current 0.10 revision and removed the non-transitive local patch.
  Downstream workspaces can now resolve one Themis 0.10 provider identity.

- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` [minor]: completed
  KS-5 reduction planner parity. Axis-reduction metadata packing,
  shape/stride/output/alias validation, scalar reduction width validation, and
  scalar pass-depth planning now live in `hephaestus_core::reduction`; WGPU and
  CUDA keep only dialect shader generation, buffer ownership, and launch
  mechanics. Evidence: `cargo fmt -p hephaestus-core -p hephaestus-wgpu -p
  hephaestus-cuda --check`, `cargo check -p hephaestus-core`, `cargo check -p
  hephaestus-cuda --no-default-features`, `cargo check -p hephaestus-wgpu`,
  `cargo check -p hephaestus-cuda`, `cargo nextest run -p hephaestus-core
  reduction` (6/6), `cargo nextest run -p hephaestus-cuda --no-default-features
  reduction` (4/4), `cargo nextest run -p hephaestus-cuda reduction` (4/4),
  `cargo nextest run -p hephaestus-wgpu reduction` (5/5), and `cargo clippy -p
  hephaestus-core -p hephaestus-wgpu -p hephaestus-cuda --all-targets
  --no-deps -- -D warnings`.
- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` [minor]: hoisted the
  duplicated axis-scan host orchestration (`ScanDirection`, `AxisScanMeta`,
  validation, metadata packing, workgroup count) into
  `hephaestus_core::scan::plan_axis_scan`, a backend-neutral SSOT. Both backends
  call it and keep only their dialect shader and raw dispatch (net -212 lines
  across the two scan modules). Adds a std-only `leto` dependency to
  `hephaestus-core` (ADR-0001's backend-agnostic layout vocabulary; core stays
  GPU-free). Behavior preserved — the differential-vs-leto scan tests pass
  unchanged (wgpu 129/129, cuda 102/103).

- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` [minor]: hoisted the
  decomposition operand validators (`validate_square`, dense-C-contiguous
  operand check) into `hephaestus_core::domain::decomposition`
  (`validate_square_operand`, `require_dense_operand`); each backend's
  `decomposition/validate.rs` becomes a thin adapter. Removes the last
  duplicated copy of the dense-operand OOB guard body. All 88 decomposition
  tests (incl. the adversarial dense-operand cases) pass unchanged.

### Fixed

- [patch] CUDA build guidance now requires both `LIBCLANG_PATH` and a prepended
  MinGW LLVM `bin` directory on `PATH`. This restores bindgen generation for
  the CUDA comparative benchmark on the current host, whose UCRT LLVM
  distribution cannot load as a Bindgen library.

- `hephaestus-core` / `hephaestus-wgpu` [patch]: logical typed buffer lengths
  no longer need a four-byte byte size. WGPU now owns the minimal physical
  storage and transfer padding, zero-filling only the trailing bytes while
  upload, full-buffer write, and download preserve the exact logical values.

- `hephaestus-cuda` / `hephaestus-wgpu` [patch]: empty decomposition results
  retain their actual dimensions and algebraic identities instead of storing a
  synthetic singular 1x1 Leto factorization. In particular, the determinant of
  the empty full-pivot LU factorization is the empty product `1`, and a tall
  `m x 0` QR/bidiagonalization exposes the real `m x m` identity factor.

- The local Atlas graph now resolves Mnemosyne 0.4.0 coherently through Leto,
  Moirai, and Hephaestus. The obsolete WGPU callback/backend dependencies,
  global mapped-buffer registry, first-device coupling, and raw staging pointer
  owner are removed.

- `hephaestus-cuda` / `hephaestus-wgpu` [patch]: restored all-targets
  compilation after Leto general-eigenvalue APIs returned `leto::Complex<f32>`
  while Hephaestus device buffers and comparative benchmarks use
  `num_complex::Complex<f32>`. CUDA eigenvalue upload and WGPU comparative
  reference checks now convert through explicit value-semantic real/imaginary
  field mapping.

- `hephaestus-cuda` [patch]: reconciled the Stage 1 CUDA substrate with ADR
  0001. Device acquisition, context binding, device allocation, typed
  `CudaBuffer<T>` ownership, upload/download/subrange transfers, kernel module
  unload, and buffer release now route through cuda-oxide driver bindings.
  Buffers use `CUdeviceptr` with `PhantomData<T>` and retain their cuda-oxide
  context so destruction binds the owning context before `cuMemFree_v2`. This
  replaces the previous managed-memory allocation path. CUDA allocation hints
  now resolve to one explicit non-managed primary-buffer tier: allocatable
  hints record `MemoryTier::Device`, budget-only tiers are rejected, and
  `MappablePrimaryBuffers` is false. This removes the managed-memory path
  behind the former WDDM `STATUS_IN_PAGE_ERROR` compute aborts. The
  blocked-decomposition region helper uses row-wise 1D copies instead of
  cuda-oxide 0.4.0's Windows-incompatible `CUDA_MEMCPY2D` layout. Evidence:
  `cargo fmt -p
  hephaestus-cuda --check`, `cargo check -p hephaestus-cuda`, `cargo check -p
  hephaestus-cuda --no-default-features`, both default and no-default
  `cargo clippy -p hephaestus-cuda --all-targets --no-deps -- -D warnings`,
  `cargo nextest run -p hephaestus-cuda` passes 105/105 on live CUDA, `cargo
  nextest run -p hephaestus-cuda --no-default-features` passes 60/60 via
  skip-without-driver contracts, `cargo test --doc -p hephaestus-cuda` passes
  0 doctests, and `cargo doc -p hephaestus-cuda --no-deps` passes. Build note:
  cuda-oxide 0.4.0's build script links `cuda.lib`, so the repo config supplies
  `CUDA_LIB_PATH` for the default CUDA feature. Current residual tracking is
  limited to the documented concurrent-device-acquisition case; `cargo nextest
  run -p hephaestus-cuda concurrent_device_acquisition_is_safe` passes 1/1 on
  the current live-CUDA host.

- `hephaestus-cuda` [patch]: resolved the WDDM `STATUS_IN_PAGE_ERROR`
  (`0xc0000006`) managed-memory kernel-launch aborts on Windows.
  Root-caused by experiment (correcting the earlier placement-advice
  hypothesis): WDDM does not support concurrent host/device access to
  `cuMemAllocManaged` ranges, so a host allocation issued while a kernel is in
  flight on the null stream — the next intermediate buffer in multi-pass
  reductions and map-then-reduce (dot/norm/trace) — faults. A Windows-gated
  `cuCtxSynchronize` after each `cuLaunchKernel` drains the context before the
  next host managed-memory access. The backend is already null-stream-serial,
  so throughput is unchanged and this also attributes async kernel faults to
  the launching operation; Linux/UVM keeps launches asynchronous. Evidence:
  `cargo nextest run -p hephaestus-cuda reduction_sum_matches_cpu_reference
  reduction_min_max_matches_cpu_reference reduction_width_is_part_of_dispatch_contract
  reduction_axis_reduction_generic_matches_cpu linalg_dot_matches_cpu_reference
  linalg_trace_matches_cpu_reference linalg_norms_match_cpu_reference
  hessenberg_reconstructs_and_preserves_similarity_invariants
  non_default_block_width_produces_identical_results` passes 9/9 on live
  hardware.

- `hephaestus-wgpu` / `hephaestus-cuda` [patch]: the blocked decomposition
  entry points (`cholesky_decompose_blocked`, `lu_decompose_blocked`,
  `qr_decompose_blocked`) now enforce a dense C-contiguous zero-offset
  operand (`validate_dense_operand`, typed `DispatchFailed`) before their
  raw whole-matrix startup copies. Previously a transposed/offset view
  computed from the wrong elements, and a broadcast (zero-stride) layout —
  whose validated storage extent is smaller than rows·cols — made the CUDA
  `cuMemcpyDtoD_v2` read past the allocation. SAFETY/inline comments at the
  copy sites now cite the check. Evidence: six new adversarial layout tests
  (transposed/offset/broadcast × both backends) pass on live hardware; full
  suites regression-free.

## [0.11.0] - 2026-07-02

ADR-0004 kernel-seam release (atlas `docs/adr/0004-hephaestus-kernel-seam.md`;
audit `docs/audit/2026-07-02-hephaestus-gpu-substrate-audit.md`). Pre-1.0
breaking minor per the versioning policy.

### Breaking

- Per-backend shader-op and scalar traits are removed: `WgslScalar`,
  `CudaScalar`, `UnaryWgslOp`/`UnaryCudaOp`, `BinaryWgslOp`/`BinaryCudaOp`,
  `ReductionWgslOp`/`ReductionCudaOp`, `ScanWgslOp`/`ScanCudaOp`,
  `ReductionIdentity`, `ScanIdentity`. One dialect-parameterized vocabulary
  in `hephaestus-core` replaces them.
- `ComputeDevice` gained required methods (`synchronize`, capability
  surface); external implementors must add them.

### Migration

- Bounds: `T: WgslScalar` → `T: DialectScalar<Wgsl>`; `T: CudaScalar` →
  `T: DialectScalar<CudaC>`; `Op: UnaryWgslOp`/`UnaryCudaOp` →
  `Op: UnaryExpr<Wgsl>`/`UnaryExpr<CudaC>` (same for Binary); reduction/scan
  ops bind `CombineExpr<L>`, identities bind `OpIdentity<Op> +
  IdentityToken<Op, L>`.
- Consts: `WGSL_TYPE`/`CUDA_TYPE` → `TYPE_TOKEN`; `WGSL_EXPR`/`CUDA_EXPR` →
  `EXPR`; `WGSL_IDENTITY`/`CUDA_IDENTITY` → `TOKEN` (literals unchanged).
- Op marker ZST import paths are unchanged (re-exported from the same
  backend modules); CUDA gains `ExpNegOp`.
- Consumer-authored kernels: implement `KernelInterface` +
  `KernelSource<L>` and dispatch via `KernelDevice::prepare`/`dispatch` or
  a `CommandStream` — see helios `GpuAttenuationMapper` for the canonical
  consumer example.

### Fixed

- `hephaestus-cuda` [patch]: kernel launches and module loads now bind the
  device context first (single `launch_kernel` SSOT) — launches from
  non-acquiring threads previously ran against the wrong or no CUDA
  context. Failed NVRTC compiles are no longer cached (transient driver
  failures no longer poison a kernel key); `SafeCachedKernel::drop` binds
  the owning context before `cuModuleUnload`; NVRTC log/PTX/destroy return
  codes are checked; stub-mode launch paths surface a typed
  `AdapterUnavailable` instead of silently succeeding.
- `hephaestus-wgpu` [patch]: `HostPinned` placement is rejected with a
  typed error on any device other than the registered staging device
  (mapped buffers belong to the creating `wgpu::Device`); uniform pool
  count raised 8→32 (2/shard starved three-uniform ops into perpetual
  reallocation); staging pool byte ceiling raised 64→512 MiB so volumetric
  readbacks pool; `prepared_axis_reduction` no longer leaks its pooled
  uniform; unary/binary storage-kernel dispatch uses pooled uniforms;
  `pinv`/`matexp` docs state their host-delegated contract.

### Performance

- `hephaestus-wgpu`/`hephaestus-cuda` [patch]: axis scan rewritten from
  O(N·L) to O(N) (one thread per scan line, combine order preserved —
  bitwise-identical results). Bench: 512x4096 f32 axis-1 cumsum
  6.07 ms → 2.29 ms (2.65x). Follow-up KS-5b files the tiled
  shared-memory variant with its derived reordering tolerance.
- `hephaestus-wgpu` [patch]: `dot`/`norm_l2`/`norm_max` fused into the
  map-reduction first pass (temp-buffer paths deleted; one less N-element
  allocation, 2N·4 B less bandwidth, one less dispatch per call).

### Changed

- `hephaestus-cuda` [patch]: repaired `--no-default-features` feature hygiene
  by making `leto-ops` a real dependency for modules that already require it
  outside `decomposition`, declaring the comparative benchmark's decomposition
  requirement, and compiling decomposition-only test helpers only with that
  feature. Evidence: `cargo check -p hephaestus-cuda --no-default-features` and
  `cargo clippy -p hephaestus-cuda --no-default-features --all-targets
  --no-deps -- -D warnings` pass.

- `hephaestus-wgpu` [patch]: completed the remaining WGPU call-site migration
  away from deleted backend-local shader traits. Linalg, random, sparse, scan
  exports, and crate exports now use shared `hephaestus_core` dialect traits
  (`DialectScalar`, `UnaryExpr`, `BinaryExpr`, `CombineExpr`, `IdentityToken`,
  `OpIdentity`) instead of `WgslScalar`/operation-specific aliases. Evidence:
  stale-name source audit is clean, `cargo check -p hephaestus-wgpu` passes,
  and `cargo clippy -p hephaestus-wgpu --all-targets --no-deps -- -D warnings`
  passes.

- `hephaestus-wgpu` [patch]: removed a stale storage-kernel `DeviceExt` import
  so downstream provider builds no longer report the unused-import warning.
  Evidence: `cargo check -p hephaestus-wgpu` passes.

### Added

- `hephaestus-wgpu` [minor]: added provider-owned 2D Laplacian stencil
  (`Laplacian2DKernel`, `Laplacian2DParams`, `BoundaryCondition`) under the
  new `application::stencil` module. The WGSL source and dispatch machinery
  now live in Hephaestus; `cfd-core` is a thin typed consumer. Includes
  Dirichlet, Neumann, and periodic boundary conditions and differential
  contract tests against a CPU reference.

- `hephaestus-core` [minor]: added `HephaestusError::InvalidConfiguration`
  for typed rejection of invalid kernel/dispatch parameters.

- `hephaestus-core` / `hephaestus-cuda` [minor]: implemented
  `ComputeDeviceCapabilities` for the CUDA provider without fabricating
  WGPU-only limits. CUDA now snapshots driver-backed limits from
  `cuDeviceGetAttribute` / `cuMemGetInfo_v2`, reports no per-shader-stage
  storage-buffer slot limit (`None`) because CUDA authored kernels use flat
  arguments, and the no-CUDA stub remains uninhabited for capability queries.
  Evidence: `cargo fmt -p hephaestus-core -p hephaestus-wgpu -p
  hephaestus-cuda --check`, `cargo check -p hephaestus-core`, `cargo check -p
  hephaestus-wgpu`, `cargo check -p hephaestus-cuda`, `cargo check -p
  hephaestus-cuda --no-default-features`, `cargo clippy -p hephaestus-core -p
  hephaestus-wgpu -p hephaestus-cuda --all-targets --no-deps -- -D warnings`,
  `cargo clippy -p hephaestus-cuda --no-default-features --all-targets
  --no-deps -- -D warnings`, `cargo nextest run -p hephaestus-cuda
  device_capabilities_are_driver_backed` (1/1), `cargo nextest run -p
  hephaestus-cuda --no-default-features device_capabilities_are_driver_backed`
  (1/1), downstream `cargo check -p kwavers-gpu --features gpu`, `cargo
  clippy -p kwavers-gpu --features gpu --all-targets --no-deps -- -D
  warnings`, `cargo nextest run -p kwavers-gpu --features gpu backend` (31/31),
  `cargo nextest run -p kwavers-gpu --features gpu multi_gpu` (3/3), and
  `cargo nextest run -p kwavers --features gpu --test gpu_device_tests` (9/9)
  pass.

- `hephaestus-core` / `hephaestus-wgpu` [minor]: added
  `ComputeDeviceCapabilities` as the backend-neutral trait seam for enabled
  device limits and optional feature checks, plus a WGPU constructor that
  accepts `DeviceFeature` and `DeviceLimits` without exposing WGPU descriptors
  to consumers. Driver: Kwavers `WGPUContext` and `CoreGpuContext` now store a
  generic `D: ComputeDeviceCapabilities`, with WGPU only as the current default
  acquisition backend. Evidence: `cargo fmt -p hephaestus-core -p
  hephaestus-wgpu --check`, `cargo check -p hephaestus-core`, `cargo check -p
  hephaestus-wgpu`, `cargo clippy -p hephaestus-core -p hephaestus-wgpu
  --all-targets --no-deps -- -D warnings`, downstream `cargo fmt -p
  kwavers-gpu --check`, `cargo check -p kwavers-gpu --features gpu`, `cargo
  clippy -p kwavers-gpu --features gpu --all-targets --no-deps -- -D
  warnings`, `cargo nextest run -p kwavers-gpu --features gpu backend` (31/31),
  and `cargo nextest run -p kwavers-gpu --features gpu multi_gpu` (3/3) pass.
  Follow-up on 2026-07-03 implemented the CUDA capability trait with
  driver-backed limits and `None` for WGPU-only storage-binding slots.

- `hephaestus-core` / `hephaestus-wgpu` [minor]: added backend-neutral
  `DeviceFeature` and `DeviceLimits` plus WGPU provider methods for
  feature-support checks and enabled compute limits. Also added a
  `DeviceFeature`-based acquisition constructor so consumers can request
  optional features without naming WGPU flags. Driver: Kwavers removed public
  `wgpu::Features` / `wgpu::Limits` from `GpuDevice` capability reporting.
  Evidence: `cargo fmt -p hephaestus-core -p hephaestus-wgpu --check`, `cargo
  check -p hephaestus-core`, `cargo check -p hephaestus-wgpu`, `cargo clippy -p
  hephaestus-core -p hephaestus-wgpu --all-targets --no-deps -- -D warnings`,
  downstream `cargo check -p kwavers-gpu --features gpu`, `cargo check -p
  kwavers --features gpu --test gpu_device_tests`, `cargo clippy -p
  kwavers-gpu --features gpu --all-targets --no-deps -- -D warnings`, and
  `cargo nextest run -p kwavers --features gpu --test gpu_device_tests` pass
  (9/9).

- `hephaestus-core` / `hephaestus-wgpu` [minor]: added backend-neutral
  `DevicePreference` for GPU acquisition policy and WGPU provider constructors
  that map it to the concrete WGPU adapter preference at the backend boundary.
  Driver: Kwavers removed public `wgpu::PowerPreference` from `GpuDevice` and
  PSTD/beamforming acquisition call sites. Evidence: `cargo fmt -p
  hephaestus-core -p hephaestus-wgpu --check`, `cargo check -p
  hephaestus-core`, `cargo check -p hephaestus-wgpu`, `cargo clippy -p
  hephaestus-core -p hephaestus-wgpu --all-targets --no-deps -- -D warnings`,
  downstream `cargo check -p kwavers-gpu --features gpu`, `cargo check -p
  kwavers-analysis --features gpu`, `cargo check -p kwavers --features gpu
  --test gpu_device_tests`, and focused downstream nextest runs pass.

- `hephaestus-wgpu` [patch]: added provider-owned `features()` and `limits()`
  accessors so downstream crates can report WGPU capability metadata without
  borrowing raw device handles. Driver: Kwavers backend contexts removed public
  raw `wgpu::Device`/`wgpu::Queue` accessors while preserving capability
  reporting. Evidence: `cargo fmt -p hephaestus-wgpu --check`, `cargo check -p
  hephaestus-wgpu`, `cargo clippy -p hephaestus-wgpu --all-targets --no-deps
  -- -D warnings`, downstream `cargo check -p kwavers-gpu --features gpu`,
  `cargo clippy -p kwavers-gpu --features gpu --all-targets --no-deps --
  -D warnings`, and `cargo nextest run -p kwavers-gpu --features gpu backend
  device multi_gpu` pass (34/34).

- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` /
  `hephaestus-metal` [minor]: added `ComputeDevice::write_sub_buffer` as the
  backend-neutral typed partial host-to-device transfer seam. WGPU and CUDA
  delegate to their concrete checked subrange transfer implementations, Metal
  delegates through its wrapped WGPU provider, and the CUDA-unavailable stub
  preserves the typed unavailable error. Evidence: `cargo fmt -p
  hephaestus-core -p hephaestus-wgpu -p hephaestus-cuda -p hephaestus-metal
  --check`, `cargo check -p hephaestus-core -p hephaestus-wgpu -p
  hephaestus-cuda -p hephaestus-metal --all-targets --no-default-features`,
  `cargo check -p hephaestus-cuda`, `cargo clippy -p hephaestus-cuda
  --all-targets --no-deps -- -D warnings`,
  `cargo clippy -p hephaestus-core -p hephaestus-wgpu -p hephaestus-cuda -p
  hephaestus-metal --all-targets --no-default-features --no-deps --
  -D warnings`, and `cargo nextest run -p hephaestus-wgpu -p hephaestus-cuda
  -p hephaestus-metal --no-default-features write_sub_buffer` pass (9/9).

- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` [minor]: added the
  backend-neutral grouped authored-kernel seam for consumers whose kernels need
  multiple WGPU bind groups while remaining flat CUDA argument lists.
  `GroupedKernelInterface` / `GroupedKernelSource<L>` declare grouped storage
  bindings, WGPU parameter group/binding, and launch shape; `GroupedKernelDevice`
  and `GroupedCommandStream` prepare and encode grouped kernels for WGPU and
  CUDA providers. WGPU builds one bind group per declared group and uses a
  provider-owned uniform parameter block; CUDA validates the same grouped
  contract and launches device-pointer arguments in declaration order plus the
  POD parameter block by value. Evidence: `cargo fmt -p hephaestus-core -p
  hephaestus-wgpu -p hephaestus-cuda --check`, `cargo check -p hephaestus-core`,
  `cargo check -p hephaestus-wgpu`, `cargo check -p hephaestus-cuda
  --no-default-features`, `cargo clippy -p hephaestus-core -p hephaestus-wgpu
  -p hephaestus-cuda --all-targets --no-deps -- -D warnings`, `cargo nextest
  run -p hephaestus-wgpu grouped_command_stream` (2/2), and `cargo nextest run
  -p hephaestus-cuda --no-default-features cuda_grouped_command_stream` (2/2)
  pass.

- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` [minor]: added
  `GroupedKernelSequence` and `GroupedCommandStream::encode_grouped_sequence`
  for ordered grouped dispatches that must stay in one backend-defined dispatch
  region. WGPU implements the sequence as one compute pass; CUDA implements it
  as ordered launches on the bound CUDA stream. Driver: Kwavers PSTD timestep
  kernels can now migrate without splitting the existing same-pass WGPU
  dispatch order or adding a Kwavers-local helper. Evidence tier: compile-time
  validation, clippy, and value-semantic WGPU/CUDA nextest. Checks: `cargo fmt
  -p hephaestus-core -p hephaestus-wgpu -p hephaestus-cuda --check`, `cargo
  check -p hephaestus-core`, `cargo check -p hephaestus-wgpu`, `cargo check -p
  hephaestus-cuda --no-default-features`, `cargo check -p hephaestus-cuda`,
  `cargo clippy -p hephaestus-core -p hephaestus-cuda --all-targets
  --no-default-features --no-deps -- -D warnings`, `cargo clippy -p
  hephaestus-wgpu --all-targets --no-deps -- -D warnings`, `cargo nextest run
  -p hephaestus-wgpu stream` (8/8), and `cargo nextest run -p hephaestus-cuda
  --no-default-features stream` (6/6) pass.

- `hephaestus-wgpu` [minor]: implemented the backend-neutral
  `KernelDevice`/`CommandStream` authored-kernel seam for `WgpuDevice`. WGPU now
  prepares WGSL `KernelSource<Wgsl>` pipelines from the shared
  `KernelInterface` binding contract, records ordered dispatch/copy/zero-fill
  passes, validates typed storage bindings, and submits through the provider
  stream boundary. Evidence: `cargo fmt -p hephaestus-wgpu --check`, `cargo
  check -p hephaestus-wgpu`, `cargo clippy -p hephaestus-wgpu --all-targets
  --no-deps -- -D warnings`, and `cargo nextest run -p hephaestus-wgpu stream`
  pass (5/5). CUDA now implements the same seam through `KernelSource<CudaC>`.

- `hephaestus-core` / `hephaestus-wgpu` [minor]: added
  `MultiStorageDevice`, a backend-neutral constructor for multi-storage
  binding handles from provider-owned `D::Buffer<T>` values. `WgpuDevice`
  implements it with `WgslStorageBinding`, allowing downstream consumers to
  build multi-storage binding arrays without naming WGPU in their algorithm
  structs. Evidence: `cargo fmt -p hephaestus-core -p hephaestus-wgpu
  --check`, `cargo check -p hephaestus-core -p hephaestus-wgpu`, `cargo clippy
  -p hephaestus-core -p hephaestus-wgpu --all-targets --no-deps -- -D
  warnings`, `cargo nextest run -p hephaestus-core -p hephaestus-wgpu
  storage_kernel` (2/2), and downstream `cargo check -p kwavers-analysis
  --features gpu`, `cargo clippy -p kwavers-analysis --features gpu
  --all-targets --no-deps -- -D warnings`, `cargo nextest run -p
  kwavers-analysis --features gpu three_dimensional` (52/52) pass.

- `hephaestus-cuda` [minor]: implemented the backend-neutral
  `KernelDevice`/`CommandStream` authored-kernel seam for `CudaDevice`. CUDA now
  prepares NVRTC-compiled `KernelSource<CudaC>` kernels through the shared
  `KernelInterface` binding contract, launches typed storage bindings as
  device-pointer arguments, passes the POD parameter block by value, and
  preserves dispatch/copy/fill order through the default CUDA stream. Evidence:
  `cargo fmt -p hephaestus-cuda --check`, `cargo check -p hephaestus-cuda`,
  `cargo clippy -p hephaestus-cuda --all-targets --no-deps -- -D warnings`,
  `cargo clippy -p hephaestus-cuda --no-default-features --all-targets
  --no-deps -- -D warnings`, `cargo nextest run -p hephaestus-cuda stream`
  (3/3), and `cargo nextest run -p hephaestus-cuda --no-default-features
  stream` (3/3) pass.

- `hephaestus-core` / `hephaestus-wgpu` / `hephaestus-cuda` /
  `hephaestus-metal` [minor]: added `ComputeDevice::synchronize` as the
  backend-neutral completion seam for explicit blocking semantics. WGPU maps it
  to `Device::poll`, CUDA maps it to `cuCtxSynchronize`, Metal delegates to its
  wrapped WGPU device, and the CUDA-unavailable stub returns the existing typed
  unavailable error. Downstream Kwavers visualization transfer now uses this
  provider trait instead of raw WGPU polling.

- `hephaestus-core` / `hephaestus-wgpu` [minor]: added the backend-neutral
  `DispatchGrid`, `UnaryStorageKernel<D, T, P>`, and
  `BinaryStorageKernel<D, T, P>` kernel-dispatch contracts, plus
  `WgslUnaryStorageKernel` and `WgslBinaryStorageKernel` as WGPU
  implementations for one-input and two-input storage kernels with POD uniform
  blocks. Downstream GPU consumers can now express storage kernels over
  `ComputeDevice` implementors such as WGPU or future CUDA without owning WGPU
  pipeline construction locally.
- `hephaestus-core` / `hephaestus-wgpu` [minor]: added
  `MultiStorageKernel<D, P, B>` and the WGPU `WgslMultiStorageKernel` /
  `WgslStorageBinding` implementation for kernels with more than two storage
  buffers and one POD uniform block. This closes the WGPU provider gap for
  downstream multi-binding kernels such as Kwavers 3-D beamforming without a
  downstream bind-group helper. Evidence: `cargo check -p hephaestus-core`,
  `cargo check -p hephaestus-wgpu`, `cargo clippy -p hephaestus-core -p
  hephaestus-wgpu --all-targets -- -D warnings`, and `cargo nextest run -p
  hephaestus-core -p hephaestus-wgpu storage_kernel` pass.

- `hephaestus-cuda` / `hephaestus-python` [minor]: exposed multi-RHS sparse
  SpMV as `spmv_many`/`spmv_many_into` on CUDA and `hp.spmv_many(...)` in
  Python, both delegating to the existing sparse-dense kernel rather than a
  duplicate sparse implementation.

- `hephaestus-wgpu` [minor]: added `spmv_many`, `spmv_many_into`, and
  `prepare_spmv_many` as the public multi-RHS SpMV surface over the existing
  CSR×dense SpMM kernel. This exposes the measured GPU-preferred route for
  batched RHS vectors without duplicating sparse kernels.

- `hephaestus-wgpu` [minor]: added prepared sparse dispatch APIs,
  `prepare_spmv`/`prepare_spmm`, with `PreparedSpmv::dispatch` and
  `PreparedSpmm::dispatch` for repeated CSR products over fixed WGPU buffers.
  The prepared path reuses the pipeline, metadata uniform, and bind group across
  dispatches while preserving existing `spmv_into`/`spmm_into` one-shot APIs.
- `hephaestus-wgpu` [minor]: added `PreparedSparseDispatch` and
  `submit_prepared_sparse_batch` for one-submit batching of prepared sparse
  operations over independent output buffers.

- `hephaestus-python` [minor]: added backend-aware Python device selection via
  `Device("wgpu")` / `Device("cuda")` and routed dense linalg, sparse
  matrix-vector/matrix-matrix products, elementwise operations, reductions, and
  seeded random initializers through the selected WGPU or CUDA backend. The
  default remains WGPU for existing Python callers.

- `hephaestus-cuda` [minor]: dynamic-rank strided elementwise entry points
  (`binary_elementwise_strided_dyn_into`, `unary_elementwise_strided_dyn_into`)
  over borrowed shape/stride slices. Runtime-shaped consumers can now delegate
  rank <= 4 strided CUDA primitive binary/unary kernels through Hephaestus
  without materializing fixed-rank Leto layouts or retaining local PTX generator
  copies. Static-rank and dynamic-rank APIs share the same private launch
  helpers and cached PTX kernels.

### Tests

- `hephaestus-wgpu` [patch]: sparse CSR contract coverage now verifies
  caller-owned `spmv_into` and `spmm_into` outputs against the allocating
  `spmv`/`spmm` paths, including overwrite of pre-existing output values.

- `hephaestus-python` [patch]: extended CuPy parity coverage with a CUDA-backed
  dense-linalg path when CUDA is available and an explicit mixed-backend
  rejection test so WGPU and CUDA arrays cannot be combined silently.

- `hephaestus-cuda` [patch]: added dynamic strided CUDA value tests for
  broadcasted binary add and transposed unary sqrt, plus downstream Coeus CUDA
  live parity confirmation after routing Coeus strided primitive ops through
  the new provider surface.

- `hephaestus-wgpu` [patch]: strengthened `test_placement_aware_allocation` from
  tier-field-only checks to value semantics — Dram and Device `upload_with_hint`
  and `alloc_zeroed_with_hint` buffers are now downloaded and asserted to
  round-trip data / zero-initialize, proving a placement hint changes memory
  tier without altering values. HostPinned retains tier/length assertions: it is
  a persistently host-mapped staging buffer (`MAP_*`, no usable `COPY_SRC` while
  mapped), so it is read through its mapped pointer rather than `download`, which
  the test now documents.

### Changed

- `hephaestus-wgpu` / `-cuda` / `-metal` / `-python` [patch]: source `Complex`
  from `num_complex` directly (the layout-compatible type `leto-ops` already
  returns) after `leto` dropped its `Complex` re-export. Restores the general
  eigenvalue upload path and Python complex bindings without a cross-boundary
  type conversion; `num-complex` moved to `[dependencies]` on the crates whose
  library code references it.

- `hephaestus-wgpu` [patch]: rank-2 axis-0 reductions now use a tiled WGPU
  kernel that reduces up to 16 output columns per workgroup, replacing the
  previous one-workgroup-per-output geometry for that shape while preserving the
  generic axis API and non-axis-0 fallback.

- `hephaestus` [patch]: refreshed reduction comparative rows after the Leto
  row-major rank-2 axis-0 CPU fast path. WGPU prepared final-pass scalar sum now
  beats both Leto and `ndarray` on the local run; Leto CPU axis reductions are
  now at or near `ndarray` for the 256x256 axis-0 benchmark, while WGPU axis
  reductions remain launch/synchronization-bound at that small shape.

- `hephaestus-wgpu` [minor]: scalar reductions now use a final-pass WGSL kernel
  that lets one workgroup fold up to `BlockWidth * BlockWidth` partials,
  reducing the $2^{20}$ sum tree from three compute passes to two. Prepared
  reductions also support batch submission over independent output buffers via
  `submit_prepared_reduction_batch` and
  `submit_prepared_axis_reduction_batch`.

- `hephaestus-wgpu` [minor]: added `PreparedReduction` plus
  `prepare_reduction` and `prepare_reduction_with_width` for repeated scalar
  reductions over fixed input buffers. The prepared path reuses the compiled
  pipeline, tree scratch buffers, and bind groups; the latest comparative run
  shows this removes setup churn but does not by itself close the `ndarray`
  scalar-sum gap when repeated dispatches reuse the same scratch buffers.

- `hephaestus-wgpu` [minor]: added `PreparedAxisReduction` plus
  `prepare_sum_axis_into`, `prepare_min_axis_into`, `prepare_max_axis_into`, and
  `prepare_mean_axis_into` for repeated fixed-buffer axis reductions. The
  prepared path reuses the selected pipeline, metadata uniform, and bind group;
  comparative axis-reduction rows now measure this repeated-dispatch surface.

- `hephaestus-wgpu` [patch]: axis sum/min/max/mean now use a workgroup-memory
  tree reduction when the reduced axis fits the selected `BlockWidth`, with the
  previous scalar-per-output shader retained as the long-axis fallback. The
  comparative benchmark also accepts `HEPHAESTUS_BENCH_DISABLE_CUDA` so WGPU vs
  CPU reduction rows remain measurable on hosts where CUDA terminates the full
  harness before later sections.

- `hephaestus-wgpu` [patch]: blocked QR now downloads the first panel from the
  original input buffer before queueing the full input copy to the work buffer,
  reducing the first-panel dependency chain while preserving queue-ordered
  correctness for later in-place updates. The decomposition sync profile
  measured the QR sync floor at 213.209 µs.

- `hephaestus-wgpu` [patch]: blocked QR now reuses the Householder metadata
  uniform buffer, bind group, and host reflector-metadata scratch across panels.
  The decomposition sync profile remains transfer-bound (QR sync floor
  230.962 µs), so this removes CPU-side WGPU resource churn without claiming
  blocked-QR performance parity.

- `hephaestus-wgpu` [patch]: sparse comparative benchmarks now include the
  multi-RHS SpMV policy: repeated Leto CPU `spmv` calls are compared with the
  equivalent WGPU `spmv_many` path. On the local RTX 5080 workstation, 128 RHS
  vectors measured 62.758 µs on WGPU versus 150.414 µs for repeated Leto SpMV.

- `hephaestus-wgpu` [patch]: the focused sparse comparative benchmark now times
  the fastest measured repeated-dispatch path per sparse operation. On the
  local RTX 5080 workstation, prepared SpMV measured 61.146 µs versus Leto's
  1.232 µs, while warmed independent-output batched SpMM with the dense-RHS fast
  path measured 12.258 µs versus Leto's 35.232 µs.

- `hephaestus-wgpu` [patch]: added a C-dense RHS fast path for WGPU SpMM while
  preserving the existing generic strided kernel for non-contiguous dense views.
  The focused sparse benchmark now records the dense-RHS path at 84.978 µs
  versus Leto's 40.752 µs for the 1000x1000 CSR by 1000x128 case on the local
  RTX 5080 workstation.

- `hephaestus-wgpu` [patch]: sparse comparative benchmarks now time reusable
  caller-owned output buffers through `spmv_into`/`spmm_into` instead of
  allocating a fresh WGPU output buffer inside every timed iteration. This keeps
  the benchmark aligned with the production GPU API expected for repeated sparse
  dispatch.

- `hephaestus-cuda` [patch]: `scalar_elementwise_strided` and
  `scalar_elementwise_strided_into` now pass the scalar as a CUDA kernel argument
  instead of uploading a one-element device buffer and lowering through the
  binary strided kernel. This removes the per-call scalar storage-buffer
  allocation while preserving scalar/binary broadcast semantics.

- `hephaestus-wgpu` [patch]: strided scalar elementwise ops
  (`scalar_elementwise_strided`/`_into`) now read the broadcast scalar from a
  small pooled `uniform` via a dedicated `StridedScalarKernel`, instead of
  allocating and uploading a one-element device **storage** buffer per call and
  delegating to the binary kernel. This matches the contiguous
  `scalar_elementwise_into` pattern (SSOT for "scalar lives in a pooled
  uniform") and removes one device allocation + host→device transfer from every
  strided scalar dispatch (`hephaestus-metal` benefits too — it delegates to
  this path). Value-identical to the prior binary-broadcast lowering, verified
  by `strided_scalar_matches_binary_broadcast_semantics`. The shared strided
  metadata/decode/encode core is reused unchanged.

- `hephaestus-wgpu` [patch]: eliminated per-panel host-buffer allocations in the
  blocked Cholesky/LU/QR decompositions. The region-download SSOT is now
  `download_matrix_region_compact_into(..., out: &mut Vec<f32>)`, which reuses the
  caller's host buffer (`resize` keeps capacity) instead of returning a freshly
  allocated `Vec` each call; the old returning-`Vec` `_reusable` wrapper is
  removed (dead once all consumers migrated). Each decomposition now hoists its
  per-panel host scratch above the panel loop and refills it: LU reuses
  `col_panel`/`row_panel` (region downloads) and `diag` (sliced to the active
  `b²`), QR reuses `panel`, `packed_vectors`, and `vector_offsets`, and Cholesky
  reuses `panel`. Removes `O(n/b)` host `Vec` allocations per decomposition
  (e.g. a `b·n` row panel was ~128 KiB/panel at n=512). No behavioral change;
  device-side buffers and the host result matrix were already pre-allocated.

### Documentation

- `hephaestus-wgpu` [patch]: documented the ill-conditioned contracts of GPU
  `matrix_rank` and `det` directly on their public APIs — `matrix_rank` counts
  pivots above `relative_tolerance * max(abs(matrix))` (a pivot-magnitude
  criterion that can diverge from Leto's SVD-spectrum criterion on
  ill-conditioned inputs, agreeing when those coincide), and `det` applies no
  determinant tolerance (`relative_tolerance == 0`, so a near-singular matrix
  returns its small nonzero pivot product). Restructured `gap_audit.md` into an
  honest SSOT (Resolved / Accepted design decisions / Open future work /
  Environment) so accepted architecture and tracked future-work are no longer
  listed alongside open defects.

### Tests

- `hephaestus-wgpu` [patch]: pinned the GPU `matrix_rank` relative-threshold
  boundary (`matrix_rank_relative_tolerance_is_the_discriminator`: `diag(1,1,δ)`
  is full-rank or rank-deficient depending purely on the relative threshold and
  agrees with Leto) and the `det` near-singular contract
  (`det_of_near_singular_triangular_is_exact_pivot_product`: an upper-triangular
  input returns the exact analytical pivot product `2·3·δ`, not a
  tolerance-zeroed `0`). Closes the previously-untested ill-conditioned
  divergence residuals.

- `hephaestus-wgpu` [patch]: restored the bidiagonalization reconstruction
  contract after fixing Leto's reflector-panel factor accumulation. The focused
  WGPU contract suite now passes the documented `A = U B V^T` tall case.

### Changed

- `hephaestus-wgpu` [patch]: resolve a sub-allocated staging pointer to its
  containing mapped block in `O(log n)` instead of `O(n)`. The global
  `WGPU_MAPPED_BUFFERS` registry is now a `BTreeMap` keyed by each block's base
  address; the two HostPinned alloc/upload sites that previously held the global
  lock across an `.iter().find()` linear scan now share one `resolve_mapped_buffer`
  helper that does a `range(..=ptr).next_back()` range query plus a containment
  check, shortening the lock-held critical section under concurrent staging
  traffic. The registry and its `WgpuMappedBuffer` descriptor are tightened to
  `pub(crate)` (they have no external consumers — pure allocator-callback
  plumbing), which makes the container-type change non-breaking, and the unused
  `WgpuMappedBuffer::usage` field is removed.
- `hephaestus-wgpu` [patch]: narrowed blocked LU host/device transfers to the
  active diagonal-panel and trailing-submatrix regions, reducing full-buffer
  traffic in the hybrid GPU trailing-update path.
- `hephaestus-wgpu` [patch]: changed blocked QR to transfer compact
  trailing-column tiles per panel before GPU Householder application instead
  of writing and downloading the full working matrix.
- `hephaestus-wgpu` [patch]: packed each blocked QR panel's Householder
  vectors into one device buffer and selected the active vector by metadata
  offset, removing per-reflector vector-buffer uploads.
- `hephaestus-wgpu` [patch]: added timestamp-query profiling to the blocked
  decomposition sync benchmark to measure the blocked QR per-reflector launch
  component on the GPU timeline when the adapter supports timestamps.
- `hephaestus-wgpu` [patch]: batched blocked QR panel reflectors into one
  compute pass per panel, preserving reflector order within each column
  workgroup and removing per-reflector compute-pass launches.
- `hephaestus-wgpu` [patch]: extended the blocked decomposition sync
  benchmark with the 70x35 blocked-QR CPU panel component and removed the
  obsolete final-Leto-recompute row. The production blocked QR path constructs
  the host-side `QrDecomposition` from computed blocked factors via
  `from_raw_parts`, so profiling now targets the real synchronization floor.
- `hephaestus-wgpu` [patch]: packed blocked QR Householder vector offsets and
  beta coefficients into one reflector metadata buffer, reducing per-panel
  metadata uploads and storage bindings in the WGPU trailing-update kernel.
- `hephaestus-wgpu` [patch]: exposed an explicit transient-pool drain for
  bounded staging and uniform buffer pools so short-lived host integrations
  can release cached GPU allocations at ownership boundaries.
- `hephaestus-python` [patch]: drains WGPU transient pools when a Python
  `Device` wrapper is dropped, preventing the RNG binding test process from
  hanging after the value-semantic assertions complete.

### Added

- `hephaestus-wgpu` [minor]: device-resident CSR sparse matrix storage plus
  WGPU SpMV and SpMM kernels over packed CSR index buffers. The sparse feature
  owns the Leto CSR upload/download boundary, while the products execute on
  WGPU buffers and use the shared Mnemosyne/Moirai launch-planning path.
  Added a focused sparse comparative benchmark that validates WGPU outputs
  against Leto before reporting SpMV and SpMM timings.
- `hephaestus-wgpu` [minor]: GPU-resident linalg surface for parity with
  Leto CPU operations: allocating `matmul`/`batched_matmul`, caller-owned
  `matmul_into`/`batched_matmul_into`, dot product, trace, and L1/L2/max norms
  over strided operands. The comparative benchmark now measures WGPU against
  Leto, `ndarray`, and `nalgebra` for elementwise, reduction, matmul, dot,
  trace, and norm workloads.
- `hephaestus-wgpu` [minor]: GPU-resident Kronecker product (`kron`) over
  strided matrix operands, plus caller-owned `kron_into`, with Leto
  differential tests and comparative benchmark coverage against Leto,
  `ndarray`, and a nalgebra-backed CPU reference.
- `hephaestus-wgpu` [minor]: GPU-resident matrix power (`matpow`) over
  strided square matrix operands, using exponentiation by squaring over WGPU
  `matmul_into` dispatches, with Leto differential tests and comparative
  benchmark coverage against Leto, an `ndarray` repeated-squaring reference,
  and `nalgebra`.
- `hephaestus-wgpu` [minor]: GPU-resident finite-`f32` matrix-rank estimation
  (`matrix_rank`, `matrix_rank_with_tolerance`) using row reduction in GPU
  storage memory. Contract tests compare exact finite full-rank,
  rank-deficient, and zero matrices against Leto; comparative benchmarks cover
  WGPU, Leto, `ndarray`-backed, and `nalgebra`-backed references.
- `hephaestus-wgpu` [minor]: GPU-resident finite-`f32` determinant (`det`)
  using the shared WGPU matrix-property row-reduction dispatch. Contract tests
  compare exact finite nonsingular and singular matrices against Leto and
  reject rectangular inputs; comparative benchmarks cover WGPU, Leto,
  `ndarray`, and `nalgebra` references.
- `hephaestus-wgpu` [minor]: device-resident Cholesky, LU, and QR
  decomposition surfaces mirroring Leto's factor/solve/determinant/inverse
  APIs where applicable. Contract tests compare factors and solve/inverse
  outputs against Leto; comparative benchmarks measure WGPU API overhead
  against Leto and `nalgebra`. The current implementation delegates
  factorization to Leto on the host and stores factors on the device, so this
  is API parity rather than GPU-kernel parity.
- `hephaestus-wgpu` [minor]: device-resident SVD decomposition surfaces
  mirroring Leto's thin and rank-revealing SVD contracts. Contract tests cover
  closed-form singular values, reconstruction from downloaded `UΣVᵀ`, and
  rank-deficient rank-revealing singular values; comparative benchmarks
  measure WGPU API overhead against Leto and `nalgebra`.
- `hephaestus-wgpu` [minor]: device-resident bidiagonalization surface
  mirroring Leto's `A = U B V^T` contract. Contract tests cover orthogonal
  factors, upper-bidiagonal structure, reconstruction, singular-value
  preservation, and wide-matrix rejection; comparative benchmarks measure WGPU
  API overhead against Leto and `nalgebra` SVD.
- `hephaestus-wgpu` [minor]: device-resident Schur decomposition surface
  mirroring Leto's `A = Q T Q^T` real-Schur contract. Contract tests cover
  orthogonal factors, quasi-upper-triangular structure, reconstruction,
  spectrum preservation, and rectangular rejection; comparative benchmarks
  measure WGPU API overhead against Leto and `nalgebra` complex eigenvalues.
- `hephaestus-wgpu` [minor]: device-resident Hessenberg reduction surface
  mirroring Leto's `A = Q H Q^T` contract. Contract tests cover orthogonal
  factors, upper-Hessenberg structure, reconstruction, trace/norm similarity
  invariants, and rectangular rejection; comparative benchmarks measure WGPU
  API overhead against Leto and `nalgebra`.
- `hephaestus-wgpu` [minor]: device-resident full-pivot LU surface mirroring
  Leto's `P A Q = L U` rank-revealing contract. Contract tests cover packed
  factor reconstruction, rank reporting, determinant, solve, inverse,
  rank-deficient inverse rejection, and rectangular rejection; comparative
  benchmarks measure WGPU API overhead against Leto and `nalgebra`.
- `hephaestus-wgpu` [minor]: device-resident Bunch-Kaufman surface mirroring
  Leto's `P A P^T = L D L^T` symmetric-indefinite contract. Contract tests
  cover factor/permutation agreement, reconstruction, rectangular rejection,
  and nonsymmetric rejection; comparative benchmarks measure WGPU API overhead
  against Leto and use `nalgebra` determinant as the external CPU comparator.
- `hephaestus-wgpu` [minor]: device-resident UDU surface mirroring Leto's
  `A = U D U^T` symmetric-indefinite contract, including determinant, solve,
  and inverse methods. Contract tests cover factor agreement,
  reconstruction, solve/inverse parity, rectangular rejection, nonsymmetric
  rejection, and zero-pivot rejection; comparative benchmarks measure WGPU API
  overhead against Leto and use `nalgebra` determinant as the external CPU
  comparator.
- `hephaestus-wgpu` [minor]: baseline device-resident column-pivoted QR,
  pseudoinverse, and matrix-exponential coverage. Contract tests cover
  column-pivoted QR factor agreement plus closed-form diagonal pseudoinverse
  and matrix exponential cases; comparative benchmarks measure WGPU API
  overhead against Leto and available `nalgebra` comparators.
- `hephaestus-wgpu` [minor]: strengthened pseudoinverse and matrix exponential
  contracts with rank-deficient Moore-Penrose identities, rectangular
  pseudoinverse, non-finite rejection, nilpotent and skew-symmetric
  matrix-exponential closed forms, a general `nalgebra` exponential oracle,
  and rectangular/non-finite matrix-exponential rejection.
- `hephaestus-wgpu` [minor]: device-resident symmetric Jacobi eigen
  decomposition and eigenvalues-only surfaces mirroring Leto. Contract tests
  compare eigenvalues/eigenvectors against Leto and reject non-symmetric
  inputs; comparative benchmarks measure WGPU API overhead against Leto and
  `nalgebra`.
- `hephaestus-wgpu` [minor]: device-resident general eigenvalues for square
  `f32` matrices, returning complex device buffers. Contract coverage includes
  a diagonal closed-form eigenvalue oracle and a nonsymmetric Leto
  differential case; comparative benchmarks now measure a 32x32 block-rotation
  matrix against Leto and `nalgebra`.
- `hephaestus-wgpu` [minor]: strengthened general-eigenvalue contracts with
  exact complex-pair blocks, triangular and structured nonsymmetric spectra,
  dense `nalgebra` oracle comparison, symmetric-input real-spectrum checks,
  unordered spectrum matching, and rectangular rejection.
- `hephaestus-wgpu` [minor]: blocked Cholesky entry point
  (`cholesky_decompose_blocked`) with CPU panel factorization/solve and GPU
  SYRK trailing update. Contract coverage includes a block-boundary SPD case;
  comparative benchmarks now measure 128x128 blocked Cholesky against Leto and
  `nalgebra`.
- `hephaestus-wgpu` [minor]: comparative benchmark coverage for blocked LU and
  blocked QR GPU-trailing-update paths, with value checks against Leto before
  timing against Leto and `nalgebra`.
- `hephaestus-wgpu` [patch]: synchronization-profile benchmark for blocked
  LU/QR decomposition transfer floors, recording the current host/device
  synchronization cost before native-kernel expansion.
- `hephaestus-wgpu` [patch]: dispatch launch planning now routes through
  Mnemosyne `KernelResourceBudget` and Moirai GPU `plan_launch` while retaining
  the Hephaestus checked overflow contract.
- `hephaestus` [patch]: documented Atlas compute boundaries for Mnemosyne,
  Moirai, Themis, and Hermes. Hermes integration is through host-delegated Leto
  CPU SIMD (`leto-ops` with `simd` enabled); direct WGPU/CUDA kernel calls into
  Hermes are rejected as a boundary violation.
- `hephaestus` [patch]: consumes `moirai-gpu` with default features disabled so
  Moirai launch planning no longer pulls its optional WGPU backend into the
  Hephaestus WGPU 26 dependency graph.
- `hephaestus-wgpu` [minor]: GPU-resident rank-2 axis reductions
  (`reduce_axis`, `sum_axis`, `min_axis`, `max_axis`, `mean_axis`, and their
  caller-owned `*_into` forms) preserving Leto's rank-preserving output
  contract, with Leto differential tests and comparative benchmark coverage
  for axis 0.
- `hephaestus-wgpu` [minor]: GPU-resident rank-2 scan dispatch
  (`scan_axis_into`, `scan_axis`, `cumsum_into`, `cumsum`) with
  forward/reverse directions and cumulative sum/product markers, with Leto
  differential tests and comparative benchmark coverage for cumulative sum
  over axis 1.
- `hephaestus-wgpu` [minor]: allocating strided elementwise wrappers
  (`binary_elementwise_strided`, `unary_elementwise_strided`,
  `scalar_elementwise_strided`) returning C-contiguous GPU buffers while
  delegating to the existing caller-owned strided kernels.
- `hephaestus-wgpu` [patch]: trace and L1 norm now use fused map-reduction
  dispatches. Dot product, L2 norm, and max norm keep their staged
  map-then-reduce implementations because the fused variant regressed in the
  local comparative benchmark.
- `hephaestus-cuda` *(new crate)* [minor]: CUDA backend for the accelerator
  substrate — the GPU-side sibling of `hephaestus-wgpu`. Implements the
  `hephaestus-core::ComputeDevice` seam (`CudaDevice` acquisition + typed
  `CudaBuffer<T>` device buffer + `alloc_zeroed`/`upload`/`download` transfer),
  so consumers binding `<D: ComputeDevice>` substitute CUDA for wgpu without
  source changes. The CUDA substrate is cuda-oxide-owned for driver
  initialization, context binding, `CUdeviceptr` allocation, and transfer;
  cutile remains the kernel-authoring dependency above that substrate. The
  `cuda` feature enables the real backend; the no-default build compiles a stub
  that reports the backend unavailable rather than fabricating a device. Five
  contract tests verify
  upload/download identity (f32, i32), zeroed allocation, empty round-trip, and
  length-mismatch rejection — value-semantic, passing on real CUDA hardware
  (toolkit v13.2) and skipping when no device is present. Monomorphized kernel
  dispatch (mirroring `hephaestus-wgpu`'s `application` layer) is a follow-up.
- `hephaestus-cuda` [minor]: CUDA application-operation parity slice covering
  elementwise, strided elementwise, reductions, rank-2 axis reductions,
  rank-2 scans (`cumsum_into`/`cumsum`), matrix multiplication, Kronecker
  product, matrix power, finite-`f32` matrix rank, dot, trace, norms,
  pseudoinverse, and matrix exponential. Stub builds compile and run contract
  tests without fabricating a device; real CUDA execution remains gated behind
  the `cuda` feature and hardware availability.
- `hephaestus-cuda` [minor]: CUDA decomposition exports now include the same
  host-delegated device-resident dense wrapper families as WGPU for
  Cholesky/LU/QR, symmetric/general eigen, SVD, Schur, bidiagonalization,
  Bunch-Kaufman, full-pivot LU, Hessenberg, and UDU. Default stub-mode
  verification covers the existing contract-test slice; the newly exported
  broad dense wrappers still require operation-specific value-semantic tests
  before claiming full device parity.

### Removed

- `hephaestus-cuda` [patch]: removed stale default-build blocked-Cholesky
  export/test references; the CUDA blocked SYRK path is CUDA-feature gated and
  not claimed by the stub-mode default build.

### Fixed

- `hephaestus-wgpu` [patch]: `norm_l2` now returns the completed
  L2/Frobenius norm (`sqrt(sum(x*x))`) instead of exposing the intermediate
  squared sum, matching Leto's `norm_l2` contract.
- `hephaestus-wgpu` [patch]: uploads now allocate the same padded byte extent
  that download copies require and initialize the buffer through
  mapped-at-creation contents, preserving WGPU copy alignment without leaving a
  pending queue write on short-lived upload buffers.

## [0.10.0] - 2026-06-15

### Added

- `hephaestus-core`: `BlockWidth::checked_covering_blocks` returns `None`
  when a grid exceeds the portable `u32` block-count range.

### Changed

- `hephaestus-wgpu`: dispatch workgroup validation now uses the checked core
  grid-count API instead of duplicating overflow detection around the
  saturating helper.

## [0.9.4] - 2026-06-15

### Changed

- `hephaestus-wgpu`: scalar uniform sizing, strided metadata uniform sizing,
  and singleton reduction copy sizing now use the shared checked byte-size
  helper instead of local casts, making WGPU buffer byte sizing a single
  implementation within the crate.

## [0.9.3] - 2026-06-15

### Fixed

- `hephaestus-wgpu`: uploads now validate host slice byte size with the
  shared checked sizing helper before handing contents to WGPU buffer
  initialization, keeping allocation overflow rejection consistent across
  upload, allocation, and download paths.

## [0.9.2] - 2026-06-15

### Changed

- `hephaestus-wgpu`: binary, unary, and reduction dispatch now validate
  workgroup range before pipeline setup or intermediate buffer allocation,
  completing the dispatch precheck ordering across kernel families.

## [0.9.1] - 2026-06-15

### Changed

- `hephaestus-wgpu`: scalar and strided dispatch now validate workgroup range
  before acquiring transient uniform buffers, avoiding pool churn on impossible
  dispatch sizes.
- Added boundary coverage for the shared workgroup-count helper at the exact
  `u32::MAX` group limit and one element beyond it.

## [0.9.0] - 2026-06-15

### Changed

- `hephaestus-wgpu`: `WgpuDevice::get_staging_buffer` and
  `WgpuDevice::get_uniform_buffer` now return `Result<wgpu::Buffer>` and
  reject alignment overflow with `HephaestusError::AllocationFailed`.
- Transient staging, uniform, storage allocation, and download copy sizing now
  share checked byte-alignment arithmetic.

### Breaking

- Pre-1.0: callers of `get_staging_buffer` and `get_uniform_buffer` must handle
  `Result` instead of receiving a buffer directly.

## [0.8.1] - 2026-06-14

### Changed

- `hephaestus-wgpu`: pipeline-cache lookup now releases the cache mutex
  before first-use WGPU shader-module and compute-pipeline creation, then
  rechecks before insertion. This keeps unrelated cache access out of the
  compilation critical section.

## [0.8.0] - 2026-06-14

### Added

- `hephaestus-core`: `HephaestusError::AllocationFailed` for allocation
  requests rejected before a backend buffer is created.

### Fixed

- `hephaestus-wgpu`: storage allocation and download byte-size calculations
  now use checked arithmetic before WGPU buffer creation or copy sizing,
  rejecting impossible element counts instead of allowing wrapped byte sizes.

### Breaking

- Pre-1.0: exhaustive matches on `HephaestusError` must handle the new
  `AllocationFailed` variant.

## [0.7.3] - 2026-06-13

### Changed

- `hephaestus-wgpu`: reduction dispatch now preallocates its intermediate
  buffer handle vector from the analytically known pass count, avoiding vector
  growth while preserving the existing command-encoding lifetime model.

## [0.7.2] - 2026-06-13

### Fixed

- `hephaestus-wgpu`: `reduction_with_width` now validates power-of-two
  `BlockWidth` values before empty and singleton fast paths, so invalid
  reduction widths are rejected uniformly for every input length.

## [0.7.1] - 2026-06-13

### Added

- `hephaestus-wgpu`: `reduction_width` benchmark target comparing default
  reduction dispatch with width-128 reduction dispatch on a real adapter while
  validating both outputs against an exact host-side `u32` sum.

## [0.7.0] - 2026-06-13

### Added

- `hephaestus-wgpu`: `reduction_with_width` for caller-selected power-of-two
  `BlockWidth` reduction dispatch. The existing `reduction` API delegates to
  it with `BlockWidth::DEFAULT`.

### Changed

- Reduction WGSL generation, pipeline cache keys, intermediate output sizing,
  and dispatch group counts now use the supplied `BlockWidth` instead of a
  baked-in workgroup size.

## [0.6.9] - 2026-06-12

### Changed

- Remaining non-test invariant panic sites now use explicit
  `invariant:` messages for default block width construction and strided bind
  slot conversion.

## [0.6.8] - 2026-06-12

### Changed

- Library-code invariant panics in reduction, pipeline cache, and transient
  pool locking now use explicit `expect("invariant: ...")` messages instead
  of unqualified `unwrap()`.

## [0.6.7] - 2026-06-12

### Tests

- Remaining negative-path tests now assert concrete absence or exact mismatch
  lengths instead of broad `is_none`, `is_err`, or variant-only matches.

## [0.6.6] - 2026-06-12

### Tests

- Negative elementwise and strided dispatch tests now assert exact
  `HephaestusError` variants, lengths, and dispatch messages instead of
  accepting any error.

## [0.6.5] - 2026-06-12

### Fixed

- Caller-owned contiguous elementwise dispatch now rejects output buffers that
  alias an input before WGPU bind-group creation, producing a typed
  `DispatchFailed` contract error instead of relying on backend validation.

## [0.6.4] - 2026-06-12

### Changed

- `BoundedBufferPool::take_at_least` now selects the smallest retained buffer
  that satisfies the requested size, preserving larger retained buffers for
  later large transfers instead of consuming them for small requests.

## [0.6.3] - 2026-06-12

### Changed

- `BoundedBufferPool` now stores retained buffers in a `VecDeque`, preserving
  oldest-first count-cap eviction while avoiding `Vec::remove(0)` element
  shifts on recycle.

## [0.6.2] - 2026-06-12

### Fixed

- Transient WGPU buffer pools now evict the oldest retained buffer when the
  count cap is full, allowing the pool to adapt after larger recent staging or
  uniform allocations instead of staying polluted by smaller buffers.

## [0.6.1] - 2026-06-12

### Fixed

- Bounded transient WGPU staging and uniform buffer pools by retained count and
  bytes, preventing unbounded retained GPU memory after varied transfer and
  scalar/strided dispatch sizes.

## [0.6.0] - 2026-06-12

### Added

- Default `parallel` and `mnemosyne-memory` feature markers in
  `hephaestus-core` and `hephaestus-wgpu`, keeping the GPU substrate aligned
  with the Atlas provider feature contract without changing device dispatch.
- `hephaestus-wgpu`: `binary_elementwise_into`, `unary_elementwise_into`, and
  `scalar_elementwise_into` for caller-owned contiguous output buffers and
  non-default `BlockWidth` selection.
- `hephaestus-wgpu`: `elementwise_into` benchmark target comparing allocating
  contiguous dispatch with caller-owned output dispatch on a real adapter.

### Changed

- Contiguous elementwise allocating APIs now delegate to the caller-owned
  implementations; scalar dispatch reuses the WGPU uniform-buffer pool instead
  of allocating a uniform buffer for every call.
- Pipeline-cache construction is shared by contiguous elementwise, strided
  elementwise, and reduction kernels.

## [0.5.0] - 2026-06-11

Occupancy-planned dispatch: the strided family accepts block widths from the
ADR-0002 planner pipeline instead of a baked-in constant.

### Added

- `hephaestus-core`: `BlockWidth` — a validating `#[repr(transparent)]`
  newtype over `NonZeroU32` (zero-wide blocks are unrepresentable, not
  checked per dispatch), with `DEFAULT` (256), `covering_blocks` saturating
  ceil-division, and `Default`. This is the typed parameter through which
  moirai's occupancy planner (themis `GpuTopology` × mnemosyne
  `KernelResourceBudget`) reaches backend dispatch.
- `hephaestus-wgpu`: `StridedOperand<'_, T, N>` — a `Copy` parameter object
  pairing a device buffer with its leto layout, keeping strided signatures at
  parameter-object altitude.

### Changed (breaking, pre-1.0)

- The strided family (`binary`/`unary`/`scalar_elementwise_strided_into`)
  takes `StridedOperand` bundles plus a `BlockWidth`; WGSL is generated per
  width and the pipeline cache key is now
  `(kernel family, scalar type, width)` (`PipelineKey` alias), so widths
  cache independently and contiguous kernels share the same key space at
  their constant width.

### Tests

- On-hardware proof that a non-default width (128) produces results
  identical to the default at 1027 elements (partial trailing blocks at both
  widths), exercising per-width shader generation and cache keying. 21 tests
  total.

## [0.4.0] - 2026-06-11

ADR 0002 (atlas) provider role: device topology reporting into themis.

### Added

- `hephaestus-wgpu`: `WgpuDevice::topology()` — a themis `GpuTopology`
  snapshot captured at adapter acquisition (`try_default*` paths; the
  Arc-wrapping `new()` has no adapter and reports `None`). wgpu deliberately
  abstracts hardware topology, so only API-reported fields are filled:
  subgroup (warp/wavefront) width from adapter limits, and the memory tier
  inferred from device type (integrated → `Dram`, discrete → the
  technology-unspecified `Device` tier, since wgpu does not expose
  HBM-vs-GDDR). All other capacities are zero per themis's
  "unreported fields are zero, never fabricated" contract; the CUDA backend
  will fill the full set from device attributes.
- `themis` (0.6.0) added as a workspace dependency — hephaestus is the
  topology provider; themis stays stateless law.

### Tests

- On-hardware contract test differentially re-queries the same adapter and
  asserts warp width and tier match the API, unreported capacities are zero,
  and the adapterless constructor reports no topology.

## [0.3.1] - 2026-06-10

### Changed

- Strided dispatch meta uniforms are now pooled (`get_uniform_buffer`/
  `recycle_uniform_buffer`, mirroring the staging pool): contents are written
  with `queue.write_buffer`, which is ordered on the queue timeline relative
  to submissions, so a recycled uniform cannot race in-flight dispatches.
  Eliminates one 80-byte buffer allocation per strided dispatch.

### Docs

- ADR 0001 (Phase 2 gate): the CUDA backend composes **cuda-oxide** (device
  substrate: driver/context/streams/memory/transfers) with **cutile** (tile/
  PTX kernel authoring), preserving the no-toolkit-to-compile property, with
  a strict SoC boundary between the two and differential parity vs CPU and
  wgpu. See `docs/adr/0001-cuda-backend.md`.

## [0.3.0] - 2026-06-10

Strided op-family completion + dispatch consolidation.

### Added

- `hephaestus-wgpu`: `unary_elementwise_strided_into` — unary dispatch over
  leto layout metadata with the same broadcast/validation/caller-owned-output
  contract as the binary form.
- `hephaestus-wgpu`: `scalar_elementwise_strided_into` — **zero new kernels**:
  the scalar uploads as a one-element buffer described by an all-singleton
  leto layout, which the binary kernel broadcasts through zero strides; scalar
  semantics can never drift from binary semantics.

### Changed

- `strided.rs` consolidated to one shared core (SSOT): `StridedMeta` packing,
  WGSL `Meta`/decode fragments, `cached_pipeline`, and `encode_strided` serve
  every strided kernel family; per-family code is reduced to its shader
  expression and validation prologue.

### Tests

- Strided unary (transposed sqrt, broadcast-input neg) and scalar
  (equivalence with binary broadcast semantics over a transposed view)
  coverage; 17 tests total on real hardware.

## [0.2.0] - 2026-06-10

Phase 1 completion: strided-layout-aware dispatch over leto metadata, plus the
op-family/caching/pooling growth landed since 0.1.0.

### Added

- `hephaestus-wgpu`: `binary_elementwise_strided_into` — binary dispatch where
  all three operands are described by leto host-side `Layout<N>` (rank ≤ 4,
  compile-time capped). Inputs broadcast to the output shape with leto's own
  broadcast rules (zero-stride expanded axes; pure metadata, no data
  movement), so transposed, sliced, offset, and broadcast views dispatch with
  no contiguous materialization. The output buffer is caller-owned (allocation
  control stays with the consumer); zero-stride-aliasing output layouts are
  rejected. Shape/strides/offsets travel in one packed 80-byte uniform; the
  shader decomposes the flat index row-major and applies per-operand strides.
- `hephaestus-wgpu`: unary (`AbsOp`/`NegOp`/`ExpOp`/`LnOp`/`SinOp`/`CosOp`/
  `SqrtOp`/`RecipOp`) and scalar-broadcast elementwise dispatch; sum/min/max
  workgroup-tree reductions; pipeline caching keyed by `(kernel, T)` TypeIds;
  staging-buffer pooling on the download path.
- `leto` (core only) added as a dependency of `hephaestus-wgpu` for layout
  metadata — no CPU compute dependency (leto-ops is not pulled).

### Tests

- Strided differential suite vs CPU references over identical layout
  metadata: transposed input, dual broadcast `[2,1]+[1,3]`, offset sub-block
  write isolation, rank-3 inner-transpose, aliasing/short-buffer rejection.
  14 tests total on real hardware.

## [0.1.0] - 2026-06-10

Initial scaffold per atlas ADR 0001 (shared GPU/accelerator substrate).

### Added

- `hephaestus-core`: GPU-dependency-free contracts — `ComputeDevice` seam with
  GAT `Buffer<T: bytemuck::Pod>`, `DeviceBuffer<T>`, and a five-variant error
  vocabulary (adapter, device, length, dispatch, transfer).
- `hephaestus-wgpu`: wgpu 26 backend — `WgpuDevice` acquisition (default and
  custom limits), typed `WgpuBuffer<T>` with copy-alignment padding and a
  `raw()` escape hatch, upload/zeroed-alloc/download transfers, and
  `binary_elementwise::<Op, T>` dispatch driven by ZST `BinaryWgslOp` markers
  (`AddOp`/`SubOp`/`MulOp`) with `WgslScalar` type-token WGSL generation.
- Differential contract tests (GPU vs CPU reference) covering transfer
  round-trips, partial trailing workgroups, integral types, and length
  rejection; environment-gated skip on adapterless hosts.
