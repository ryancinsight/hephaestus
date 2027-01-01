# hephaestus-ir

Compute-only, zero-copy, arena-backed typed SSA intermediate representation for the Atlas accelerator substrate (`hephaestus`).

## Design

- **Zero `naga` / zero GPU driver dependencies:** compiles anywhere `hephaestus-core` compiles.
- **`mnemosyne-arena` 64-byte aligned storage:** the symbol table, emitted words and reusable scratch tables retain aligned storage. Arena uses the process allocator for backing storage.
- **Zero-sized monomorphized targets (`IrTarget` + `KernelDialect` + `DialectScalar`):**
  - `SpirvTarget` — direct binary SPIR-V 1.3 (`&[u32]`) with structural verification of portable ID bounds from 2 through 4,194,303. Definition tracking uses one bit per ID and reuses aligned scratch above 512 IDs. Sixteen control frames fit inline. Deeper frames reuse five aligned-buffer words each across emissions with the same workspace.
  - `WgslIrTarget` — WebGPU Shading Language (`&str`)
  - `MslTarget` — Apple Metal Shading Language 2.3 (`&str`)
  - `HlslTarget` — DirectX 12 HLSL Shader Model 6.0 (`&str`)
  - `PtxTarget` — NVIDIA PTX 7.8 (`sm_75`, `&str`)
- **Zero-cost compile-time typing:** `TypedValue<T>` is a `#[repr(transparent)]` 4-byte handle carrying `PhantomData<T>`.
- **Lock-sharded caching:** `CompiledKernelCache` uses `moirai_sync::sync::ConcurrentHashMap` keyed by a zero-allocation 128-bit content hash (`IrModuleHash`) and target ID.
