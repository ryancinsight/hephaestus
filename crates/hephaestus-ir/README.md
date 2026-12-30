# hephaestus-ir

Compute-only, zero-copy, arena-backed typed SSA intermediate representation for the Atlas accelerator substrate (`hephaestus`).

## Design

- **Zero `naga` / zero GPU driver dependencies:** compiles anywhere `hephaestus-core` compiles.
- **`mnemosyne-arena` 64-byte aligned storage:** flat interned symbol table (`AlignedVec<u8>`) and reusable emission buffers (`AlignedVec<u32>`, `AlignedVec<u8>`, `ScratchBank`) eliminate per-kernel heap churn.
- **Zero-sized monomorphized targets (`IrTarget` + `KernelDialect` + `DialectScalar`):**
  - `SpirvTarget` — direct binary SPIR-V 1.3 (`&[u32]`) with built-in structural binary verification
  - `WgslIrTarget` — WebGPU Shading Language (`&str`)
  - `MslTarget` — Apple Metal Shading Language 2.3 (`&str`)
  - `HlslTarget` — DirectX 12 HLSL Shader Model 6.0 (`&str`)
  - `PtxTarget` — NVIDIA PTX 7.8 (`sm_75`, `&str`)
- **Zero-cost compile-time typing:** `TypedValue<T>` is a `#[repr(transparent)]` 4-byte handle carrying `PhantomData<T>`.
- **Lock-sharded caching:** `CompiledKernelCache` uses `moirai_sync::sync::ConcurrentHashMap` keyed by a zero-allocation 128-bit content hash (`IrModuleHash`) and target ID.
