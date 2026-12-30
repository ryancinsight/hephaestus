#![deny(unsafe_code)]
#![deny(missing_docs)]
//! # hephaestus-ir
//!
//! Compute-only, zero-copy, arena-backed typed SSA IR for the Atlas accelerator
//! substrate (`hephaestus`).
//!
//! - Backed by [`mnemosyne_arena::AlignedVec`] (64-byte cache-line aligned) for
//!   zero per-identifier `String` allocations and reusable zero-copy emission
//!   workspaces ([`EmitWorkspace`]).
//! - Integrates with [`hephaestus_core::KernelDialect`] and
//!   [`hephaestus_core::DialectScalar`] via zero-sized monomorphized target
//!   markers: [`SpirvTarget`] (binary SPIR-V 1.3), [`WgslIrTarget`] (WGSL),
//!   [`MslTarget`] (Metal MSL 2.3), [`HlslTarget`] (DX12 HLSL SM 6.0), and
//!   [`PtxTarget`] (NVIDIA PTX 7.8).
//! - Carries **zero `naga`** and **zero GPU driver** dependencies.
//! - Caches compiled artifacts lock-free via `moirai_sync::sync::ConcurrentHashMap`
//!   ([`CompiledKernelCache`]).
//!
//! # Example
//!
//! ```
//! use hephaestus_ir::{
//!     EmitWorkspace, IrTarget, SpirvTarget, WgslIrTarget, build_saxpy_f32_kernel,
//! };
//!
//! let kernel = build_saxpy_f32_kernel(64).expect("valid IR");
//! let mut ws = EmitWorkspace::new();
//! let spirv = SpirvTarget::emit(&kernel, &mut ws).expect("SPIR-V 1.3 binary");
//! assert_eq!(spirv[0], hephaestus_ir::SPIRV_MAGIC);
//! let wgsl = WgslIrTarget::emit(&kernel, &mut ws).expect("WGSL source");
//! assert!(wgsl.contains("@compute @workgroup_size(64, 1, 1)"));
//! ```

pub mod arena;
pub mod cache;
pub mod error;
pub mod ir;
pub mod kernels;
pub mod scalar;
pub mod targets;
pub mod validate;

pub use arena::{AlignedTextWriter, EmitWorkspace, IrStringTable, StrRef};
pub use cache::{
    CompiledArtifact, CompiledCacheStats, CompiledKernelCache, CompiledKernelKey,
    DEFAULT_KERNEL_CACHE_CAPACITY,
};
pub use error::{IrError, Result};
pub use ir::{
    BinaryOp, BindingDecl, BindingId, BindingKind, BufferAccess, BuiltinId, CompareOp,
    ComputeBuilder, ComputeModule, Inst, LogicalOp, SharedDecl, SharedId, UnaryOp, UniformField,
    VarDecl, VarId, WorkgroupSize,
};
pub use kernels::{
    build_box_filter_2d_f32_kernel, build_saxpy_f32_kernel, build_unary_map_f32_kernel,
    build_workgroup_reduce_sum_f32_kernel,
};
pub use scalar::{
    HlslTarget, IrScalar, IrType, MslTarget, PtxTarget, ScalarType, SpirvTarget, TypedValue,
    ValueId, WgslIrTarget,
};
pub use targets::spirv::{
    HEPHAESTUS_SPIRV_GENERATOR, SPIRV_MAGIC, SPIRV_VERSION_1_3, verify_spirv_binary,
};
pub use targets::{IrTarget, MultiTargetReport, compile_all_targets};
pub use validate::{
    IrCapabilities, IrModuleHash, MAX_WORKGROUP_INVOCATIONS, ModuleMetrics, validate_module,
};

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "unit tests assert IR compilation invariants directly with unwrap"
)]
mod tests {
    use super::*;
    use hephaestus_core::{DialectScalar, KernelDialect};

    #[test]
    fn zst_targets_and_dialect_scalars() {
        assert_eq!(core::mem::size_of::<SpirvTarget>(), 0);
        assert_eq!(core::mem::size_of::<WgslIrTarget>(), 0);
        assert_eq!(core::mem::size_of::<MslTarget>(), 0);
        assert_eq!(core::mem::size_of::<HlslTarget>(), 0);
        assert_eq!(core::mem::size_of::<PtxTarget>(), 0);
        assert_eq!(core::mem::size_of::<TypedValue<f32>>(), 4);

        assert_eq!(SpirvTarget::NAME, "spirv-1.3");
        assert_eq!(MslTarget::NAME, "msl-2.3");
        assert_eq!(HlslTarget::NAME, "hlsl-sm6.0");
        assert_eq!(PtxTarget::NAME, "ptx-7.8");
        assert_eq!(WgslIrTarget::NAME, "wgsl-ir");

        assert_eq!(<f32 as DialectScalar<MslTarget>>::TYPE_TOKEN, "float");
        assert_eq!(<f32 as DialectScalar<HlslTarget>>::TYPE_TOKEN, "float");
        assert_eq!(<f32 as DialectScalar<PtxTarget>>::TYPE_TOKEN, ".f32");
        assert_eq!(<f32 as DialectScalar<WgslIrTarget>>::TYPE_TOKEN, "f32");
        assert_eq!(
            <f32 as DialectScalar<SpirvTarget>>::TYPE_TOKEN,
            "OpTypeFloat 32"
        );
    }

    #[test]
    fn saxpy_compiles_to_all_five_targets_and_reuses_workspace() {
        let module = build_saxpy_f32_kernel(64).unwrap();
        assert_eq!(module.entry_point(), "saxpy_f32");
        assert_eq!(module.workgroup_size(), WorkgroupSize::new_1d(64));

        let mut ws = EmitWorkspace::with_capacity(512, 4096);
        let report = compile_all_targets(&module, &mut ws).unwrap();
        assert!(report.spirv_words > 20);
        assert!(report.wgsl_bytes > 50);
        assert!(report.msl_bytes > 50);
        assert!(report.hlsl_bytes > 50);
        assert!(report.ptx_bytes > 50);

        let spv_cap = ws.spirv_capacity_words();
        let txt_cap = ws.text_capacity_bytes();

        // Repeated lowering reuses existing 64-byte aligned arena buffers with zero growth.
        for _ in 0..16 {
            let r2 = compile_all_targets(&module, &mut ws).unwrap();
            assert_eq!(r2, report);
            assert_eq!(ws.spirv_capacity_words(), spv_cap);
            assert_eq!(ws.text_capacity_bytes(), txt_cap);
        }

        // Verify individual outputs carry target-specific contracts
        let spv = SpirvTarget::emit(&module, &mut ws).unwrap();
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(spv[1], SPIRV_VERSION_1_3);
        verify_spirv_binary(spv).unwrap();

        let wgsl = WgslIrTarget::emit(&module, &mut ws).unwrap();
        assert!(wgsl.contains("@compute @workgroup_size(64, 1, 1)"));
        assert!(wgsl.contains("fma("));

        let msl = MslTarget::emit(&module, &mut ws).unwrap();
        assert!(msl.contains("kernel void saxpy_f32("));
        assert!(msl.contains("device const float* x"));
        assert!(msl.contains("fma("));

        let hlsl = HlslTarget::emit(&module, &mut ws).unwrap();
        assert!(hlsl.contains("[numthreads(64, 1, 1)]"));
        assert!(hlsl.contains("StructuredBuffer<float> x"));
        assert!(hlsl.contains("RWStructuredBuffer<float> y"));

        let ptx = PtxTarget::emit(&module, &mut ws).unwrap();
        assert!(ptx.contains(".version 7.8"));
        assert!(ptx.contains(".visible .entry saxpy_f32("));
        assert!(ptx.contains("fma.rn.f32"));
    }

    #[test]
    fn shared_memory_reduction_and_2d_box_filter_lower_across_all_targets() {
        let reduce = build_workgroup_reduce_sum_f32_kernel(64).unwrap();
        assert!(reduce.capabilities().uses_shared_memory());
        assert!(reduce.capabilities().uses_barrier());
        assert_eq!(reduce.metrics().shared_memory_bytes, 64 * 4);

        let box2d = build_box_filter_2d_f32_kernel(8, 8).unwrap();
        assert_eq!(box2d.metrics().max_control_depth, 2);

        let mut ws = EmitWorkspace::new();
        for module in [&reduce, &box2d] {
            let report = compile_all_targets(module, &mut ws).unwrap();
            assert!(report.spirv_words > 32);
            assert!(report.wgsl_bytes > 100);
            assert!(report.msl_bytes > 100);
            assert!(report.hlsl_bytes > 100);
            assert!(report.ptx_bytes > 100);
        }

        let msl_red = MslTarget::emit(&reduce, &mut ws).unwrap();
        assert!(msl_red.contains("threadgroup float smem[64];"));
        assert!(msl_red.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));

        let ptx_red = PtxTarget::emit(&reduce, &mut ws).unwrap();
        assert!(ptx_red.contains(".shared .align 4 .b8 smem[256];"));
        assert!(ptx_red.contains("bar.sync 0;"));
    }

    #[test]
    fn compiled_kernel_cache_hits_and_bounded_eviction() {
        let saxpy = build_saxpy_f32_kernel(64).unwrap();
        let unary = build_unary_map_f32_kernel("exp_f32", UnaryOp::Exp, 64).unwrap();

        let cache = CompiledKernelCache::with_capacity(2);
        let mut ws = EmitWorkspace::new();

        let a1 = cache
            .compile_cached::<SpirvTarget>(&saxpy, &mut ws)
            .unwrap();
        assert!(a1.as_spirv().is_some());
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);

        let a2 = cache
            .compile_cached::<SpirvTarget>(&saxpy, &mut ws)
            .unwrap();
        assert_eq!(a1, a2);
        assert_eq!(cache.stats().hits, 1);

        let _ = cache
            .compile_cached::<WgslIrTarget>(&saxpy, &mut ws)
            .unwrap();
        assert_eq!(cache.stats().entries, 2);

        // 3rd unique key exceeds capacity 2 -> bounded eviction clears before insert.
        let _ = cache.compile_cached::<MslTarget>(&unary, &mut ws).unwrap();
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().entries, 1);
    }

    #[test]
    fn validator_rejects_invalid_ir_edge_cases() {
        // 1. Empty entry point
        assert!(matches!(
            ComputeBuilder::new("", WorkgroupSize::new_1d(64)).build(),
            Err(IrError::InvalidIdentifier { .. })
        ));
        // 2. Zero workgroup dim
        assert!(matches!(
            ComputeBuilder::new("k", WorkgroupSize::new_1d(0)).build(),
            Err(IrError::InvalidWorkgroupSize { .. })
        ));
        // 3. Workgroup > 1024
        assert!(matches!(
            ComputeBuilder::new("k", WorkgroupSize::new_3d(16, 16, 8)).build(),
            Err(IrError::InvalidWorkgroupSize { .. })
        ));
        // 4. Duplicate (group, binding)
        let mut b = ComputeBuilder::new("dup", WorkgroupSize::new_1d(32));
        let _ = b.storage_buffer::<f32>("a", 0, 0, BufferAccess::ReadOnly);
        let _ = b.storage_buffer::<f32>("b", 0, 0, BufferAccess::ReadWrite);
        assert!(matches!(
            b.build(),
            Err(IrError::DuplicateBinding {
                group: 0,
                binding: 0
            })
        ));

        // 5. Write to ReadOnly storage buffer
        let mut b = ComputeBuilder::new("ro_write", WorkgroupSize::new_1d(32));
        let ro = b.storage_buffer::<f32>("a", 0, 0, BufferAccess::ReadOnly);
        let idx = b.const_u32(0);
        let val = b.const_f32(1.0);
        b.store_storage(ro, idx, val);
        assert!(matches!(
            b.build(),
            Err(IrError::WriteToReadOnlyBinding { binding: 0, .. })
        ));

        // 6. Unbalanced If / EndIf
        let mut b = ComputeBuilder::new("unbalanced", WorkgroupSize::new_1d(32));
        let c = b.const_bool(true);
        b.push_raw_inst(Inst::If { cond: c.raw() });
        assert!(matches!(
            b.build(),
            Err(IrError::UnbalancedControlFlow { .. })
        ));

        // 7. Forward / out-of-bounds value ref
        let mut b = ComputeBuilder::new("bad_ref", WorkgroupSize::new_1d(32));
        b.push_raw_inst(Inst::If { cond: ValueId(99) });
        b.push_raw_inst(Inst::EndIf);
        assert!(matches!(
            b.build(),
            Err(IrError::InvalidValueRef { value_id: 99, .. })
        ));
    }

    #[test]
    fn target_capability_errors_are_explicit() {
        // f64 kernel works on SPIR-V / WGSL / HLSL / PTX, explicitly rejected on MSL 2.3
        let mut b = ComputeBuilder::new("f64_scale", WorkgroupSize::new_1d(32));
        let buf = b.storage_buffer::<f64>("buf", 0, 0, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let two = b.const_f64(2.0);
        let v = b.load_storage::<f64>(buf, gid);
        let r = b.mul(v, two);
        b.store_storage(buf, gid, r);
        let m = b.build().unwrap();
        assert!(m.capabilities().uses_f64());

        let mut ws = EmitWorkspace::new();
        assert!(SpirvTarget::emit(&m, &mut ws).is_ok());
        assert!(WgslIrTarget::emit(&m, &mut ws).is_ok());
        assert!(HlslTarget::emit(&m, &mut ws).is_ok());
        assert!(PtxTarget::emit(&m, &mut ws).is_ok());
        assert!(matches!(
            MslTarget::emit(&m, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "msl-2.3",
                ..
            })
        ));
    }

    #[test]
    fn vector_ops_and_select_lower_cleanly() {
        let mut b = ComputeBuilder::new("vec_select", WorkgroupSize::new_1d(32));
        let src = b.storage_buffer::<f32>("src", 0, 0, BufferAccess::ReadOnly);
        let dst = b.storage_buffer::<f32>("dst", 0, 1, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let x = b.load_storage::<f32>(src, gid);
        let zero = b.const_f32(0.0);
        let neg = b.unary(UnaryOp::Neg, x);
        let pos_cond = b.compare(CompareOp::Gt, x, zero);
        let abs_x = b.select(pos_cond, x, neg);
        let vec2 = b.vec_construct(IrType::Vec2(ScalarType::F32), &[abs_x.raw(), zero.raw()]);
        let lane0 = b.vec_extract(vec2, 0);
        b.store_storage_raw(dst, gid.raw(), lane0);
        let m = b.build().unwrap();
        assert!(m.capabilities().uses_vectors());

        let mut ws = EmitWorkspace::new();
        assert!(SpirvTarget::emit(&m, &mut ws).is_ok());
        let wgsl = WgslIrTarget::emit(&m, &mut ws).unwrap();
        // Verify select argument order in WGSL: select(false, true, cond)
        assert!(wgsl.contains("select(_v"));
        assert!(MslTarget::emit(&m, &mut ws).is_ok());
        assert!(HlslTarget::emit(&m, &mut ws).is_ok());
        assert!(matches!(
            PtxTarget::emit(&m, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "ptx-7.8",
                ..
            })
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn emitted_msl_compiles_with_apple_metal_compiler() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let metal_ok = Command::new("xcrun")
            .args(["metal", "--version"])
            .output()
            .is_ok_and(|o| o.status.success());
        if !metal_ok {
            return;
        }

        let kernels = [
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("tanh_f32", UnaryOp::Tanh, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
        ];
        let mut ws = EmitWorkspace::new();
        for kernel in &kernels {
            let msl = MslTarget::emit(kernel, &mut ws).unwrap();
            let mut child = Command::new("xcrun")
                .args([
                    "metal",
                    "-std=macos-metal2.3",
                    "-c",
                    "-x",
                    "metal",
                    "-",
                    "-o",
                    "/dev/null",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(msl.as_bytes())
                .unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "xcrun metal failed for '{}':\n{}\n--- MSL ---\n{msl}",
                kernel.entry_point(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
