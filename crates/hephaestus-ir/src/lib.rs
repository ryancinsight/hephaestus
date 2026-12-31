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

pub mod adaptive;
pub mod arena;
pub mod cache;
pub mod error;
pub mod fusion;
pub mod ir;
pub mod kernels;
pub mod scalar;
pub mod targets;
pub mod validate;

pub use adaptive::{
    AdaptiveKernelPlanner, AdaptiveKernelTuner, AdaptiveTunerStats, DEFAULT_TUNER_CAPACITY,
    FusionPolicy, KernelShapeHint, KernelSpecialization,
};
pub use arena::{AlignedTextWriter, EmitWorkspace, IrStringTable, StrRef};
pub use cache::{
    CompiledArtifact, CompiledCacheStats, CompiledKernelCache, CompiledKernelKey,
    DEFAULT_KERNEL_CACHE_CAPACITY,
};
pub use error::{IrError, Result};
pub use fusion::{
    ConstF32, ConstI32, ConstScalarF32, ConstU32, ExprAdd, ExprClamp, ExprDiv, ExprFma,
    ExprGeluTanh, ExprMax, ExprMin, ExprMul, ExprNode, ExprNodeId, ExprRelu, ExprSigmoid, ExprSilu,
    ExprSquare, ExprSub, ExprUnary, FusedEvalContext, FusedExprGraph, Input, IrExpr, IrExprExt,
    Literal, ReduceOp, UniformScalar, synthesize_fused_elementwise,
    synthesize_fused_graph_elementwise, synthesize_fused_graph_map_reduce,
    synthesize_fused_map_reduce,
};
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
        assert!(ptx_red.contains(".shared .align 4 .b8 smem$reduce_sum_f32$smem[256];"));
        assert!(ptx_red.contains("mov.u64 %rd_s0, smem$reduce_sum_f32$smem;"));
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

        // 3rd unique key exceeds capacity 2 -> FIFO evicts oldest (saxpy SPIR-V) while keeping WGSL hit.
        let _ = cache.compile_cached::<MslTarget>(&unary, &mut ws).unwrap();
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.get::<SpirvTarget>(&saxpy).is_none());
        assert!(cache.get::<WgslIrTarget>(&saxpy).is_some());
        assert!(cache.get::<MslTarget>(&unary).is_some());
    }

    #[test]
    fn validator_rejects_uniform_field_past_block_size_and_hlsl_wraps_packoffset() {
        let mut b = ComputeBuilder::new("oob_uniform", WorkgroupSize::new_1d(32));
        let u = b.uniform_buffer("u", 0, 0, &[("a", IrType::Scalar(ScalarType::F32))]);
        let dst = b.storage_buffer::<f32>("dst", 0, 1, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let x = b.load_uniform::<f32>(u, 0);
        b.store_storage(dst, gid, x);
        let mut module = b.build().unwrap();
        if let BindingKind::Uniform { byte_size, .. } = &mut module.bindings[0].kind {
            *byte_size = 2;
        }
        assert!(matches!(
            validate_module(&module),
            Err(IrError::TypeMismatch { .. })
        ));

        // Verify overflowing f16 vector uniform fields pack at exact byte offsets without panicking.
        let mut h = ComputeBuilder::new("hlsl_f16_wrap", WorkgroupSize::new_1d(32));
        let dst_h = h.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let uh = h.uniform_buffer(
            "u",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F32)),
                ("b", IrType::Scalar(ScalarType::F32)),
                ("c", IrType::Vec3(ScalarType::F16)),
            ],
        );
        let gid_h = h.builtin(BuiltinId::GlobalIdX);
        let uc = h.load_uniform_raw(uh, 2);
        let uc0 = h.vec_extract(uc, 0);
        let ucf = h.cast_raw(uc0, ScalarType::F32);
        h.store_storage_raw(dst_h, gid_h.raw(), ucf);
        let hm = h.build().unwrap();
        let mut ws = EmitWorkspace::new();
        let hlsl = HlslTarget::emit(&hm, &mut ws).unwrap();
        assert!(hlsl.contains("packoffset(c0.z)"), "{hlsl}");
        assert!(hlsl.contains("packoffset(c0.w)"), "{hlsl}");

        // Also confirm a forced offset-12 `Vec3(F16)` wraps slot 1 cleanly onto `c1` without panic.
        let mut h2 = ComputeBuilder::new("hlsl_f16_cross_reg", WorkgroupSize::new_1d(32));
        let dst_h2 = h2.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let uh2 = h2.uniform_buffer(
            "u",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F32)),
                ("b", IrType::Scalar(ScalarType::F32)),
                ("c", IrType::Scalar(ScalarType::F32)),
                ("d", IrType::Vec3(ScalarType::F16)),
            ],
        );
        let gid_h2 = h2.builtin(BuiltinId::GlobalIdX);
        let ud2 = h2.load_uniform_raw(uh2, 3);
        let ud20 = h2.vec_extract(ud2, 0);
        let ud2f = h2.cast_raw(ud20, ScalarType::F32);
        h2.store_storage_raw(dst_h2, gid_h2.raw(), ud2f);
        let mut hm2 = h2.build().unwrap();
        hm2.uniform_fields[3].offset = 12;
        let hlsl2 = HlslTarget::emit(&hm2, &mut ws).unwrap();
        assert!(hlsl2.contains("packoffset(c0.w)"), "{hlsl2}");
        assert!(hlsl2.contains("packoffset(c1)"), "{hlsl2}");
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
        // f64 arithmetic works on SPIR-V / PTX (and HLSL rejects f64 fract/rounding intrinsics),
        // explicitly rejected on WGSL and MSL 2.3
        let mut b = ComputeBuilder::new("f64_scale", WorkgroupSize::new_1d(32));
        let buf = b.storage_buffer::<f64>("buf", 0, 0, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let two = b.const_f64(2.0);
        let v = b.load_storage::<f64>(buf, gid);
        let r = b.mul(v, two);
        let fr = b.unary(UnaryOp::Fract, r);
        b.store_storage(buf, gid, fr);
        let m = b.build().unwrap();
        assert!(m.capabilities().uses_f64());

        let mut ws = EmitWorkspace::new();
        assert!(SpirvTarget::emit(&m, &mut ws).is_ok());
        assert!(matches!(
            HlslTarget::emit(&m, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "hlsl-sm6.0",
                ..
            })
        ));
        let ptx = PtxTarget::emit(&m, &mut ws).unwrap();
        assert!(ptx.contains("cvt.rmi.f64.f64 %d_tmp0"));
        assert!(!ptx.contains("cvt.rmi.f64.f64 %f_tmp0"));
        assert!(matches!(
            WgslIrTarget::emit(&m, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "wgsl-ir",
                ..
            })
        ));
        assert!(matches!(
            MslTarget::emit(&m, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "msl-2.3",
                ..
            })
        ));

        // f64 transcendentals are explicitly rejected by SPIR-V, PTX, and HLSL rather than emitting invalid ops
        let mut b2 = ComputeBuilder::new("f64_exp", WorkgroupSize::new_1d(32));
        let buf2 = b2.storage_buffer::<f64>("buf", 0, 0, BufferAccess::ReadWrite);
        let gid2 = b2.builtin(BuiltinId::GlobalIdX);
        let v2 = b2.load_storage::<f64>(buf2, gid2);
        let e2 = b2.unary(UnaryOp::Exp, v2);
        b2.store_storage(buf2, gid2, e2);
        let m2 = b2.build().unwrap();
        assert!(matches!(
            SpirvTarget::emit(&m2, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "spirv-1.3",
                ..
            })
        ));
        assert!(matches!(
            PtxTarget::emit(&m2, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "ptx-7.8",
                ..
            })
        ));
        assert!(matches!(
            HlslTarget::emit(&m2, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "hlsl-sm6.0",
                ..
            })
        ));

        // bf16 is explicitly rejected across all 5 baseline targets (incl. MSL 2.3 where `bfloat` requires Metal 3.1)
        let mut b_bf = ComputeBuilder::new("bf16_unsupported", WorkgroupSize::new_1d(32));
        let _bf_buf = b_bf.storage_buffer::<eunomia::Bf16>("bf", 0, 0, BufferAccess::ReadWrite);
        let m_bf = b_bf.build().unwrap();
        assert!(m_bf.capabilities().uses_bf16());
        assert!(matches!(
            SpirvTarget::emit(&m_bf, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "spirv-1.3",
                ..
            })
        ));
        assert!(matches!(
            WgslIrTarget::emit(&m_bf, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "wgsl-ir",
                ..
            })
        ));
        assert!(matches!(
            MslTarget::emit(&m_bf, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "msl-2.3",
                ..
            })
        ));
        assert!(matches!(
            HlslTarget::emit(&m_bf, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "hlsl-sm6.0",
                ..
            })
        ));
        assert!(matches!(
            PtxTarget::emit(&m_bf, &mut ws),
            Err(IrError::UnsupportedByTarget {
                target: "ptx-7.8",
                ..
            })
        ));
    }

    #[test]
    fn validator_enforces_ssa_scope_dominance_and_host_shareable_contracts() {
        // 1. Value defined inside If cannot escape past EndIf
        let mut b = ComputeBuilder::new("escape_if", WorkgroupSize::new_1d(32));
        let dst = b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let c = b.const_bool(true);
        let mut leaked = ValueId(0);
        b.if_then(c, |b| {
            leaked = b.const_f32(1.0).raw();
        });
        b.store_storage_raw(dst, gid.raw(), leaked);
        assert!(matches!(b.build(), Err(IrError::InvalidValueRef { .. })));

        // 2. Value defined inside Then branch cannot be used in Else branch
        let mut b = ComputeBuilder::new("escape_then_to_else", WorkgroupSize::new_1d(32));
        let dst = b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let c = b.const_bool(true);
        let leaked = core::cell::Cell::new(ValueId(0));
        b.if_else(
            c,
            |b| {
                leaked.set(b.const_f32(1.0).raw());
            },
            |b| {
                b.store_storage_raw(dst, gid.raw(), leaked.get());
            },
        );
        assert!(matches!(b.build(), Err(IrError::InvalidValueRef { .. })));

        // 3. Value defined inside ForRange cannot escape past EndFor
        let mut b = ComputeBuilder::new("escape_for", WorkgroupSize::new_1d(32));
        let dst = b.storage_buffer::<u32>("dst", 0, 0, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let z = b.const_u32(0);
        let n = b.const_u32(4);
        let one = b.const_u32(1);
        let mut leaked = ValueId(0);
        b.for_range(z, n, one, |_b, iv| {
            leaked = iv.raw();
        });
        b.store_storage_raw(dst, gid.raw(), leaked);
        assert!(matches!(b.build(), Err(IrError::InvalidValueRef { .. })));

        // 4. Non-host-shareable bool rejected in storage, uniform, and shared memory
        let mut b = ComputeBuilder::new("bool_buf", WorkgroupSize::new_1d(32));
        let _ = b.storage_buffer::<bool>("flags", 0, 0, BufferAccess::ReadWrite);
        assert!(matches!(b.build(), Err(IrError::TypeMismatch { .. })));

        let mut b = ComputeBuilder::new("bool_uni", WorkgroupSize::new_1d(32));
        let _ = b.uniform_buffer("u", 0, 0, &[("flag", IrType::Scalar(ScalarType::Bool))]);
        assert!(matches!(b.build(), Err(IrError::TypeMismatch { .. })));

        let mut b = ComputeBuilder::new("bool_smem", WorkgroupSize::new_1d(32));
        let _ = b.shared_array::<bool>("s", 32);
        assert!(matches!(b.build(), Err(IrError::TypeMismatch { .. })));

        // 5. Ordering compare on bool rejected; bitcast involving bool rejected
        let mut b = ComputeBuilder::new("bool_lt", WorkgroupSize::new_1d(32));
        let t = b.const_bool(true);
        let f = b.const_bool(false);
        let _ = b.compare(CompareOp::Lt, t, f);
        assert!(matches!(b.build(), Err(IrError::TypeMismatch { .. })));

        let mut b = ComputeBuilder::new("bool_bitcast", WorkgroupSize::new_1d(32));
        let t = b.const_bool(true);
        let _ = b.bitcast::<bool, u32>(t);
        assert!(matches!(b.build(), Err(IrError::TypeMismatch { .. })));

        // 6. Duplicate binding name, empty uniform block, reserved identifier rejected
        let mut b = ComputeBuilder::new("dup_names", WorkgroupSize::new_1d(32));
        let _ = b.storage_buffer::<f32>("buf", 0, 0, BufferAccess::ReadOnly);
        let _ = b.storage_buffer::<f32>("buf", 0, 1, BufferAccess::ReadWrite);
        assert!(matches!(b.build(), Err(IrError::InvalidIdentifier { .. })));

        let mut b = ComputeBuilder::new("empty_uni", WorkgroupSize::new_1d(32));
        let _ = b.uniform_buffer("u", 0, 0, &[]);
        assert!(matches!(b.build(), Err(IrError::InvalidResourceRef { .. })));

        let mut b = ComputeBuilder::new("reserved_ident", WorkgroupSize::new_1d(32));
        let _ = b.storage_buffer::<f32>("_gid", 0, 0, BufferAccess::ReadOnly);
        assert!(matches!(b.build(), Err(IrError::InvalidIdentifier { .. })));

        // 7. BreakIf inside ForRange nested inside Loop rejected (prevents cross-target divergence)
        let mut b = ComputeBuilder::new("break_in_for", WorkgroupSize::new_1d(32));
        let z = b.const_u32(0);
        let n = b.const_u32(4);
        let one = b.const_u32(1);
        let c = b.const_bool(true);
        b.loop_block(|b| {
            b.for_range(z, n, one, |b, _| {
                b.break_if(c);
            });
            b.break_if(c);
        });
        assert!(matches!(
            b.build(),
            Err(IrError::UnbalancedControlFlow { .. })
        ));
    }

    #[test]
    fn target_isa_edge_cases_lower_accurately() {
        let mut b = ComputeBuilder::new("isa_edges", WorkgroupSize::new_1d(32));
        let src = b.storage_buffer::<f32>("src", 0, 0, BufferAccess::ReadOnly);
        let dst = b.storage_buffer::<f32>("dst", 0, 1, BufferAccess::ReadWrite);
        let dst_i = b.storage_buffer::<i32>("dst_i", 0, 2, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let idx_i = b.cast::<u32, i32>(gid);
        let x = b.load_storage_raw(src, idx_i.raw());
        let three = b.const_f32(3.0);
        let rem = b.binary_raw(BinaryOp::Rem, x, three.raw());
        let ne_f = b.compare_raw(CompareOp::Ne, x, three.raw());
        let t = b.const_bool(true);
        let eq_b = b.compare(CompareOp::Eq, TypedValue::<bool>::from_raw(ne_f), t);
        let sel_b = b.select(eq_b, t, TypedValue::<bool>::from_raw(ne_f));
        let min_i = b.const_i32(i32::MIN);
        let two_i = b.const_i32(2);
        let shl_i = b.binary(BinaryOp::Shl, min_i, two_i);
        let shr_i = b.binary(BinaryOp::Shr, shl_i, two_i);
        let out_i = b.select(sel_b, shr_i, min_i);
        b.store_storage_raw(dst, idx_i.raw(), rem);
        b.store_storage(dst_i, gid, out_i);
        let m = b.build().unwrap();

        let mut ws = EmitWorkspace::new();
        let spv = SpirvTarget::emit(&m, &mut ws).unwrap();
        verify_spirv_binary(spv).unwrap();

        let wgsl = WgslIrTarget::emit(&m, &mut ws).unwrap();
        assert!(wgsl.contains("(-2147483647i - 1i)"));
        assert!(wgsl.contains("<< u32("));
        assert!(wgsl.contains(">> u32("));

        let msl = MslTarget::emit(&m, &mut ws).unwrap();
        assert!(msl.contains("(-2147483647 - 1)"));

        let hlsl = HlslTarget::emit(&m, &mut ws).unwrap();
        assert!(hlsl.contains("(-2147483647 - 1)"));
        assert!(hlsl.contains("fmod("));

        let ptx = PtxTarget::emit(&m, &mut ws).unwrap();
        assert!(ptx.contains("mul.wide.s32 %rd_soff"));
        assert!(!ptx.contains("mul.wide.u32 %rd_off, %s_v"));
        assert!(!ptx.contains("rem.f32"));
        assert!(!ptx.contains("selp.pred"));
        assert!(!ptx.contains("setp.eq.pred"));
        assert!(ptx.contains("setp.neu.f32"));
        assert!(ptx.contains("xor.pred"));
        assert!(ptx.contains("shl.b32"));
        assert!(ptx.contains("shr.s32"));

        // Widening f32 -> f64 must NOT emit `.rn` in PTX; HLSL NaN must emit `asdouble`
        let mut b64 = ComputeBuilder::new("f64_cast_nan", WorkgroupSize::new_1d(32));
        let f_in = b64.const_f32(1.5);
        let d_up = b64.cast::<f32, f64>(f_in);
        let _f_dn = b64.cast::<f64, f32>(d_up);
        let _nan64 = b64.const_f64(f64::NAN);
        let m64 = b64.build().unwrap();
        let ptx64 = PtxTarget::emit(&m64, &mut ws).unwrap();
        assert!(ptx64.contains("cvt.f64.f32 "));
        assert!(!ptx64.contains("cvt.rn.f64.f32"));
        assert!(ptx64.contains("cvt.rn.f32.f64 "));
        let hlsl64 = HlslTarget::emit(&m64, &mut ws).unwrap();
        assert!(hlsl64.contains("asdouble("));
        assert!(!hlsl64.contains("= NaN;"));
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

        let xcrun_metal_ok = Command::new("xcrun")
            .args(["metal", "--version"])
            .output()
            .is_ok_and(|o| o.status.success());

        // Fallback to Apple's live Metal.framework compiler (`MTLDevice::newLibraryWithSource`)
        // when the offline `xcrun metal` CLI toolchain component is not installed.
        let runtime_checker = if xcrun_metal_ok {
            None
        } else {
            let tmp = std::env::temp_dir();
            let src_path = tmp.join(format!("hephaestus_ir_msl_check_{}.m", std::process::id()));
            let bin_path = tmp.join(format!("hephaestus_ir_msl_check_{}", std::process::id()));
            let objc_src = r#"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { return 2; }
        NSData *data = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
        NSString *msl = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion2_3;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        return 0;
    }
}
"#;
            let compiled = std::fs::write(&src_path, objc_src).is_ok()
                && Command::new("clang")
                    .args([
                        "-fobjc-arc",
                        "-framework",
                        "Foundation",
                        "-framework",
                        "Metal",
                    ])
                    .arg(&src_path)
                    .arg("-o")
                    .arg(&bin_path)
                    .output()
                    .is_ok_and(|o| o.status.success());
            let _ = std::fs::remove_file(&src_path);
            if compiled {
                Some(bin_path)
            } else {
                let _ = std::fs::remove_file(&bin_path);
                return;
            }
        };

        let mut edge_b = ComputeBuilder::new("msl_edge_ops", WorkgroupSize::new_1d(32));
        let dst_i = edge_b.storage_buffer::<i32>("dst_i", 0, 0, BufferAccess::ReadWrite);
        let gid = edge_b.builtin(BuiltinId::GlobalIdX);
        let min_i = edge_b.const_i32(i32::MIN);
        let two = edge_b.const_i32(2);
        let sh = edge_b.binary(BinaryOp::Shr, min_i, two);
        edge_b.store_storage(dst_i, gid, sh);
        let edge_mod = edge_b.build().unwrap();

        let mut vec_u_b = ComputeBuilder::new("msl_vec3_zero_init", WorkgroupSize::new_1d(32));
        let v3_src = vec_u_b.storage_buffer_ty(
            "src3",
            0,
            0,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadOnly,
        );
        let v3_dst = vec_u_b.storage_buffer_ty(
            "dst3",
            0,
            1,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadWrite,
        );
        let u_mix = vec_u_b.uniform_buffer(
            "u",
            0,
            2,
            &[
                ("a", IrType::Scalar(ScalarType::F32)),
                ("b", IrType::Vec2(ScalarType::F32)),
                ("c", IrType::Vec3(ScalarType::F32)),
                ("d", IrType::Scalar(ScalarType::F32)),
            ],
        );
        let vgid = vec_u_b.builtin(BuiltinId::GlobalIdX);
        let z_bool = vec_u_b.alloc_var_ty(IrType::Scalar(ScalarType::Bool));
        let z_vec3 = vec_u_b.alloc_var_ty(IrType::Vec3(ScalarType::F32));
        let _zb = vec_u_b.load_var::<bool>(z_bool);
        let zv = vec_u_b.load_var_raw(z_vec3);
        let uc = vec_u_b.load_uniform_raw(u_mix, 2);
        let s3 = vec_u_b.load_storage_raw(v3_src, vgid.raw());
        let sum3 = vec_u_b.binary_raw(BinaryOp::Add, s3, uc);
        let out3 = vec_u_b.binary_raw(BinaryOp::Add, sum3, zv);
        vec_u_b.store_storage_raw(v3_dst, vgid.raw(), out3);
        let vec_u_mod = vec_u_b.build().unwrap();

        let mut f16_u_b = ComputeBuilder::new("msl_f16_uniform_layout", WorkgroupSize::new_1d(32));
        let f16_dst = f16_u_b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let f16_u = f16_u_b.uniform_buffer(
            "u",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F16)),
                ("b", IrType::Scalar(ScalarType::F16)),
                ("c", IrType::Vec3(ScalarType::F16)),
                ("d", IrType::Scalar(ScalarType::F16)),
            ],
        );
        let fgid = f16_u_b.builtin(BuiltinId::GlobalIdX);
        let z_h = f16_u_b.alloc_var_ty(IrType::Scalar(ScalarType::F16));
        let z_h3 = f16_u_b.alloc_var_ty(IrType::Vec3(ScalarType::F16));
        let zh = f16_u_b.load_var_raw(z_h);
        let zh3 = f16_u_b.load_var_raw(z_h3);
        let zh3_x = f16_u_b.vec_extract(zh3, 0);
        let ha = f16_u_b.load_uniform_raw(f16_u, 0);
        let hb = f16_u_b.load_uniform_raw(f16_u, 1);
        let hc = f16_u_b.load_uniform_raw(f16_u, 2);
        let hd = f16_u_b.load_uniform_raw(f16_u, 3);
        let hc_z = f16_u_b.vec_extract(hc, 2);
        let fa = f16_u_b.cast_raw(ha, ScalarType::F32);
        let fb = f16_u_b.cast_raw(hb, ScalarType::F32);
        let fc = f16_u_b.cast_raw(hc_z, ScalarType::F32);
        let fd = f16_u_b.cast_raw(hd, ScalarType::F32);
        let fzh = f16_u_b.cast_raw(zh, ScalarType::F32);
        let fzh3 = f16_u_b.cast_raw(zh3_x, ScalarType::F32);
        let s0 = f16_u_b.binary_raw(BinaryOp::Add, fa, fb);
        let s1 = f16_u_b.binary_raw(BinaryOp::Add, s0, fc);
        let s2 = f16_u_b.binary_raw(BinaryOp::Add, s1, fd);
        let s3 = f16_u_b.binary_raw(BinaryOp::Add, s2, fzh);
        let s4 = f16_u_b.binary_raw(BinaryOp::Add, s3, fzh3);
        f16_u_b.store_storage_raw(f16_dst, fgid.raw(), s4);
        let f16_u_mod = f16_u_b.build().unwrap();

        let fused_elem = synthesize_fused_elementwise(
            "fused_fma_silu_u4",
            Input::<0, f32>::new()
                .fma(UniformScalar::<0, f32>::new(), Input::<1, f32>::new())
                .add(UniformScalar::<1, f32>::new())
                .silu(),
            2,
            2,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 4,
                fusion_policy: FusionPolicy::Aggressive,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();
        let fused_mr = synthesize_fused_map_reduce(
            "fused_sqdiff_sum",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).square(),
            ReduceOp::Sum,
            2,
            0,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 2,
                fusion_policy: FusionPolicy::Aggressive,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();

        let fused_mr_max = synthesize_fused_map_reduce(
            "fused_absdiff_max",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).abs(),
            ReduceOp::Max,
            2,
            0,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 1,
                fusion_policy: FusionPolicy::Balanced,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();
        let fused_mr_min = synthesize_fused_map_reduce(
            "fused_absdiff_min",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).abs(),
            ReduceOp::Min,
            2,
            0,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 1,
                fusion_policy: FusionPolicy::Balanced,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();

        let kernels = [
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("tanh_f32", UnaryOp::Tanh, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
            edge_mod,
            vec_u_mod,
            f16_u_mod,
            fused_elem,
            fused_mr,
            fused_mr_max,
            fused_mr_min,
        ];
        let mut ws = EmitWorkspace::new();
        for kernel in &kernels {
            let mut msl = MslTarget::emit(kernel, &mut ws).unwrap().to_owned();
            // Inject compile-time `static_assert(offsetof(...))` checks for every uniform
            // field so Apple's Metal 2.3 compiler proves exact byte-offset parity with IR.
            for (bi, bdecl) in kernel.bindings().iter().enumerate() {
                if matches!(bdecl.kind, BindingKind::Uniform { .. }) {
                    for f in kernel.uniform_fields(BindingId(u16::try_from(bi).unwrap())) {
                        use core::fmt::Write as _;
                        writeln!(
                            msl,
                            "static_assert(__builtin_offsetof(_UniformBlock{bi}, {}) == {}, \"uniform offset mismatch\");",
                            kernel.str(f.name),
                            f.offset
                        )
                        .unwrap();
                    }
                }
            }
            let mut cmd = if let Some(ref checker) = runtime_checker {
                Command::new(checker)
            } else {
                let mut c = Command::new("xcrun");
                c.args([
                    "metal",
                    "-std=macos-metal2.3",
                    "-c",
                    "-x",
                    "metal",
                    "-",
                    "-o",
                    "/dev/null",
                ]);
                c
            };
            let mut child = cmd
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
            if out.status.code() == Some(2) {
                // Headless macOS VM without a Metal device
                break;
            }
            assert!(
                out.status.success(),
                "Apple Metal MSL 2.3 compilation failed for '{}':\n{}\n--- MSL ---\n{msl}",
                kernel.entry_point(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        if let Some(ref checker) = runtime_checker {
            let _ = std::fs::remove_file(checker);
        }
    }

    #[test]
    fn local_vars_are_deterministically_zero_initialized_across_all_targets() {
        // 1. Scalar local variables (bool, i32, u32, f32) read without prior StoreVar
        let mut b = ComputeBuilder::new("zero_init_scalars", WorkgroupSize::new_1d(32));
        let dst_i = b.storage_buffer::<i32>("dst_i", 0, 0, BufferAccess::ReadWrite);
        let dst_u = b.storage_buffer::<u32>("dst_u", 0, 1, BufferAccess::ReadWrite);
        let dst_f = b.storage_buffer::<f32>("dst_f", 0, 2, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let vb = b.alloc_var_ty(IrType::Scalar(ScalarType::Bool));
        let vi = b.alloc_var_ty(IrType::Scalar(ScalarType::I32));
        let vu = b.alloc_var_ty(IrType::Scalar(ScalarType::U32));
        let vf = b.alloc_var_ty(IrType::Scalar(ScalarType::F32));
        let rb = b.load_var::<bool>(vb);
        let ri = b.load_var::<i32>(vi);
        let ru = b.load_var::<u32>(vu);
        let rf = b.load_var::<f32>(vf);
        let one_i = b.const_i32(1);
        let sel_i = b.select(rb, one_i, ri);
        b.store_storage(dst_i, gid, sel_i);
        b.store_storage(dst_u, gid, ru);
        b.store_storage(dst_f, gid, rf);
        let m = b.build().unwrap();

        let mut ws = EmitWorkspace::new();
        let spv = SpirvTarget::emit(&m, &mut ws).unwrap();
        verify_spirv_binary(spv).unwrap();
        // Verify OpConstantNull (opcode 46) is emitted for deterministic SPIR-V zero-init.
        assert!(
            spv[5..].iter().any(|&w| (w & 0xFFFF) == 46),
            "SPIR-V must emit OpConstantNull for local variable zero-initialization"
        );

        let wgsl = WgslIrTarget::emit(&m, &mut ws).unwrap();
        assert!(wgsl.contains("var _l0: bool = bool();"));
        assert!(wgsl.contains("var _l1: i32 = i32();"));
        assert!(wgsl.contains("var _l2: u32 = u32();"));
        assert!(wgsl.contains("var _l3: f32 = f32();"));

        let msl = MslTarget::emit(&m, &mut ws).unwrap();
        assert!(msl.contains("bool _l0 = bool(0);"));
        assert!(msl.contains("int _l1 = int(0);"));
        assert!(msl.contains("uint _l2 = uint(0);"));
        assert!(msl.contains("float _l3 = float(0);"));

        let hlsl = HlslTarget::emit(&m, &mut ws).unwrap();
        assert!(hlsl.contains("bool _l0 = (bool)0;"));
        assert!(hlsl.contains("int _l1 = (int)0;"));
        assert!(hlsl.contains("uint _l2 = (uint)0;"));
        assert!(hlsl.contains("float _l3 = (float)0;"));

        let ptx = PtxTarget::emit(&m, &mut ws).unwrap();
        assert!(ptx.contains("mov.u32 %u_tmp0, 0;\n    setp.ne.u32 %p_l0, %u_tmp0, 0;"));
        assert!(!ptx.contains("setp.ne.u32 %p_l0, 0, 0;"));
        assert!(ptx.contains("mov.s32 %s_l1, 0;"));
        assert!(ptx.contains("mov.u32 %u_l2, 0;"));
        assert!(ptx.contains("mov.f32 %f_l3, 0f00000000;"));

        // Verify ConstBool also avoids PTX illegal dual-immediate `setp`
        let mut b_cb = ComputeBuilder::new("ptx_const_bool", WorkgroupSize::new_1d(32));
        let cb_dst = b_cb.storage_buffer::<u32>("dst", 0, 0, BufferAccess::ReadWrite);
        let cb_gid = b_cb.builtin(BuiltinId::GlobalIdX);
        let cb_t = b_cb.const_bool(true);
        let cb_f = b_cb.const_bool(false);
        let cb_or = b_cb.logical(LogicalOp::Or, cb_t, cb_f);
        let cb_1 = b_cb.const_u32(1);
        let cb_0 = b_cb.const_u32(0);
        let cb_sel = b_cb.select(cb_or, cb_1, cb_0);
        b_cb.store_storage(cb_dst, cb_gid, cb_sel);
        let m_cb = b_cb.build().unwrap();
        let ptx_cb = PtxTarget::emit(&m_cb, &mut ws).unwrap();
        assert!(ptx_cb.contains("mov.u32 %u_tmp0, 1;\n    setp.ne.u32 %p_v1, %u_tmp0, 0;"));
        assert!(ptx_cb.contains("mov.u32 %u_tmp0, 0;\n    setp.ne.u32 %p_v2, %u_tmp0, 0;"));
        assert!(!ptx_cb.contains(", 1, 0;"));
        assert!(!ptx_cb.contains(", 0, 0;"));

        // 2. f64 local variable zero-init on SPIR-V, HLSL, and PTX
        let mut b64 = ComputeBuilder::new("zero_init_f64", WorkgroupSize::new_1d(32));
        let dst_d = b64.storage_buffer::<f64>("dst_d", 0, 0, BufferAccess::ReadWrite);
        let gid64 = b64.builtin(BuiltinId::GlobalIdX);
        let vd = b64.alloc_var_ty(IrType::Scalar(ScalarType::F64));
        let rd = b64.load_var::<f64>(vd);
        b64.store_storage(dst_d, gid64, rd);
        let m64 = b64.build().unwrap();
        verify_spirv_binary(SpirvTarget::emit(&m64, &mut ws).unwrap()).unwrap();
        let hlsl64 = HlslTarget::emit(&m64, &mut ws).unwrap();
        assert!(hlsl64.contains("double _l0 = (double)0;"));
        let ptx64 = PtxTarget::emit(&m64, &mut ws).unwrap();
        assert!(ptx64.contains("mov.f64 %d_l0, 0d0000000000000000;"));

        // 3. Vec3 local variable zero-init on SPIR-V, WGSL, MSL, and HLSL
        let mut bv = ComputeBuilder::new("zero_init_vec3", WorkgroupSize::new_1d(32));
        let dst_v = bv.storage_buffer_ty(
            "dst_v",
            0,
            0,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadWrite,
        );
        let gidv = bv.builtin(BuiltinId::GlobalIdX);
        let vv = bv.alloc_var_ty(IrType::Vec3(ScalarType::F32));
        let rv = bv.load_var_raw(vv);
        bv.store_storage_raw(dst_v, gidv.raw(), rv);
        let mv = bv.build().unwrap();
        verify_spirv_binary(SpirvTarget::emit(&mv, &mut ws).unwrap()).unwrap();
        assert!(
            WgslIrTarget::emit(&mv, &mut ws)
                .unwrap()
                .contains("var _l0: vec3<f32> = vec3<f32>();")
        );
        assert!(
            MslTarget::emit(&mv, &mut ws)
                .unwrap()
                .contains("float3 _l0 = float3(0);")
        );
        assert!(
            HlslTarget::emit(&mv, &mut ws)
                .unwrap()
                .contains("float3 _l0 = (float3)0;")
        );
    }

    #[test]
    fn hlsl_vec3_storage_stride_and_cbuffer_packoffset_match_std140_layout() {
        let mut b = ComputeBuilder::new("hlsl_layout_parity", WorkgroupSize::new_1d(32));
        let src3 = b.storage_buffer_ty(
            "src3",
            0,
            0,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadOnly,
        );
        let dst3 = b.storage_buffer_ty(
            "dst3",
            0,
            1,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadWrite,
        );
        let dst3_h = b.storage_buffer_ty(
            "dst3_h",
            0,
            2,
            IrType::Vec3(ScalarType::F16),
            BufferAccess::ReadWrite,
        );
        let u0 = b.uniform_buffer(
            "u0",
            0,
            3,
            &[
                ("a", IrType::Scalar(ScalarType::F32)),   // offset 0  -> c0
                ("b", IrType::Vec2(ScalarType::F32)),     // offset 8  -> c0.z
                ("c", IrType::Scalar(ScalarType::F32)),   // offset 16 -> c1
                ("d", IrType::Vec3(ScalarType::F32)),     // offset 32 -> c2
                ("e", IrType::Scalar(ScalarType::F32)),   // offset 44 -> c2.w
                ("len", IrType::Scalar(ScalarType::U32)), // offset 48 -> c3
            ],
        );
        let u1 = b.uniform_buffer(
            "u1",
            0,
            4,
            &[("len", IrType::Scalar(ScalarType::U32))], // offset 0 -> c0 (same field name `len`)
        );
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let _ua = b.load_uniform::<f32>(u0, 0);
        let _ub = b.load_uniform_raw(u0, 1);
        let _uc = b.load_uniform::<f32>(u0, 2);
        let ud = b.load_uniform_raw(u0, 3);
        let _ue = b.load_uniform::<f32>(u0, 4);
        let _ul0 = b.load_uniform::<u32>(u0, 5);
        let _ul1 = b.load_uniform::<u32>(u1, 0);
        let v3 = b.load_storage_raw(src3, gid.raw());
        let sum3 = b.binary_raw(BinaryOp::Add, v3, ud);
        b.store_storage_raw(dst3, gid.raw(), sum3);
        let _ = dst3_h;
        let m = b.build().unwrap();

        // Check uniform offsets recorded by ComputeBuilder
        let f0 = m.uniform_fields(u0);
        assert_eq!(f0[0].offset, 0);
        assert_eq!(f0[1].offset, 8);
        assert_eq!(f0[2].offset, 16);
        assert_eq!(f0[3].offset, 32);
        assert_eq!(f0[4].offset, 44);
        assert_eq!(f0[5].offset, 48);

        let mut ws = EmitWorkspace::new();
        verify_spirv_binary(SpirvTarget::emit(&m, &mut ws).unwrap()).unwrap();

        let hlsl = HlslTarget::emit(&m, &mut ws).unwrap();
        // Vec3 storage buffers wrapped in 4-lane-padded structs (16B for float3, 8B for float16_t3)
        assert!(hlsl.contains("struct _StorageElem0 {\n    float3 value;\n    float _pad0;\n};"));
        assert!(hlsl.contains("StructuredBuffer<_StorageElem0> src3 : register(t0, space0);"));
        assert!(hlsl.contains("struct _StorageElem1 {\n    float3 value;\n    float _pad0;\n};"));
        assert!(hlsl.contains("RWStructuredBuffer<_StorageElem1> dst3 : register(u0, space0);"));
        assert!(
            hlsl.contains(
                "struct _StorageElem2 {\n    float16_t3 value;\n    float16_t _pad0;\n};"
            )
        );
        assert!(hlsl.contains("RWStructuredBuffer<_StorageElem2> dst3_h : register(u1, space0);"));
        assert!(hlsl.contains("src3[_v0].value;"));
        assert!(hlsl.contains("dst3[_v0].value = _v"));
        // Explicit cbuffer + packoffset matching std140/WGSL/SPIR-V offsets
        assert!(hlsl.contains("cbuffer u0 : register(b0, space0) {"));
        assert!(hlsl.contains("float _UniformBlock3_a : packoffset(c0);"));
        assert!(hlsl.contains("float2 _UniformBlock3_b : packoffset(c0.z);"));
        assert!(hlsl.contains("float _UniformBlock3_c : packoffset(c1);"));
        assert!(hlsl.contains("float3 _UniformBlock3_d : packoffset(c2);"));
        assert!(hlsl.contains("float _UniformBlock3_e : packoffset(c2.w);"));
        assert!(hlsl.contains("uint _UniformBlock3_len : packoffset(c3);"));
        // Duplicate field name `len` across two cbuffers scoped without collision
        assert!(hlsl.contains("cbuffer u1 : register(b1, space0) {"));
        assert!(hlsl.contains("uint _UniformBlock4_len : packoffset(c0);"));
        assert!(hlsl.contains("= _UniformBlock3_len;"));
        assert!(hlsl.contains("= _UniformBlock4_len;"));

        // MSL packs Vec3 uniform field with alignas(16) packed_float3 so offsetof(e) == 44
        let msl = MslTarget::emit(&m, &mut ws).unwrap();
        assert!(msl.contains("alignas(16) packed_float3 d;"));
        assert!(msl.contains("float3(u0.d);"));

        // f16 mixed uniform layout parity across SPIR-V, WGSL (@align(4)), MSL (alignas(4)), and HLSL (packoffset)
        let mut b16 = ComputeBuilder::new("f16_layout_parity", WorkgroupSize::new_1d(32));
        let u16_b = b16.uniform_buffer(
            "u16",
            0,
            0,
            &[
                ("a", IrType::Scalar(ScalarType::F16)), // offset 0 -> c0
                ("b", IrType::Scalar(ScalarType::F16)), // offset 4 -> c0.y
                ("c", IrType::Vec3(ScalarType::F16)),   // offset 8 -> c0.z
                ("d", IrType::Scalar(ScalarType::F16)), // offset 16 -> c1
            ],
        );
        let _ = b16.load_uniform_raw(u16_b, 0);
        let _ = b16.load_uniform_raw(u16_b, 3);
        let m16 = b16.build().unwrap();
        let f16_fields = m16.uniform_fields(u16_b);
        assert_eq!(
            f16_fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
            vec![0, 4, 8, 16]
        );
        verify_spirv_binary(SpirvTarget::emit(&m16, &mut ws).unwrap()).unwrap();
        let wgsl16 = WgslIrTarget::emit(&m16, &mut ws).unwrap();
        assert!(wgsl16.contains("@align(4) a: f16,"));
        assert!(wgsl16.contains("@align(4) b: f16,"));
        assert!(wgsl16.contains("    c: vec3<f16>,"));
        assert!(wgsl16.contains("@align(4) d: f16,"));
        let msl16 = MslTarget::emit(&m16, &mut ws).unwrap();
        assert!(msl16.contains("alignas(4) half a;"));
        assert!(msl16.contains("alignas(4) half b;"));
        assert!(msl16.contains("alignas(8) packed_half3 c;"));
        assert!(msl16.contains("alignas(4) half d;"));
        let hlsl16 = HlslTarget::emit(&m16, &mut ws).unwrap();
        assert!(hlsl16.contains("float16_t _UniformBlock0_a : packoffset(c0);"));
        assert!(hlsl16.contains("float16_t _UniformBlock0_b : packoffset(c0.y);"));
        assert!(hlsl16.contains("uint _UniformBlock0_c_0 : packoffset(c0.z);"));
        assert!(hlsl16.contains("uint _UniformBlock0_c_1 : packoffset(c0.w);"));
        assert!(hlsl16.contains("float16_t _UniformBlock0_d : packoffset(c1);"));

        // f64 Vec3 storage (32B stride) and mixed (f32, f64) uniform packoffset
        let mut b64 = ComputeBuilder::new("hlsl_f64_layout", WorkgroupSize::new_1d(32));
        let _d3 = b64.storage_buffer_ty(
            "d3",
            0,
            0,
            IrType::Vec3(ScalarType::F64),
            BufferAccess::ReadWrite,
        );
        let u64 = b64.uniform_buffer(
            "u64",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F32)),
                ("b", IrType::Scalar(ScalarType::F64)),
            ],
        );
        let _ = b64.load_uniform::<f64>(u64, 1);
        let m64 = b64.build().unwrap();
        let hlsl64 = HlslTarget::emit(&m64, &mut ws).unwrap();
        assert!(
            hlsl64.contains("struct _StorageElem0 {\n    double3 value;\n    double _pad0;\n};")
        );
        assert!(hlsl64.contains("float _UniformBlock1_a : packoffset(c0);"));
        assert!(hlsl64.contains("double _UniformBlock1_b : packoffset(c0.z);"));

        // Reserved `_StorageElem*` identifier rejected by validator
        let mut br = ComputeBuilder::new("reserved_storage_elem", WorkgroupSize::new_1d(32));
        let _ = br.storage_buffer::<f32>("_StorageElem0", 0, 0, BufferAccess::ReadOnly);
        assert!(matches!(br.build(), Err(IrError::InvalidIdentifier { .. })));
    }

    #[test]
    fn ptx_shared_memory_symbols_are_kernel_scoped_and_keyword_safe() {
        let build_kernel = |entry: &str| {
            let mut b = ComputeBuilder::new(entry, WorkgroupSize::new_1d(32));
            let dst = b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
            // Deliberately use PTX instruction/keyword names as shared array identifiers
            let s_min = b.shared_array::<f32>("min", 16);
            let s_bar = b.shared_array::<f32>("bar", 32);
            let lid = b.builtin(BuiltinId::LocalIdX);
            let one = b.const_f32(1.0);
            b.store_shared(s_min, lid, one);
            b.store_shared(s_bar, lid, one);
            b.workgroup_barrier();
            let v0 = b.load_shared::<f32>(s_min, lid);
            let v1 = b.load_shared::<f32>(s_bar, lid);
            let sum = b.add(v0, v1);
            b.store_storage(dst, lid, sum);
            b.build().unwrap()
        };

        let ka = build_kernel("kernel_a");
        let kb = build_kernel("kernel_b");
        let mut ws = EmitWorkspace::new();

        let ptx_a = PtxTarget::emit(&ka, &mut ws).unwrap().to_owned();
        let ptx_b = PtxTarget::emit(&kb, &mut ws).unwrap().to_owned();

        assert!(ptx_a.contains(".shared .align 4 .b8 smem$kernel_a$min[64];"));
        assert!(ptx_a.contains(".shared .align 4 .b8 smem$kernel_a$bar[128];"));
        assert!(ptx_a.contains("mov.u64 %rd_s0, smem$kernel_a$min;"));
        assert!(ptx_a.contains("mov.u64 %rd_s1, smem$kernel_a$bar;"));
        assert!(!ptx_a.contains(".b8 min["));
        assert!(!ptx_a.contains(".b8 bar["));

        assert!(ptx_b.contains(".shared .align 4 .b8 smem$kernel_b$min[64];"));
        assert!(ptx_b.contains(".shared .align 4 .b8 smem$kernel_b$bar[128];"));
        assert!(ptx_b.contains("mov.u64 %rd_s0, smem$kernel_b$min;"));
        assert!(ptx_b.contains("mov.u64 %rd_s1, smem$kernel_b$bar;"));
        assert!(!ptx_b.contains("smem$kernel_a$"));
    }

    fn vendor_test_kernels() -> Vec<ComputeModule> {
        let mut edge_b = ComputeBuilder::new("edge_ops", WorkgroupSize::new_1d(32));
        let dst_i = edge_b.storage_buffer::<i32>("dst_i", 0, 0, BufferAccess::ReadWrite);
        let dst_f = edge_b.storage_buffer::<f32>("dst_f", 0, 1, BufferAccess::ReadWrite);
        let gid = edge_b.builtin(BuiltinId::GlobalIdX);
        let min_i = edge_b.const_i32(i32::MIN);
        let two = edge_b.const_i32(2);
        let sh = edge_b.binary(BinaryOp::Shr, min_i, two);
        let shl = edge_b.binary(BinaryOp::Shl, sh, two);
        edge_b.store_storage(dst_i, gid, shl);
        let a = edge_b.const_f32(7.5);
        let b_f = edge_b.const_f32(2.0);
        let rem = edge_b.binary(BinaryOp::Rem, a, b_f);
        edge_b.store_storage(dst_f, gid, rem);
        let edge_mod = edge_b.build().unwrap();

        let mut zero_b = ComputeBuilder::new("zero_init_scalars", WorkgroupSize::new_1d(32));
        let z_di = zero_b.storage_buffer::<i32>("dst_i", 0, 0, BufferAccess::ReadWrite);
        let z_du = zero_b.storage_buffer::<u32>("dst_u", 0, 1, BufferAccess::ReadWrite);
        let z_df = zero_b.storage_buffer::<f32>("dst_f", 0, 2, BufferAccess::ReadWrite);
        let zgid = zero_b.builtin(BuiltinId::GlobalIdX);
        let vb = zero_b.alloc_var_ty(IrType::Scalar(ScalarType::Bool));
        let vi = zero_b.alloc_var_ty(IrType::Scalar(ScalarType::I32));
        let vu = zero_b.alloc_var_ty(IrType::Scalar(ScalarType::U32));
        let vf = zero_b.alloc_var_ty(IrType::Scalar(ScalarType::F32));
        let rb = zero_b.load_var::<bool>(vb);
        let ri = zero_b.load_var::<i32>(vi);
        let ru = zero_b.load_var::<u32>(vu);
        let rf = zero_b.load_var::<f32>(vf);
        let one_i = zero_b.const_i32(1);
        let sel_i = zero_b.select(rb, one_i, ri);
        zero_b.store_storage(z_di, zgid, sel_i);
        zero_b.store_storage(z_du, zgid, ru);
        zero_b.store_storage(z_df, zgid, rf);
        let zero_scalars_mod = zero_b.build().unwrap();

        let mut cb_b = ComputeBuilder::new("const_bool_ops", WorkgroupSize::new_1d(32));
        let cb_dst = cb_b.storage_buffer::<u32>("dst", 0, 0, BufferAccess::ReadWrite);
        let cb_gid = cb_b.builtin(BuiltinId::GlobalIdX);
        let cb_t = cb_b.const_bool(true);
        let cb_f = cb_b.const_bool(false);
        let cb_eq = cb_b.compare(CompareOp::Eq, cb_t, cb_f);
        let cb_or = cb_b.logical(LogicalOp::Or, cb_eq, cb_t);
        let cb_1 = cb_b.const_u32(1);
        let cb_0 = cb_b.const_u32(0);
        let cb_sel = cb_b.select(cb_or, cb_1, cb_0);
        cb_b.store_storage(cb_dst, cb_gid, cb_sel);
        let const_bool_mod = cb_b.build().unwrap();

        let mut f64_b = ComputeBuilder::new("f64_ops", WorkgroupSize::new_1d(32));
        let d_dst = f64_b.storage_buffer::<f64>("dst_d", 0, 0, BufferAccess::ReadWrite);
        let d_gid = f64_b.builtin(BuiltinId::GlobalIdX);
        let vd = f64_b.alloc_var_ty(IrType::Scalar(ScalarType::F64));
        let rd = f64_b.load_var::<f64>(vd);
        let cf = f64_b.const_f32(1.5);
        let widened = f64_b.cast_raw(cf.raw(), ScalarType::F64);
        let sum_d = f64_b.binary_raw(BinaryOp::Add, rd.raw(), widened);
        let fr_d = f64_b.unary_raw(UnaryOp::Fract, sum_d);
        f64_b.store_storage_raw(d_dst, d_gid.raw(), fr_d);
        let f64_mod = f64_b.build().unwrap();

        let mut vec_b = ComputeBuilder::new("mixed_layout", WorkgroupSize::new_1d(32));
        let src3 = vec_b.storage_buffer_ty(
            "src3",
            0,
            0,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadOnly,
        );
        let dst3 = vec_b.storage_buffer_ty(
            "dst3",
            0,
            1,
            IrType::Vec3(ScalarType::F32),
            BufferAccess::ReadWrite,
        );
        let u0 = vec_b.uniform_buffer(
            "u0",
            0,
            2,
            &[
                ("a", IrType::Scalar(ScalarType::F32)),
                ("b", IrType::Vec2(ScalarType::F32)),
                ("c", IrType::Scalar(ScalarType::F32)),
                ("d", IrType::Vec3(ScalarType::F32)),
                ("e", IrType::Scalar(ScalarType::F32)),
                ("len", IrType::Scalar(ScalarType::U32)),
            ],
        );
        let vgid = vec_b.builtin(BuiltinId::GlobalIdX);
        let zv = vec_b.alloc_var_ty(IrType::Vec3(ScalarType::F32));
        let zvr = vec_b.load_var_raw(zv);
        let ud = vec_b.load_uniform_raw(u0, 3);
        let s3 = vec_b.load_storage_raw(src3, vgid.raw());
        let sum3 = vec_b.binary_raw(BinaryOp::Add, s3, ud);
        let out3 = vec_b.binary_raw(BinaryOp::Add, sum3, zvr);
        vec_b.store_storage_raw(dst3, vgid.raw(), out3);
        let vec_mod = vec_b.build().unwrap();

        let mut f16_b = ComputeBuilder::new("f16_layout", WorkgroupSize::new_1d(32));
        let f16_dst = f16_b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let f16_u = f16_b.uniform_buffer(
            "u16",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F16)),
                ("b", IrType::Scalar(ScalarType::F16)),
                ("c", IrType::Vec3(ScalarType::F16)),
                ("d", IrType::Scalar(ScalarType::F16)),
            ],
        );
        let fgid = f16_b.builtin(BuiltinId::GlobalIdX);
        let ha = f16_b.load_uniform_raw(f16_u, 0);
        let hb = f16_b.load_uniform_raw(f16_u, 1);
        let hc = f16_b.load_uniform_raw(f16_u, 2);
        let hd = f16_b.load_uniform_raw(f16_u, 3);
        let hc_z = f16_b.vec_extract(hc, 2);
        let fa = f16_b.cast_raw(ha, ScalarType::F32);
        let fb = f16_b.cast_raw(hb, ScalarType::F32);
        let fc = f16_b.cast_raw(hc_z, ScalarType::F32);
        let fd = f16_b.cast_raw(hd, ScalarType::F32);
        let fs0 = f16_b.binary_raw(BinaryOp::Add, fa, fb);
        let fs1 = f16_b.binary_raw(BinaryOp::Add, fs0, fc);
        let fs2 = f16_b.binary_raw(BinaryOp::Add, fs1, fd);
        f16_b.store_storage_raw(f16_dst, fgid.raw(), fs2);
        let f16_mod = f16_b.build().unwrap();

        let mut kw_b = ComputeBuilder::new("kw_shared", WorkgroupSize::new_1d(32));
        let kw_dst = kw_b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let s_min = kw_b.shared_array::<f32>("min", 16);
        let s_bar = kw_b.shared_array::<f32>("bar", 32);
        let lid = kw_b.builtin(BuiltinId::LocalIdX);
        let one = kw_b.const_f32(1.0);
        kw_b.store_shared(s_min, lid, one);
        kw_b.store_shared(s_bar, lid, one);
        kw_b.workgroup_barrier();
        let sv0 = kw_b.load_shared::<f32>(s_min, lid);
        let sv1 = kw_b.load_shared::<f32>(s_bar, lid);
        let ssum = kw_b.add(sv0, sv1);
        kw_b.store_storage(kw_dst, lid, ssum);
        let kw_mod = kw_b.build().unwrap();

        let fused_elem = synthesize_fused_elementwise(
            "fused_fma_silu_u4",
            Input::<0, f32>::new()
                .fma(UniformScalar::<0, f32>::new(), Input::<1, f32>::new())
                .add(UniformScalar::<1, f32>::new())
                .silu(),
            2,
            2,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 4,
                fusion_policy: FusionPolicy::Aggressive,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();
        let fused_mr = synthesize_fused_map_reduce(
            "fused_sqdiff_sum",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).square(),
            ReduceOp::Sum,
            2,
            0,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 2,
                fusion_policy: FusionPolicy::Aggressive,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();

        let fused_mr_max = synthesize_fused_map_reduce(
            "fused_absdiff_max",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).abs(),
            ReduceOp::Max,
            2,
            0,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 1,
                fusion_policy: FusionPolicy::Balanced,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();
        let fused_mr_min = synthesize_fused_map_reduce(
            "fused_absdiff_min",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).abs(),
            ReduceOp::Min,
            2,
            0,
            KernelSpecialization {
                workgroup_size: WorkgroupSize::new_1d(64),
                elements_per_thread: 1,
                fusion_policy: FusionPolicy::Balanced,
                shared_mem_budget_bytes: 16 * 1024,
            },
        )
        .unwrap();

        vec![
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("tanh_f32", UnaryOp::Tanh, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
            edge_mod,
            zero_scalars_mod,
            const_bool_mod,
            f64_mod,
            vec_mod,
            f16_mod,
            kw_mod,
            fused_elem,
            fused_mr,
            fused_mr_max,
            fused_mr_min,
        ]
    }

    fn find_executable(candidates: &[std::path::PathBuf]) -> Option<std::path::PathBuf> {
        use std::process::Command;
        for cand in candidates {
            if Command::new(cand)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
            {
                return Some(cand.clone());
            }
        }
        None
    }

    #[test]
    fn emitted_spirv_passes_khronos_spirv_val() {
        use std::path::PathBuf;
        use std::process::Command;

        let require = std::env::var("HEPHAESTUS_REQUIRE_SPIRV_VAL").is_ok_and(|v| v == "1");
        let Some(spirv_val) = find_executable(&[PathBuf::from("spirv-val")]) else {
            assert!(
                !require,
                "HEPHAESTUS_REQUIRE_SPIRV_VAL=1 but `spirv-val` was not found on PATH"
            );
            return;
        };

        let tmp = std::env::temp_dir();
        let spv_path = tmp.join(format!("hephaestus_ir_val_{}.spv", std::process::id()));
        let mut ws = EmitWorkspace::new();
        for kernel in vendor_test_kernels() {
            let words = SpirvTarget::emit(&kernel, &mut ws).unwrap();
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            std::fs::write(&spv_path, &bytes).unwrap();
            let out = Command::new(&spirv_val)
                .args(["--target-env", "vulkan1.1"])
                .arg(&spv_path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&spv_path);
            assert!(
                out.status.success(),
                "Khronos spirv-val failed for '{}':\nstdout: {}\nstderr: {}",
                kernel.entry_point(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn emitted_ptx_assembles_with_nvidia_ptxas() {
        use std::path::PathBuf;
        use std::process::Command;

        let require = std::env::var("HEPHAESTUS_REQUIRE_PTXAS").is_ok_and(|v| v == "1");
        let mut cands = vec![
            PathBuf::from("ptxas"),
            PathBuf::from("/usr/local/cuda/bin/ptxas"),
        ];
        if let Ok(path) = std::env::var("PTXAS_PATH") {
            cands.insert(0, PathBuf::from(path));
        }
        let Some(ptxas) = find_executable(&cands) else {
            assert!(
                !require,
                "HEPHAESTUS_REQUIRE_PTXAS=1 but `ptxas` was not found"
            );
            return;
        };

        let tmp = std::env::temp_dir();
        let ptx_path = tmp.join(format!("hephaestus_ir_{}.ptx", std::process::id()));
        let cubin_path = tmp.join(format!("hephaestus_ir_{}.cubin", std::process::id()));
        let mut ws = EmitWorkspace::new();
        for kernel in vendor_test_kernels() {
            if kernel.capabilities().uses_vectors()
                || kernel.capabilities().uses_f16()
                || kernel.capabilities().uses_bf16()
            {
                continue;
            }
            let ptx = PtxTarget::emit(&kernel, &mut ws).unwrap();
            std::fs::write(&ptx_path, ptx.as_bytes()).unwrap();
            let out = Command::new(&ptxas)
                .args(["--gpu-name", "sm_75", "-o"])
                .arg(&cubin_path)
                .arg(&ptx_path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&ptx_path);
            let _ = std::fs::remove_file(&cubin_path);
            assert!(
                out.status.success(),
                "NVIDIA ptxas failed for '{}':\n{}\n--- PTX ---\n{ptx}",
                kernel.entry_point(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn emitted_hlsl_compiles_with_microsoft_dxc() {
        use std::path::PathBuf;
        use std::process::Command;

        let require = std::env::var("HEPHAESTUS_REQUIRE_DXC").is_ok_and(|v| v == "1");
        let mut cands = vec![PathBuf::from("dxc"), PathBuf::from("dxc.exe")];
        if let Ok(path) = std::env::var("DXC_PATH") {
            cands.insert(0, PathBuf::from(path));
        }
        if let Ok(entries) = std::fs::read_dir(r"C:\Program Files (x86)\Windows Kits\10\bin") {
            let mut sdk_dxcs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("x64").join("dxc.exe"))
                .filter(|p| p.is_file())
                .collect();
            sdk_dxcs.sort();
            sdk_dxcs.reverse();
            cands.extend(sdk_dxcs);
        }
        let Some(dxc) = find_executable(&cands) else {
            assert!(!require, "HEPHAESTUS_REQUIRE_DXC=1 but `dxc` was not found");
            return;
        };

        let tmp = std::env::temp_dir();
        let hlsl_path = tmp.join(format!("hephaestus_ir_{}.hlsl", std::process::id()));
        let dxil_path = tmp.join(format!("hephaestus_ir_{}.dxil", std::process::id()));
        let mut ws = EmitWorkspace::new();
        for kernel in vendor_test_kernels() {
            if kernel.entry_point() == "f64_ops" {
                assert!(matches!(
                    HlslTarget::emit(&kernel, &mut ws),
                    Err(IrError::UnsupportedByTarget {
                        target: "hlsl-sm6.0",
                        ..
                    })
                ));
                continue;
            }
            let hlsl = HlslTarget::emit(&kernel, &mut ws).unwrap();
            std::fs::write(&hlsl_path, hlsl.as_bytes()).unwrap();
            let mut cmd = Command::new(&dxc);
            if kernel.capabilities().uses_f16() {
                cmd.args(["-T", "cs_6_2", "-enable-16bit-types"]);
            } else {
                cmd.args(["-T", "cs_6_0"]);
            }
            let out = cmd
                .args(["-E", kernel.entry_point(), "-Fo"])
                .arg(&dxil_path)
                .arg(&hlsl_path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&hlsl_path);
            let _ = std::fs::remove_file(&dxil_path);
            assert!(
                out.status.success(),
                "Microsoft dxc failed for '{}':\n{}\n--- HLSL ---\n{hlsl}",
                kernel.entry_point(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
