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
        // f64 arithmetic works on SPIR-V / HLSL / PTX, explicitly rejected on WGSL and MSL 2.3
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
        assert!(HlslTarget::emit(&m, &mut ws).is_ok());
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

        // f64 transcendentals are explicitly rejected by PTX and HLSL rather than emitting invalid ops
        let mut b2 = ComputeBuilder::new("f64_exp", WorkgroupSize::new_1d(32));
        let buf2 = b2.storage_buffer::<f64>("buf", 0, 0, BufferAccess::ReadWrite);
        let gid2 = b2.builtin(BuiltinId::GlobalIdX);
        let v2 = b2.load_storage::<f64>(buf2, gid2);
        let e2 = b2.unary(UnaryOp::Exp, v2);
        b2.store_storage(buf2, gid2, e2);
        let m2 = b2.build().unwrap();
        assert!(SpirvTarget::emit(&m2, &mut ws).is_ok());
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

        let kernels = [
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("tanh_f32", UnaryOp::Tanh, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
            edge_mod,
        ];
        let mut ws = EmitWorkspace::new();
        for kernel in &kernels {
            let msl = MslTarget::emit(kernel, &mut ws).unwrap();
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
}
