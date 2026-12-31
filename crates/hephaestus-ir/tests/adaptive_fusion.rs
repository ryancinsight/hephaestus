//! Tests for monomorphized automatic fused-kernel synthesis, dynamic CSE/FMA
//! DAG fusion, and Themis/Mnemosyne/Moirai adaptive specialization & tuning.

use core::num::{NonZeroU32, NonZeroU64};

use hephaestus_core::{
    AcceleratorTopology, AdaptiveDispatchRegulator, DeviceInfo, DeviceKind, DeviceLocality,
    DeviceProfile, DeviceVendor, DispatchProfile, MemoryDomainId, MemoryDomainPolicy,
    MemoryPressure, MemoryProfile, MemoryRegulator, SystemMemoryRegulator,
};
use hephaestus_ir::{
    AdaptiveKernelPlanner, AdaptiveKernelTuner, BinaryOp, ComputeModule, ConstF32, EmitWorkspace,
    FusedExprGraph, FusionPolicy, HlslTarget, Input, IrExprExt, IrTarget, KernelShapeHint,
    KernelSpecialization, MslTarget, PtxTarget, ReduceOp, SpirvTarget, UniformScalar, WgslIrTarget,
    WorkgroupSize, compile_all_targets, synthesize_fused_elementwise,
    synthesize_fused_graph_elementwise, synthesize_fused_graph_map_reduce,
    synthesize_fused_map_reduce,
};

fn mock_gpu_profile(
    domain: MemoryDomainId,
    warp: u32,
    cu: u32,
    max_threads: u32,
    shared_bytes: u64,
) -> DeviceProfile {
    let info = DeviceInfo {
        name: "MockGPU".to_owned(),
        backend: "mock",
        backend_ordinal: 0,
        kind: DeviceKind::DiscreteGpu,
        vendor: DeviceVendor::Nvidia,
        vendor_id: None,
        device_id: None,
        driver: Some("mock".to_owned()),
        pci_bus_id: None,
    };
    let topo = AcceleratorTopology::Gpu(themis::GpuTopology::from_provider(
        themis::GpuDeviceProperties {
            compute_units: NonZeroU32::new(cu),
            warp_width: NonZeroU32::new(warp),
            max_threads_per_unit: NonZeroU32::new(max_threads),
            registers_per_unit: None,
            shared_mem_per_unit_bytes: core::num::NonZeroUsize::new(shared_bytes as usize),
            l2_bytes: None,
            memory_tier: themis::MemoryTier::Device,
            memory_bytes: NonZeroU64::new(8 * 1024 * 1024 * 1024),
        },
    ));
    let dispatch = DispatchProfile::from_device_info(&info, Some(&topo));
    DeviceProfile {
        info,
        topology: Some(topo),
        memory: MemoryProfile {
            primary_tier: themis::MemoryTier::Device,
            total_bytes: Some(8 * 1024 * 1024 * 1024),
            available_bytes: Some(8 * 1024 * 1024 * 1024),
            on_chip_sram_bytes: Some(shared_bytes),
            supports_host_pinned_staging: false,
            supports_unified_zero_copy: false,
            locality: DeviceLocality {
                numa_node: None,
                locality_domain: None,
                memory_domain: domain,
                unified_with_host: false,
            },
        },
        dispatch,
        limits: Some(hephaestus_core::DeviceLimits {
            max_buffer_size: 256 * 1024 * 1024,
            max_compute_workgroup_size_x: max_threads,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_compute_invocations_per_workgroup: max_threads,
            max_compute_workgroup_storage_size: shared_bytes as u32,
            max_storage_buffers_per_shader_stage: Some(8),
            max_buffers_and_acceleration_structures_per_shader_stage: Some(12),
            max_storage_buffer_binding_size: Some(128 * 1024 * 1024),
            max_uniform_buffer_binding_size: Some(64 * 1024),
            max_immediate_size: 0,
        }),
    }
}

#[test]
fn zst_expression_trees_are_zero_sized() {
    let a = Input::<0, f32>::new();
    let b = Input::<1, f32>::new();
    let c = Input::<2, f32>::new();
    let scale = UniformScalar::<0, f32>::new();
    let zero = ConstF32::<0>;
    let expr = a.fma(scale, b).add(c).max(zero).silu();
    assert_eq!(core::mem::size_of_val(&expr), 0);

    let gelu = a.mul(b).gelu_tanh();
    assert_eq!(core::mem::size_of_val(&gelu), 0);
}

#[test]
fn dynamic_graph_applies_cse_folding_and_fma_contraction() {
    let mut g = FusedExprGraph::<f32>::new();
    let a = g.input(0);
    let b = g.input(1);
    let c = g.input(2);
    let a_dup = g.input(0);
    assert_eq!(a, a_dup);
    assert_eq!(g.cse_hits(), 1);

    let zero = g.constant(0.0);
    let one = g.constant(1.0);
    let a_plus_0 = g.binary(BinaryOp::Add, a, zero);
    assert_eq!(a_plus_0, a);
    let b_times_1 = g.binary(BinaryOp::Mul, one, b);
    assert_eq!(b_times_1, b);
    assert_eq!(g.fold_hits(), 2);

    let ab = g.binary(BinaryOp::Mul, a, b);
    let fma_root = g.binary(BinaryOp::Add, ab, c);
    assert_eq!(g.fma_contractions(), 1);

    let neg_a = g.unary(hephaestus_ir::UnaryOp::Neg, a);
    let neg_neg_a = g.unary(hephaestus_ir::UnaryOp::Neg, neg_a);
    assert_eq!(neg_neg_a, a);

    let act = g.silu(fma_root);
    let module = synthesize_fused_graph_elementwise(
        "dag_fma_silu",
        &g,
        act,
        3,
        0,
        KernelSpecialization {
            workgroup_size: WorkgroupSize::new_1d(64),
            elements_per_thread: 4,
            fusion_policy: FusionPolicy::Aggressive,
            shared_mem_budget_bytes: 16 * 1024,
        },
    )
    .expect("valid fused DAG kernel");

    let mut ws = EmitWorkspace::new();
    let wgsl = WgslIrTarget::emit(&module, &mut ws).expect("WGSL");
    assert!(
        wgsl.contains("fma("),
        "expected auto-contracted fma:\n{wgsl}"
    );
    let ptx = PtxTarget::emit(&module, &mut ws).expect("PTX");
    assert!(ptx.contains("fma.rn.f32"), "expected PTX fma:\n{ptx}");
}

#[test]
fn synthesized_fused_kernels_lower_to_all_five_targets_and_pass_spirv_val() {
    let a = Input::<0, f32>::new();
    let b = Input::<1, f32>::new();
    let scale = UniformScalar::<0, f32>::new();
    let bias = UniformScalar::<1, f32>::new();
    let fused_expr = a.fma(scale, b).add(bias).silu();

    let elem_unrolled = synthesize_fused_elementwise(
        "fused_fma_silu_u4",
        fused_expr,
        2,
        2,
        KernelSpecialization {
            workgroup_size: WorkgroupSize::new_1d(64),
            elements_per_thread: 4,
            fusion_policy: FusionPolicy::Aggressive,
            shared_mem_budget_bytes: 16 * 1024,
        },
    )
    .expect("fused elementwise unrolled");

    let map_red_sum = synthesize_fused_map_reduce(
        "fused_sqdiff_sum",
        a.sub(b).square(),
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
    .expect("fused map-reduce sum");

    let map_red_max = synthesize_fused_map_reduce(
        "fused_absdiff_max",
        a.sub(b).abs(),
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
    .expect("fused map-reduce max");

    let mut g = FusedExprGraph::<f32>::new();
    let gx = g.input(0);
    let gy = g.input(1);
    let gd = g.binary(BinaryOp::Sub, gx, gy);
    let gsq = g.binary(BinaryOp::Mul, gd, gd);
    let map_red_dag = synthesize_fused_graph_map_reduce(
        "fused_dag_l2_sum",
        &g,
        gsq,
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
    .expect("fused DAG map-reduce");

    let modules: [&ComputeModule; 4] = [&elem_unrolled, &map_red_sum, &map_red_max, &map_red_dag];
    let mut ws = EmitWorkspace::new();
    for m in modules {
        let report = compile_all_targets(m, &mut ws).expect("all 5 targets lower");
        assert!(report.spirv_words > 32);
        assert!(report.wgsl_bytes > 100);
        assert!(report.msl_bytes > 100);
        assert!(report.hlsl_bytes > 100);
        assert!(report.ptx_bytes > 100);
        let _ = HlslTarget::emit(m, &mut ws).expect("HLSL");
        let _ = MslTarget::emit(m, &mut ws).expect("MSL");
        let _ = PtxTarget::emit(m, &mut ws).expect("PTX");
    }

    let require = std::env::var("HEPHAESTUS_REQUIRE_SPIRV_VAL").is_ok_and(|v| v == "1");
    let has_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_spirv_val {
        assert!(
            !require,
            "HEPHAESTUS_REQUIRE_SPIRV_VAL=1 but spirv-val missing"
        );
        return;
    }

    let spv_path = std::env::temp_dir().join(format!("heph_ir_fusion_{}.spv", std::process::id()));
    for m in modules {
        let words = SpirvTarget::emit(m, &mut ws).expect("SPIR-V");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, &bytes).expect("write spv");
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.1"])
            .arg(&spv_path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&spv_path);
        assert!(
            out.status.success(),
            "spirv-val rejected '{}':\n{}",
            m.entry_point(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn adaptive_planner_responds_to_themis_topology_and_mnemosyne_pressure() {
    let domain = MemoryDomainId::from_backend_ordinal("mock", 0);
    let gpu32 = mock_gpu_profile(domain, 32, 8, 512, 32 * 1024);
    let gpu64 = mock_gpu_profile(domain, 64, 16, 1024, 16 * 1024);
    let mem = SystemMemoryRegulator::new();
    mem.register_domain(
        domain,
        MemoryDomainPolicy {
            soft_limit_bytes: 1000,
            hard_limit_bytes: 2000,
        },
    );

    let hint = KernelShapeHint::elementwise(1 << 20);
    let normal_32 = AdaptiveKernelPlanner::plan(Some(&gpu32), Some(&mem), hint);
    assert_eq!(normal_32.fusion_policy, FusionPolicy::Balanced);
    assert_eq!(normal_32.workgroup_size.x % 32, 0);
    assert_eq!(normal_32.elements_per_thread, 4);

    let normal_64 = AdaptiveKernelPlanner::plan(Some(&gpu64), Some(&mem), hint);
    assert_eq!(normal_64.workgroup_size.x % 64, 0);

    // Push domain into Elevated (700..999 bytes) -> Aggressive fusion
    let _r_elev = mem
        .admit_allocation(domain, themis::MemoryTier::Device, 750)
        .expect("reserve elevated");
    assert_eq!(mem.domain_pressure(domain), MemoryPressure::Elevated);
    let elev = AdaptiveKernelPlanner::plan(Some(&gpu32), Some(&mem), hint);
    assert_eq!(elev.fusion_policy, FusionPolicy::Aggressive);

    // Push domain into High (>= 1000 bytes) -> Aggressive fusion + reduced unroll & shared-mem cap
    let _r_high = mem
        .admit_allocation(domain, themis::MemoryTier::Device, 350)
        .expect("reserve high");
    assert_eq!(mem.domain_pressure(domain), MemoryPressure::High);
    let high = AdaptiveKernelPlanner::plan(Some(&gpu32), Some(&mem), hint);
    assert_eq!(high.fusion_policy, FusionPolicy::Aggressive);
    assert_eq!(high.elements_per_thread, 1);
    assert!(high.workgroup_size.x <= 128);
    assert!(high.shared_mem_budget_bytes < normal_32.shared_mem_budget_bytes);

    let (ladder, len) = AdaptiveKernelPlanner::candidate_ladder(Some(&gpu32), Some(&mem), hint);
    assert!(len >= 2);
    assert_eq!(ladder[0], high);
}

#[test]
fn adaptive_tuner_converges_and_forwards_moirai_telemetry() {
    let domain = MemoryDomainId::from_backend_ordinal("mock", 1);
    let gpu = mock_gpu_profile(domain, 32, 8, 512, 32 * 1024);
    let mem = SystemMemoryRegulator::new();
    let disp = AdaptiveDispatchRegulator::new();
    let tuner = AdaptiveKernelTuner::with_capacity(2);
    let hint = KernelShapeHint::elementwise(65_536);
    let sig = 0xfeed_face_cafe_babe;

    let (ladder, count) = AdaptiveKernelPlanner::candidate_ladder(Some(&gpu), Some(&mem), hint);
    assert!(count >= 2);

    // Feed synthetic telemetry: candidate 1 is 4x faster than candidate 0 and all others.
    for _ in 0..count {
        let (idx, _) = tuner.select(sig, Some(&gpu), Some(&mem), hint);
        let elapsed_ns = if idx == 1 { 10_000 } else { 80_000 };
        tuner.record_outcome(
            sig,
            Some(&gpu),
            Some(&mem),
            hint,
            idx,
            elapsed_ns,
            false,
            Some((&disp, 0)),
        );
    }

    // After exploration completes, tuner must exploit candidate 1 consistently.
    let (chosen_idx, chosen_spec) = tuner.select(sig, Some(&gpu), Some(&mem), hint);
    assert_eq!(chosen_idx, 1);
    assert_eq!(chosen_spec, ladder[1]);

    // Moirai DispatchRegulator received the forwarded samples.
    let mult = disp.effective_weight_multiplier(0, hint.workload_kind);
    assert!(mult > 0.0 && mult.is_finite());

    // Failure cooldown demotes candidate 1 when it starts failing repeatedly.
    for _ in 0..4 {
        tuner.record_outcome(sig, Some(&gpu), Some(&mem), hint, 1, 0, true, None);
    }
    let (demoted_idx, _) = tuner.select(sig, Some(&gpu), Some(&mem), hint);
    assert_ne!(demoted_idx, 1);

    // Bounded FIFO eviction works at capacity 2.
    tuner.record_outcome(
        sig + 1,
        Some(&gpu),
        Some(&mem),
        hint,
        0,
        20_000,
        false,
        None,
    );
    tuner.record_outcome(
        sig + 2,
        Some(&gpu),
        Some(&mem),
        hint,
        0,
        20_000,
        false,
        None,
    );
    let stats = tuner.stats();
    assert_eq!(stats.entries, 2);
    assert!(stats.evictions >= 1);
}

#[test]
fn dead_nodes_are_eliminated_and_fingerprint_is_invariant() {
    let spec = KernelSpecialization {
        workgroup_size: WorkgroupSize::new_1d(64),
        elements_per_thread: 2,
        fusion_policy: FusionPolicy::Aggressive,
        shared_mem_budget_bytes: 16 * 1024,
    };

    // Build a graph containing unreachable dead nodes referencing out-of-range Input(99).
    let mut dirty = FusedExprGraph::<f32>::new();
    let _dead_in = dirty.input(99);
    let _dead_mul = dirty.binary(BinaryOp::Mul, _dead_in, _dead_in);
    let a = dirty.input(0);
    let b = dirty.input(1);
    let c = dirty.input(2);
    let ab = dirty.binary(BinaryOp::Mul, a, b);
    let root_dirty = dirty.binary(BinaryOp::Add, ab, c);
    assert_eq!(dirty.fma_contractions(), 1);
    assert_eq!(dirty.required_inputs_and_params(root_dirty), (3, 0));

    // Build an equivalent clean graph with no dead nodes.
    let mut clean = FusedExprGraph::<f32>::new();
    let ca = clean.input(0);
    let cb = clean.input(1);
    let cc = clean.input(2);
    let cab = clean.binary(BinaryOp::Mul, ca, cb);
    let root_clean = clean.binary(BinaryOp::Add, cab, cc);

    assert_eq!(
        dirty.fingerprint(root_dirty),
        clean.fingerprint(root_clean),
        "fingerprint must be invariant to unreachable dead nodes"
    );

    let module = synthesize_fused_graph_elementwise("dead_elim", &dirty, root_dirty, 3, 0, spec)
        .expect("synthesis succeeds because dead Input(99) is eliminated");
    let mut ws = EmitWorkspace::new();
    let wgsl = WgslIrTarget::emit(&module, &mut ws).expect("WGSL");
    assert!(
        wgsl.matches("fma(").count() == 2,
        "expected 2 unrolled contracted fma calls:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("in_99"),
        "dead input must not be emitted:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches(" * ").count(),
        1,
        "only index stride (_wid.x * 128u) may multiply; dead/contracted mul must not be emitted:\n{wgsl}"
    );
}

#[test]
fn strict_ieee_mode_preserves_unfused_rounding_and_zero_sign() {
    let mut g = FusedExprGraph::<f32>::strict_ieee();
    assert!(g.is_strict_ieee());
    let a = g.input(0);
    let b = g.input(1);
    let c = g.input(2);
    let zero = g.constant(0.0);

    let plus_zero = g.binary(BinaryOp::Add, a, zero);
    assert_ne!(plus_zero, a, "strict_ieee must not fold x + 0.0");
    let minus_zero = g.binary(BinaryOp::Sub, plus_zero, zero);
    assert_ne!(minus_zero, plus_zero, "strict_ieee must not fold x - 0.0");
    let ab = g.binary(BinaryOp::Mul, minus_zero, b);
    let root = g.binary(BinaryOp::Add, ab, c);

    assert_eq!(g.fold_hits(), 0);
    assert_eq!(g.fma_contractions(), 0);

    let spec = KernelSpecialization {
        workgroup_size: WorkgroupSize::new_1d(64),
        elements_per_thread: 1,
        fusion_policy: FusionPolicy::Balanced,
        shared_mem_budget_bytes: 16 * 1024,
    };
    let module = synthesize_fused_graph_elementwise("strict_unfused", &g, root, 3, 0, spec)
        .expect("strict IEEE synthesis");
    let mut ws = EmitWorkspace::new();
    let wgsl = WgslIrTarget::emit(&module, &mut ws).expect("WGSL");
    assert!(
        !wgsl.contains("fma("),
        "strict_ieee must not emit fma:\n{wgsl}"
    );
}

#[test]
fn synthesizers_reject_insufficient_inputs_and_params() {
    let spec = KernelSpecialization {
        workgroup_size: WorkgroupSize::new_1d(64),
        elements_per_thread: 1,
        fusion_policy: FusionPolicy::Balanced,
        shared_mem_budget_bytes: 16 * 1024,
    };

    let expr_in = Input::<0, f32>::new().add(Input::<2, f32>::new());
    let err = synthesize_fused_elementwise("bad_in", expr_in, 2, 0, spec)
        .expect_err("expected missing binding error");
    assert!(
        matches!(
            err,
            hephaestus_ir::IrError::InvalidResourceRef {
                kind: "binding",
                handle: 2,
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    let expr_param = Input::<0, f32>::new().add(UniformScalar::<1, f32>::new());
    let err = synthesize_fused_elementwise("bad_param", expr_param, 1, 1, spec)
        .expect_err("expected missing uniform param error");
    assert!(
        matches!(
            err,
            hephaestus_ir::IrError::InvalidResourceRef {
                kind: "uniform field",
                handle: 1,
                ..
            }
        ),
        "unexpected error: {err:?}"
    );

    let err = synthesize_fused_map_reduce("bad_mr_in", expr_in, ReduceOp::Sum, 1, 0, spec)
        .expect_err("expected missing map-reduce binding error");
    assert!(matches!(
        err,
        hephaestus_ir::IrError::InvalidResourceRef {
            kind: "binding",
            handle: 2,
            ..
        }
    ));

    let mut g = FusedExprGraph::<f32>::new();
    let ga = g.input(0);
    let gp = g.param(2);
    let gr = g.binary(BinaryOp::Add, ga, gp);
    let err = synthesize_fused_graph_elementwise("bad_dag_param", &g, gr, 1, 2, spec)
        .expect_err("expected missing DAG uniform param error");
    assert!(matches!(
        err,
        hephaestus_ir::IrError::InvalidResourceRef {
            kind: "uniform field",
            handle: 2,
            ..
        }
    ));

    let err = synthesize_fused_graph_map_reduce("bad_dag_mr", &g, gr, ReduceOp::Max, 0, 3, spec)
        .expect_err("expected missing DAG map-reduce binding error");
    assert!(matches!(
        err,
        hephaestus_ir::IrError::InvalidResourceRef {
            kind: "binding",
            handle: 0,
            ..
        }
    ));
}

#[test]
fn reduce_max_and_min_emit_exact_ieee_infinities_and_pass_spirv_val() {
    let spec = KernelSpecialization {
        workgroup_size: WorkgroupSize::new_1d(64),
        elements_per_thread: 1,
        fusion_policy: FusionPolicy::Balanced,
        shared_mem_budget_bytes: 16 * 1024,
    };
    let max_mod = synthesize_fused_map_reduce(
        "ieee_max",
        Input::<0, f32>::new(),
        ReduceOp::Max,
        1,
        0,
        spec,
    )
    .expect("max");
    let min_mod = synthesize_fused_map_reduce(
        "ieee_min",
        Input::<0, f32>::new(),
        ReduceOp::Min,
        1,
        0,
        spec,
    )
    .expect("min");

    let mut ws = EmitWorkspace::new();
    let max_wgsl = WgslIrTarget::emit(&max_mod, &mut ws).expect("max WGSL");
    assert!(
        max_wgsl.contains("0xff800000"),
        "expected -inf bitcast in max WGSL:\n{max_wgsl}"
    );
    let min_wgsl = WgslIrTarget::emit(&min_mod, &mut ws).expect("min WGSL");
    assert!(
        min_wgsl.contains("0x7f800000"),
        "expected +inf bitcast in min WGSL:\n{min_wgsl}"
    );

    let max_msl = MslTarget::emit(&max_mod, &mut ws).expect("max MSL");
    assert!(max_msl.contains("0xff800000"), "MSL:\n{max_msl}");
    let min_hlsl = HlslTarget::emit(&min_mod, &mut ws).expect("min HLSL");
    assert!(min_hlsl.contains("0x7f800000"), "HLSL:\n{min_hlsl}");
    let max_ptx = PtxTarget::emit(&max_mod, &mut ws).expect("max PTX");
    assert!(max_ptx.contains("0fFF800000"), "PTX:\n{max_ptx}");

    let require = std::env::var("HEPHAESTUS_REQUIRE_SPIRV_VAL").is_ok_and(|v| v == "1");
    let has_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_spirv_val {
        assert!(
            !require,
            "HEPHAESTUS_REQUIRE_SPIRV_VAL=1 but spirv-val missing"
        );
        return;
    }

    let spv_path =
        std::env::temp_dir().join(format!("heph_ir_ieee_inf_{}.spv", std::process::id()));
    for m in [&max_mod, &min_mod] {
        let words = SpirvTarget::emit(m, &mut ws).expect("SPIR-V");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv_path, &bytes).expect("write spv");
        let out = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.1"])
            .arg(&spv_path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&spv_path);
        assert!(
            out.status.success(),
            "spirv-val rejected '{}':\n{}",
            m.entry_point(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn large_dag_spills_cleanly_past_inline_cap_with_dead_nodes_and_passes_spirv_val() {
    // Exercise the heap-spill path past INLINE_DAG_CAP = 64 with unreachable dead nodes.
    let mut dirty = FusedExprGraph::<f32>::new();
    for i in 0..40_u16 {
        let dead_in = dirty.input(100 + i);
        let _ = dirty.unary(hephaestus_ir::UnaryOp::Neg, dead_in);
    }
    let x = dirty.input(0);
    let mut acc_dirty = x;
    let mut clean = FusedExprGraph::<f32>::new();
    let cx = clean.input(0);
    let mut acc_clean = cx;
    for step in 1..=36_u32 {
        let c_dirty = dirty.constant(step as f32 * 0.01);
        acc_dirty = dirty.binary(BinaryOp::Add, acc_dirty, c_dirty);
        let c_clean = clean.constant(step as f32 * 0.01);
        acc_clean = clean.binary(BinaryOp::Add, acc_clean, c_clean);
    }
    assert!(dirty.len() > 64, "expected >64 nodes, got {}", dirty.len());
    assert!(clean.len() > 64, "expected >64 nodes, got {}", clean.len());
    assert_eq!(dirty.required_inputs_and_params(acc_dirty), (1, 0));
    assert_eq!(
        dirty.fingerprint(acc_dirty),
        clean.fingerprint(acc_clean),
        "fingerprint past inline cap must stay invariant to unreachable dead nodes"
    );

    let spec = KernelSpecialization {
        workgroup_size: WorkgroupSize::new_1d(64),
        elements_per_thread: 1,
        fusion_policy: FusionPolicy::Balanced,
        shared_mem_budget_bytes: 16 * 1024,
    };
    let module = synthesize_fused_graph_elementwise("large_dag", &dirty, acc_dirty, 1, 0, spec)
        .expect("synthesize large DAG");
    let mut ws = EmitWorkspace::new();
    let report = compile_all_targets(&module, &mut ws).expect("all 5 targets lower");
    assert!(report.spirv_words > 32);
    let wgsl = WgslIrTarget::emit(&module, &mut ws).expect("WGSL");
    assert!(
        !wgsl.contains("in_100"),
        "dead nodes past inline cap must not be emitted:\n{wgsl}"
    );

    let require = std::env::var("HEPHAESTUS_REQUIRE_SPIRV_VAL").is_ok_and(|v| v == "1");
    let has_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_spirv_val {
        assert!(
            !require,
            "HEPHAESTUS_REQUIRE_SPIRV_VAL=1 but spirv-val missing"
        );
        return;
    }
    let spv_path =
        std::env::temp_dir().join(format!("heph_ir_large_dag_{}.spv", std::process::id()));
    let words = SpirvTarget::emit(&module, &mut ws).expect("SPIR-V");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&spv_path, &bytes).expect("write spv");
    let out = std::process::Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
        .arg(&spv_path)
        .output()
        .expect("run spirv-val");
    let _ = std::fs::remove_file(&spv_path);
    assert!(
        out.status.success(),
        "spirv-val rejected large_dag:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
