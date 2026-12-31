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
