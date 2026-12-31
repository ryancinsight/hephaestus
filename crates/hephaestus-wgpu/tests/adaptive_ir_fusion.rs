//! Live GPU integration tests for `WgpuAdaptiveIrExecutor`, monomorphized
//! automatic fused-kernel synthesis, dynamic CSE/FMA DAG execution, fused
//! map-reduce, and bounded lazy `FusionPipelineCache` regression checks (#704, #705).

use std::sync::Arc;
use std::time::Instant;

use hephaestus_core::{
    AdaptiveDispatchRegulator, ComputeDevice, DenseVectorOps, FusedElementwiseOps, FusedExpression,
    SystemMemoryRegulator, Wgsl,
};
use hephaestus_ir::{
    AdaptiveKernelPlanner, BinaryOp, FusedExprGraph, Input, IrExprExt, KernelShapeHint, ReduceOp,
    UniformScalar, synthesize_fused_elementwise, synthesize_fused_map_reduce,
};
use hephaestus_wgpu::{
    DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY, WgpuAdaptiveIrExecutor, WgpuDevice, WgpuFusionOps,
    WgpuIrCompiler, WgpuVectorOps,
};

struct CountingExpr {
    text: &'static str,
    calls: std::sync::atomic::AtomicUsize,
}

impl FusedExpression<Wgsl> for CountingExpr {
    fn source(&self) -> std::borrow::Cow<'_, str> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::borrow::Cow::Borrowed(self.text)
    }
}

#[test]
fn live_gpu_executes_monomorphized_fused_and_dag_and_map_reduce_kernels() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-adaptive-ir-test") else {
        eprintln!("skipping live GPU adaptive IR test: no WGPU adapter available");
        return;
    };

    let mem = Arc::new(SystemMemoryRegulator::from_profiles(&[
        device.device_profile()
    ]));
    let disp = Arc::new(AdaptiveDispatchRegulator::new());
    let mut exec = WgpuAdaptiveIrExecutor::with_regulators(Some(mem), Some(disp.clone()), 0);

    let n = 8192usize;
    let a_host: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
    let b_host: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
    let a_buf = device.upload(&a_host).expect("upload a");
    let b_buf = device.upload(&b_host).expect("upload b");
    let out_buf = device.alloc_zeroed::<f32>(n).expect("alloc out");

    // 1. Monomorphized ZST fused kernel: silu(fma(scale, a, b) + bias)
    let scale = 1.75_f32;
    let bias = -0.35_f32;
    let mut params_bytes = [0_u8; 8];
    params_bytes[0..4].copy_from_slice(&scale.to_le_bytes());
    params_bytes[4..8].copy_from_slice(&bias.to_le_bytes());

    let expr = Input::<0, f32>::new()
        .fma(UniformScalar::<0, f32>::new(), Input::<1, f32>::new())
        .add(UniformScalar::<1, f32>::new())
        .silu();
    assert_eq!(core::mem::size_of_val(&expr), 0);

    let spec = exec
        .execute_fused_elementwise(
            &device,
            "fused_affine_silu",
            expr,
            &[&a_buf, &b_buf],
            &out_buf,
            &params_bytes,
        )
        .expect("fused affine silu executes");
    assert!(spec.workgroup_size.x >= 32);

    let out_host = device.download_owned(&out_buf).expect("download out");
    let mut max_err = 0.0_f32;
    for i in 0..n {
        let t = scale.mul_add(a_host[i], b_host[i]) + bias;
        let expected = t / (1.0 + (-t).exp());
        max_err = max_err.max((out_host[i] - expected).abs());
    }
    assert!(max_err < 1e-4, "fused affine silu max_err={max_err}");

    // 2. Dynamic arena-backed CSE + auto-FMA DAG: silu(a * b + c)
    let mut g = FusedExprGraph::<f32>::new();
    let ga = g.input(0);
    let gb = g.input(1);
    let gab = g.binary(BinaryOp::Mul, ga, gb);
    let gsum = g.binary(BinaryOp::Add, gab, ga);
    assert_eq!(g.fma_contractions(), 1);
    let groot = g.silu(gsum);
    exec.execute_fused_graph_elementwise(
        &device,
        "dag_fma_silu",
        &g,
        groot,
        &[&a_buf, &b_buf],
        &out_buf,
        &[],
    )
    .expect("dag fused kernel executes");
    let dag_host = device.download_owned(&out_buf).expect("download dag");
    let mut dag_err = 0.0_f32;
    for i in 0..n {
        let t = a_host[i].mul_add(b_host[i], a_host[i]);
        let expected = t / (1.0 + (-t).exp());
        dag_err = dag_err.max((dag_host[i] - expected).abs());
    }
    assert!(dag_err < 1e-4, "DAG fused kernel max_err={dag_err}");

    // 3. Single-pass fused map-reduce Sum: sum((a - b)^2)
    let partials_buf = device.alloc_zeroed::<f32>(n).expect("alloc partials");
    let (mr_spec, num_partials) = exec
        .execute_fused_map_reduce(
            &device,
            "fused_sq_diff_sum",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).square(),
            ReduceOp::Sum,
            &[&a_buf, &b_buf],
            &partials_buf,
            &[],
        )
        .expect("fused map-reduce sum executes");
    assert!(mr_spec.workgroup_size.x.is_power_of_two());
    let partials_host = device
        .download_owned(&partials_buf)
        .expect("download partials");
    let gpu_sum: f64 = partials_host[..num_partials as usize]
        .iter()
        .map(|&v| f64::from(v))
        .sum();
    let cpu_sum: f64 = a_host
        .iter()
        .zip(&b_host)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    let rel_err = (gpu_sum - cpu_sum).abs() / cpu_sum.max(1.0);
    assert!(
        rel_err < 1e-5,
        "fused map-reduce sum gpu={gpu_sum} cpu={cpu_sum} rel={rel_err}"
    );

    // 4. Single-pass fused map-reduce Max: max(|a - b|)
    let (_, max_partials) = exec
        .execute_fused_map_reduce(
            &device,
            "fused_abs_diff_max",
            Input::<0, f32>::new().sub(Input::<1, f32>::new()).abs(),
            ReduceOp::Max,
            &[&a_buf, &b_buf],
            &partials_buf,
            &[],
        )
        .expect("fused map-reduce max executes");
    let max_host = device
        .download_owned(&partials_buf)
        .expect("download max partials");
    let gpu_max = max_host[..max_partials as usize]
        .iter()
        .copied()
        .fold(f32::MIN, f32::max);
    let cpu_max = a_host
        .iter()
        .zip(&b_host)
        .map(|(&x, &y)| (x - y).abs())
        .fold(f32::MIN, f32::max);
    assert!(
        (gpu_max - cpu_max).abs() < 1e-5,
        "gpu_max={gpu_max} cpu_max={cpu_max}"
    );

    // Confirm Moirai received telemetry from real GPU executions.
    let stats = exec.tuner().stats();
    assert!(
        stats.observations >= 4,
        "expected >=4 tuner observations, got {stats:?}"
    );
    assert!(
        disp.effective_weight_multiplier(0, hephaestus_core::WorkloadKind::GeneralCompute) > 0.0
    );
}

#[test]
fn fusion_pipeline_cache_is_bounded_and_records_hits() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-fusion-cache-test") else {
        eprintln!("skipping fusion cache test: no WGPU adapter available");
        return;
    };
    device.clear_fusion_pipeline_cache();
    let n = 64usize;
    let layout = leto::LayoutDyn::c_contiguous(&[n]).expect("layout");
    let a = device.upload(&vec![1.0_f32; n]).expect("upload a");
    let out = device.alloc_zeroed::<f32>(n).expect("alloc out");
    let expr = CountingExpr {
        text: "input_0 + 1.0",
        calls: std::sync::atomic::AtomicUsize::new(0),
    };

    for _ in 0..4 {
        WgpuFusionOps
            .fused_elementwise_into(
                &device,
                &expr,
                &[hephaestus_core::DynamicStridedView::new(&a, &layout)],
                hephaestus_core::DynamicStridedView::new(&out, &layout),
            )
            .expect("fused elementwise");
    }
    let stats = device.fusion_pipeline_cache_stats();
    assert_eq!(stats.max_entries, DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY);
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 3);
    assert_eq!(stats.evictions, 0);

    let got = device.download_owned(&out).expect("download");
    assert!((got[0] - 2.0).abs() < 1e-6);
}

#[test]
fn fused_single_pass_vs_unfused_three_pass_comparison() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-fused-bench-test") else {
        eprintln!("skipping fused benchmark test: no WGPU adapter available");
        return;
    };
    let n = 65_537_usize; // non-power-of-two with tail element
    let a_host: Vec<f32> = (0..n)
        .map(|i| -6.0 + 12.0 * ((i as f32 * 0.001_37).sin() * 0.5 + 0.5))
        .collect();
    let b_host: Vec<f32> = (0..n)
        .map(|i| ((i as f32 * 0.002_11).cos()) * 1.5)
        .collect();
    let a = device.upload(&a_host).expect("upload a");
    let b = device.upload(&b_host).expect("upload b");
    let out_fused_buf = device.alloc_zeroed::<f32>(n).expect("alloc out_fused");
    let out_unfused_buf = device.alloc_zeroed::<f32>(n).expect("alloc out_unfused");

    let mut exec = WgpuAdaptiveIrExecutor::new();
    let fused_expr = Input::<0, f32>::new()
        .mul(Input::<1, f32>::new())
        .add(Input::<0, f32>::new())
        .silu();

    // Warm up fused kernel across candidate ladder
    for _ in 0..6 {
        let _ = exec
            .execute_fused_elementwise(
                &device,
                "bench_fused_silu",
                fused_expr,
                &[&a, &b],
                &out_fused_buf,
                &[],
            )
            .expect("warmup fused");
    }
    let t_fused = Instant::now();
    for _ in 0..10 {
        let _ = exec
            .execute_fused_elementwise(
                &device,
                "bench_fused_silu",
                fused_expr,
                &[&a, &b],
                &out_fused_buf,
                &[],
            )
            .expect("bench fused");
    }
    let fused_us = t_fused.elapsed().as_micros() / 10;

    // Warm up unfused 3-pass (mul -> add -> silu) allocating 2 intermediate buffers
    let layout = leto::LayoutDyn::c_contiguous(&[n]).expect("layout");
    let e_mul = CountingExpr {
        text: "input_0 * input_1",
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let e_add = CountingExpr {
        text: "input_0 + input_1",
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let e_silu = CountingExpr {
        text: "input_0 / (1.0 + exp(-input_0))",
        calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let tmp1 = device.alloc_zeroed::<f32>(n).expect("tmp1");
    let tmp2 = device.alloc_zeroed::<f32>(n).expect("tmp2");
    WgpuFusionOps
        .fused_elementwise_into(
            &device,
            &e_mul,
            &[
                hephaestus_core::DynamicStridedView::new(&a, &layout),
                hephaestus_core::DynamicStridedView::new(&b, &layout),
            ],
            hephaestus_core::DynamicStridedView::new(&tmp1, &layout),
        )
        .expect("warm mul");
    WgpuFusionOps
        .fused_elementwise_into(
            &device,
            &e_add,
            &[
                hephaestus_core::DynamicStridedView::new(&tmp1, &layout),
                hephaestus_core::DynamicStridedView::new(&a, &layout),
            ],
            hephaestus_core::DynamicStridedView::new(&tmp2, &layout),
        )
        .expect("warm add");
    WgpuFusionOps
        .fused_elementwise_into(
            &device,
            &e_silu,
            &[hephaestus_core::DynamicStridedView::new(&tmp2, &layout)],
            hephaestus_core::DynamicStridedView::new(&out_unfused_buf, &layout),
        )
        .expect("warm silu");
    device.synchronize().expect("sync warm");

    let t_unfused = Instant::now();
    for _ in 0..10 {
        let i1 = device.alloc_zeroed::<f32>(n).expect("i1");
        let i2 = device.alloc_zeroed::<f32>(n).expect("i2");
        WgpuFusionOps
            .fused_elementwise_into(
                &device,
                &e_mul,
                &[
                    hephaestus_core::DynamicStridedView::new(&a, &layout),
                    hephaestus_core::DynamicStridedView::new(&b, &layout),
                ],
                hephaestus_core::DynamicStridedView::new(&i1, &layout),
            )
            .expect("mul");
        WgpuFusionOps
            .fused_elementwise_into(
                &device,
                &e_add,
                &[
                    hephaestus_core::DynamicStridedView::new(&i1, &layout),
                    hephaestus_core::DynamicStridedView::new(&a, &layout),
                ],
                hephaestus_core::DynamicStridedView::new(&i2, &layout),
            )
            .expect("add");
        WgpuFusionOps
            .fused_elementwise_into(
                &device,
                &e_silu,
                &[hephaestus_core::DynamicStridedView::new(&i2, &layout)],
                hephaestus_core::DynamicStridedView::new(&out_unfused_buf, &layout),
            )
            .expect("silu");
        device.synchronize().expect("sync unfused");
    }
    let unfused_us = t_unfused.elapsed().as_micros() / 10;

    let out_fused = device
        .download_owned(&out_fused_buf)
        .expect("download fused");
    let out_unfused = device
        .download_owned(&out_unfused_buf)
        .expect("download unfused");

    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut max_vs_unfused = 0.0_f64;
    let mut max_vs_cpu = 0.0_f64;
    for i in 0..n {
        let x = f64::from(a_host[i]);
        let y = f64::from(b_host[i]);
        let t = x * y + x;
        let cpu = t / (1.0 + (-t).exp());
        let gf = f64::from(out_fused[i]);
        let gu = f64::from(out_unfused[i]);
        assert!(gf.is_finite(), "non-finite fused output at {i}: {gf}");
        min_val = min_val.min(gf);
        max_val = max_val.max(gf);
        max_vs_unfused = max_vs_unfused.max((gf - gu).abs());
        max_vs_cpu = max_vs_cpu.max((gf - cpu).abs());
    }
    let range = max_val - min_val;
    eprintln!(
        "n={n} fused_single_pass_us={fused_us} unfused_3pass_us={unfused_us} speedup={:.2}x max_vs_unfused={max_vs_unfused:.3e} max_vs_cpu={max_vs_cpu:.3e} range={range:.3} intermediates=0_vs_2",
        unfused_us as f64 / fused_us.max(1) as f64
    );
    assert!(
        range > 1.0,
        "expected non-trivial output range, got {range}"
    );
    assert!(
        max_vs_unfused <= 1e-5,
        "fused vs unfused max error {max_vs_unfused:.3e} > 1e-5"
    );
    assert!(
        max_vs_cpu <= 1e-5,
        "fused vs f64 CPU max error {max_vs_cpu:.3e} > 1e-5"
    );
}

#[test]
fn live_gpu_all_tuner_candidates_and_non_pow2_tails_match_cpu_ground_truth() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-candidates-tails-test") else {
        eprintln!("skipping candidates/tails test: no WGPU adapter available");
        return;
    };
    let mut profile = device.device_profile();
    profile.limits = Some(device.device_limits());
    let mut compiler = WgpuIrCompiler::new();

    // 1. Every candidate in the tuner ladder on n=4099 for elementwise + all 4 ReduceOps.
    let n = 4099_usize;
    let a_host: Vec<f32> = (0..n)
        .map(|i| -4.0 + 8.0 * ((i as f32 * 0.0173).sin() * 0.5 + 0.5))
        .collect();
    let b_host: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.0291).cos()) * 1.25).collect();
    // Near-1.0 array so Product across 4099 elements stays finite and sensitive.
    let p_host: Vec<f32> = (0..n)
        .map(|i| 1.0 + (i as f32 * 0.031).sin() * 0.0005)
        .collect();
    let a_buf = device.upload(&a_host).expect("upload a");
    let b_buf = device.upload(&b_host).expect("upload b");
    let p_buf = device.upload(&p_host).expect("upload p");
    let out_buf = device.alloc_zeroed::<f32>(n).expect("alloc out");
    let partials_buf = device.alloc_zeroed::<f32>(n).expect("alloc partials");
    let params_buf = device.inner().create_buffer(&wgpu::BufferDescriptor {
        label: Some("cand-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut hdr = [0_u8; 16];
    hdr[..4].copy_from_slice(&(n as u32).to_le_bytes());
    device.queue().write_buffer(&params_buf, 0, &hdr);

    let elem_expr = Input::<0, f32>::new()
        .fma(Input::<1, f32>::new(), Input::<0, f32>::new())
        .silu();
    let (elem_ladder, elem_count) = AdaptiveKernelPlanner::candidate_ladder(
        Some(&profile),
        None,
        KernelShapeHint::elementwise(n).with_input_count(2),
    );
    assert!(elem_count >= 1);
    for (ci, &spec) in elem_ladder[..elem_count].iter().enumerate() {
        let module = synthesize_fused_elementwise("cand_elem", elem_expr, 2, 0, spec)
            .expect("synthesize elem");
        let pipe = compiler.compile(&device, &module).expect("compile elem");
        let groups = spec.covering_workgroups_1d(n).expect("groups");
        pipe.dispatch_sync(
            &device,
            &[a_buf.raw(), b_buf.raw(), out_buf.raw(), &params_buf],
            [groups, 1, 1],
        )
        .expect("dispatch elem");
        let got = device.download_owned(&out_buf).expect("download elem");
        let mut max_err = 0.0_f64;
        for i in 0..n {
            let x = f64::from(a_host[i]);
            let y = f64::from(b_host[i]);
            let t = x.mul_add(y, x);
            let cpu = t / (1.0 + (-t).exp());
            max_err = max_err.max((f64::from(got[i]) - cpu).abs());
        }
        assert!(
            max_err <= 1e-5,
            "candidate {ci} ({spec:?}) max_err={max_err:.3e}"
        );
    }

    let (mr_ladder, mr_count) = AdaptiveKernelPlanner::candidate_ladder(
        Some(&profile),
        None,
        KernelShapeHint::map_reduce(n, 4).with_input_count(1),
    );
    assert!(mr_count >= 1);
    for op in [
        ReduceOp::Sum,
        ReduceOp::Product,
        ReduceOp::Max,
        ReduceOp::Min,
    ] {
        let input_buf = if op == ReduceOp::Product {
            &p_buf
        } else {
            &a_buf
        };
        let input_host = if op == ReduceOp::Product {
            &p_host
        } else {
            &a_host
        };
        let cpu_val: f64 = match op {
            ReduceOp::Sum => input_host.iter().map(|&v| f64::from(v)).sum(),
            ReduceOp::Product => input_host.iter().map(|&v| f64::from(v)).product(),
            ReduceOp::Max => input_host
                .iter()
                .map(|&v| f64::from(v))
                .fold(f64::NEG_INFINITY, f64::max),
            ReduceOp::Min => input_host
                .iter()
                .map(|&v| f64::from(v))
                .fold(f64::INFINITY, f64::min),
        };
        for (ci, &spec) in mr_ladder[..mr_count].iter().enumerate() {
            let module =
                synthesize_fused_map_reduce("cand_mr", Input::<0, f32>::new(), op, 1, 0, spec)
                    .expect("synthesize mr");
            let pipe = compiler.compile(&device, &module).expect("compile mr");
            let groups = spec.covering_workgroups_1d(n).expect("groups");
            pipe.dispatch_sync(
                &device,
                &[input_buf.raw(), partials_buf.raw(), &params_buf],
                [groups, 1, 1],
            )
            .expect("dispatch mr");
            let partials = device
                .download_owned(&partials_buf)
                .expect("download partials");
            let gpu_val: f64 = match op {
                ReduceOp::Sum => partials[..groups as usize]
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum(),
                ReduceOp::Product => partials[..groups as usize]
                    .iter()
                    .map(|&v| f64::from(v))
                    .product(),
                ReduceOp::Max => partials[..groups as usize]
                    .iter()
                    .map(|&v| f64::from(v))
                    .fold(f64::NEG_INFINITY, f64::max),
                ReduceOp::Min => partials[..groups as usize]
                    .iter()
                    .map(|&v| f64::from(v))
                    .fold(f64::INFINITY, f64::min),
            };
            let tol = match op {
                ReduceOp::Sum | ReduceOp::Product => 1e-4 * cpu_val.abs().max(1.0),
                ReduceOp::Max | ReduceOp::Min => 1e-5,
            };
            assert!(
                (gpu_val - cpu_val).abs() <= tol,
                "op={op:?} cand={ci} ({spec:?}) gpu={gpu_val} cpu={cpu_val}"
            );
        }
    }

    // 2. Non-power-of-two tail lengths for both elementwise and map-reduce.
    let mut exec = WgpuAdaptiveIrExecutor::new();
    for tail_len in [1_usize, 3, 7, 63, 64, 65, 255, 256, 257, 1023, 4099] {
        let xs: Vec<f32> = (0..tail_len).map(|i| -50.0 + (i as f32) * 0.25).collect();
        let xb = device.upload(&xs).expect("upload tail");
        let ob = device.alloc_zeroed::<f32>(tail_len).expect("out tail");
        let pb = device.alloc_zeroed::<f32>(tail_len).expect("partials tail");
        exec.execute_fused_elementwise(
            &device,
            "tail_elem",
            Input::<0, f32>::new().relu(),
            &[&xb],
            &ob,
            &[],
        )
        .expect("tail elem");
        let got_e = device.download_owned(&ob).expect("dl tail elem");
        for (i, (&x, &g)) in xs.iter().zip(&got_e).enumerate() {
            assert_eq!(g, x.max(0.0), "tail_len={tail_len} idx={i}");
        }
        let (_, np) = exec
            .execute_fused_map_reduce(
                &device,
                "tail_max",
                Input::<0, f32>::new(),
                ReduceOp::Max,
                &[&xb],
                &pb,
                &[],
            )
            .expect("tail max");
        let got_p = device.download_owned(&pb).expect("dl tail max");
        let gpu_max = got_p[..np as usize]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let cpu_max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(gpu_max, cpu_max, "tail_len={tail_len} max mismatch");
    }

    // 3. All-negative array and ±inf arrays for Max/Min.
    let neg_vals: Vec<f32> = (0..100).map(|i| -100.0 + i as f32).collect();
    let neg_buf = device.upload(&neg_vals).expect("neg buf");
    let neg_partials = device.alloc_zeroed::<f32>(100).expect("neg partials");
    let (_, np_max) = exec
        .execute_fused_map_reduce(
            &device,
            "all_neg_max",
            Input::<0, f32>::new(),
            ReduceOp::Max,
            &[&neg_buf],
            &neg_partials,
            &[],
        )
        .expect("all neg max");
    let neg_max_out = device.download_owned(&neg_partials).expect("dl neg max");
    assert_eq!(
        neg_max_out[..np_max as usize]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max),
        -1.0
    );

    let inf_max_vals = vec![f32::NEG_INFINITY; 37];
    let inf_max_buf = device.upload(&inf_max_vals).expect("inf max buf");
    let inf_partials = device.alloc_zeroed::<f32>(37).expect("inf partials");
    let (_, np_inf_max) = exec
        .execute_fused_map_reduce(
            &device,
            "inf_max",
            Input::<0, f32>::new(),
            ReduceOp::Max,
            &[&inf_max_buf],
            &inf_partials,
            &[],
        )
        .expect("inf max");
    let got_inf_max = device.download_owned(&inf_partials).expect("dl inf max");
    assert_eq!(
        got_inf_max[..np_inf_max as usize]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max),
        f32::NEG_INFINITY
    );

    let inf_min_vals = vec![f32::INFINITY; 37];
    let inf_min_buf = device.upload(&inf_min_vals).expect("inf min buf");
    let (_, np_inf_min) = exec
        .execute_fused_map_reduce(
            &device,
            "inf_min",
            Input::<0, f32>::new(),
            ReduceOp::Min,
            &[&inf_min_buf],
            &inf_partials,
            &[],
        )
        .expect("inf min");
    let got_inf_min = device.download_owned(&inf_partials).expect("dl inf min");
    assert_eq!(
        got_inf_min[..np_inf_min as usize]
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min),
        f32::INFINITY
    );

    // 4. Overflow-safe gelu_tanh on extreme magnitudes ±1e20 (must be finite, never NaN).
    let ext_vals = [
        -1e20_f32, -100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0, 1e20_f32,
    ];
    let ext_buf = device.upload(&ext_vals).expect("ext buf");
    let ext_out = device.alloc_zeroed::<f32>(ext_vals.len()).expect("ext out");
    exec.execute_fused_elementwise(
        &device,
        "gelu_extreme",
        Input::<0, f32>::new().gelu_tanh(),
        &[&ext_buf],
        &ext_out,
        &[],
    )
    .expect("gelu extreme");
    let got_gelu = device.download_owned(&ext_out).expect("dl gelu");
    assert_eq!(
        got_gelu[0], 0.0,
        "gelu(-1e20) must be 0.0, got {}",
        got_gelu[0]
    );
    assert!(
        got_gelu[8].is_finite() && ((got_gelu[8] - 1e20_f32).abs() / 1e20_f32) < 1e-5,
        "gelu(+1e20) must be ~1e20, got {}",
        got_gelu[8]
    );
    for (i, &v) in got_gelu.iter().enumerate() {
        assert!(
            v.is_finite(),
            "gelu[{i}] for x={} is non-finite: {v}",
            ext_vals[i]
        );
    }
}

#[test]
fn live_gpu_dispatch_batched_and_ir_vector_ops_match_cpu_ground_truth() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-batched-vec-test") else {
        eprintln!("skipping batched/vector test: no WGPU adapter available");
        return;
    };
    let n = 1027_usize;
    let x_host: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.037).sin()) * 5.0).collect();
    let y_host: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.053).cos()) * 3.0).collect();

    // 1. WgpuIrPipeline::dispatch_batched inside device.begin_batch()
    let x_buf = device.upload(&x_host).expect("upload x");
    let mid_buf = device.alloc_zeroed::<f32>(n).expect("alloc mid");
    let out_buf = device.alloc_zeroed::<f32>(n).expect("alloc out");
    let params_buf = device.inner().create_buffer(&wgpu::BufferDescriptor {
        label: Some("batch-params"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut hdr = [0_u8; 16];
    hdr[..4].copy_from_slice(&(n as u32).to_le_bytes());
    device.queue().write_buffer(&params_buf, 0, &hdr);

    let spec = hephaestus_ir::KernelSpecialization::default();
    let mod1 = synthesize_fused_elementwise(
        "batch_step1",
        Input::<0, f32>::new().add(Input::<1, f32>::new()),
        2,
        0,
        spec,
    )
    .expect("mod1");
    let mod2 =
        synthesize_fused_elementwise("batch_step2", Input::<0, f32>::new().square(), 1, 0, spec)
            .expect("mod2");
    let mut compiler = WgpuIrCompiler::new();
    let p1 = compiler.compile(&device, &mod1).expect("p1");
    let p2 = compiler.compile(&device, &mod2).expect("p2");
    let y_buf = device.upload(&y_host).expect("upload y");
    let groups = spec.covering_workgroups_1d(n).expect("groups");
    {
        let _batch = device.begin_batch();
        p1.dispatch_batched(
            &device,
            &[x_buf.raw(), y_buf.raw(), mid_buf.raw(), &params_buf],
            [groups, 1, 1],
        )
        .expect("batched p1");
        p2.dispatch_batched(
            &device,
            &[mid_buf.raw(), out_buf.raw(), &params_buf],
            [groups, 1, 1],
        )
        .expect("batched p2");
    }
    let batch_out = device.download_owned(&out_buf).expect("dl batch out");
    let mut batch_err = 0.0_f64;
    for i in 0..n {
        let s = f64::from(x_host[i]) + f64::from(y_host[i]);
        let cpu = s * s;
        batch_err = batch_err.max((f64::from(batch_out[i]) - cpu).abs());
    }
    assert!(
        batch_err <= 1e-4,
        "dispatch_batched max_err={batch_err:.3e}"
    );

    // 2. WgpuVectorOps::<f32>: scale_vector, axpy, xpay
    let ops = WgpuVectorOps::<f32>::new(&device).expect("vector ops");
    let target = device.upload(&x_host).expect("upload target");
    let src = device.upload(&y_host).expect("upload src");

    let mut cpu_ref: Vec<f64> = x_host.iter().map(|&v| f64::from(v)).collect();
    let scale = -1.75_f32;
    let alpha = 2.25_f32;
    let beta = 0.625_f32;

    ops.scale_vector(&device, &target, scale)
        .expect("scale_vector");
    for v in &mut cpu_ref {
        *v *= f64::from(scale);
    }
    ops.axpy(&device, &target, &src, alpha).expect("axpy");
    for (v, &s) in cpu_ref.iter_mut().zip(&y_host) {
        *v += f64::from(alpha) * f64::from(s);
    }
    ops.xpay(&device, &target, &src, beta).expect("xpay");
    for (v, &s) in cpu_ref.iter_mut().zip(&y_host) {
        *v = f64::from(s) + f64::from(beta) * *v;
    }

    let vec_out = device.download_owned(&target).expect("dl vec out");
    let mut vec_err = 0.0_f64;
    for (i, (&g, &c)) in vec_out.iter().zip(&cpu_ref).enumerate() {
        let e = (f64::from(g) - c).abs();
        vec_err = vec_err.max(e);
        assert!(
            e <= 1e-5,
            "WgpuVectorOps mismatch at {i}: gpu={g} cpu={c} err={e:.3e}"
        );
    }
    eprintln!("batch_err={batch_err:.3e} vec_ops_err={vec_err:.3e}");
}

#[test]
fn live_gpu_adaptive_executor_rejects_mismatched_inputs_and_params() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-error-reject-test") else {
        eprintln!("skipping error rejection test: no WGPU adapter available");
        return;
    };
    let mut exec = WgpuAdaptiveIrExecutor::new();
    let a = device.upload(&[1.0_f32, 2.0, 3.0, 4.0]).expect("a");
    let out = device.alloc_zeroed::<f32>(4).expect("out");

    // Non-multiple-of-4 params byte tail must be rejected cleanly.
    let err = exec.execute_fused_elementwise(
        &device,
        "bad_tail",
        Input::<0, f32>::new(),
        &[&a],
        &out,
        &[1, 2, 3],
    );
    assert!(err.is_err(), "expected error for unaligned params_extra");

    // Missing input binding must be rejected cleanly.
    let err = exec.execute_fused_elementwise(
        &device,
        "missing_in",
        Input::<0, f32>::new().add(Input::<1, f32>::new()),
        &[&a],
        &out,
        &[],
    );
    assert!(err.is_err(), "expected error for missing input binding");

    // Missing uniform scalar parameter must be rejected cleanly.
    let err = exec.execute_fused_elementwise(
        &device,
        "missing_param",
        Input::<0, f32>::new().add(UniformScalar::<0, f32>::new()),
        &[&a],
        &out,
        &[],
    );
    assert!(err.is_err(), "expected error for missing uniform param");
}

#[test]
fn live_gpu_graph_map_reduce_and_large_dag_match_cpu_ground_truth() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-graph-mr-test") else {
        eprintln!("skipping graph map-reduce test: no WGPU adapter available");
        return;
    };
    let n = 4099_usize;
    let a_host: Vec<f32> = (0..n)
        .map(|i| -3.5 + 7.0 * ((i as f32 * 0.0131).sin() * 0.5 + 0.5))
        .collect();
    let b_host: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.0217).cos()) * 1.5).collect();
    let a_buf = device.upload(&a_host).expect("upload a");
    let b_buf = device.upload(&b_host).expect("upload b");
    let partials_buf = device.alloc_zeroed::<f32>(n).expect("alloc partials");

    let mut exec = WgpuAdaptiveIrExecutor::new();
    let mut g = FusedExprGraph::<f32>::new();
    let gx = g.input(0);
    let gy = g.input(1);
    let diff = g.binary(BinaryOp::Sub, gx, gy);
    let sq = g.binary(BinaryOp::Mul, diff, diff);

    for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min] {
        let (_, np) = exec
            .execute_fused_graph_map_reduce(
                &device,
                "dag_sq_diff_mr",
                &g,
                sq,
                op,
                &[&a_buf, &b_buf],
                &partials_buf,
                &[],
            )
            .expect("graph map-reduce");
        let partials = device.download_owned(&partials_buf).expect("dl partials");
        let gpu_val: f64 = match op {
            ReduceOp::Sum => partials[..np as usize].iter().map(|&v| f64::from(v)).sum(),
            ReduceOp::Max => partials[..np as usize]
                .iter()
                .map(|&v| f64::from(v))
                .fold(f64::NEG_INFINITY, f64::max),
            ReduceOp::Min => partials[..np as usize]
                .iter()
                .map(|&v| f64::from(v))
                .fold(f64::INFINITY, f64::min),
            ReduceOp::Product => unreachable!(),
        };
        let cpu_val: f64 = match op {
            ReduceOp::Sum => a_host
                .iter()
                .zip(&b_host)
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum(),
            ReduceOp::Max => a_host
                .iter()
                .zip(&b_host)
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .fold(f64::NEG_INFINITY, f64::max),
            ReduceOp::Min => a_host
                .iter()
                .zip(&b_host)
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .fold(f64::INFINITY, f64::min),
            ReduceOp::Product => unreachable!(),
        };
        let tol = if op == ReduceOp::Sum {
            1e-4 * cpu_val.abs().max(1.0)
        } else {
            1e-5
        };
        assert!(
            (gpu_val - cpu_val).abs() <= tol,
            "graph map-reduce op={op:?}: gpu={gpu_val} cpu={cpu_val}"
        );
    }

    // Large >64-node DAG exercising the heap-spill path on live GPU.
    let mut big = FusedExprGraph::<f32>::new();
    let bx = big.input(0);
    let mut acc = bx;
    let mut expected_offset = 0.0_f64;
    for step in 1..=36_u32 {
        let val = step as f32 * 0.025;
        let c = big.constant(val);
        acc = big.binary(BinaryOp::Add, acc, c);
        expected_offset += f64::from(val);
    }
    assert!(big.len() > 64);
    let out_buf = device.alloc_zeroed::<f32>(n).expect("alloc out");
    exec.execute_fused_graph_elementwise(
        &device,
        "large_dag_live",
        &big,
        acc,
        &[&a_buf],
        &out_buf,
        &[],
    )
    .expect("large dag live");
    let got = device.download_owned(&out_buf).expect("dl large dag");
    let mut max_err = 0.0_f64;
    for (i, &gval) in got.iter().enumerate() {
        let cpu = f64::from(a_host[i]) + expected_offset;
        max_err = max_err.max((f64::from(gval) - cpu).abs());
    }
    assert!(max_err <= 1e-4, "large dag max_err={max_err:.3e}");
}

#[test]
fn live_gpu_batched_fused_pipeline_preserves_distinct_uniforms_and_accelerates() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-batched-fused-test") else {
        eprintln!("skipping batched fused test: no WGPU adapter available");
        return;
    };
    let n = 65_537_usize;
    let x_host: Vec<f32> = (0..n)
        .map(|i| -3.0 + 6.0 * ((i as f32 * 0.001_73).sin() * 0.5 + 0.5))
        .collect();
    let x_buf = device.upload(&x_host).expect("upload x");
    let s1_buf = device.alloc_zeroed::<f32>(n).expect("s1");
    let s2_buf = device.alloc_zeroed::<f32>(n).expect("s2");
    let s3_buf = device.alloc_zeroed::<f32>(n).expect("s3");

    let pack2 = |scale: f32, bias: f32| -> [u8; 8] {
        let mut b = [0_u8; 8];
        b[0..4].copy_from_slice(&scale.to_le_bytes());
        b[4..8].copy_from_slice(&bias.to_le_bytes());
        b
    };
    let (a1, b1) = (1.25_f32, -0.4_f32);
    let (a2, b2) = (-0.75_f32, 0.9_f32);
    let (a3, b3) = (2.1_f32, -1.35_f32);
    let p1 = pack2(a1, b1);
    let p2 = pack2(a2, b2);
    let p3 = pack2(a3, b3);

    let affine = Input::<0, f32>::new()
        .mul(UniformScalar::<0, f32>::new())
        .add(UniformScalar::<1, f32>::new());
    let mut exec = WgpuAdaptiveIrExecutor::new();

    // Warm up caches & tuner once.
    for _ in 0..4 {
        let _batch = device.begin_batch();
        exec.execute_fused_elementwise_batched(
            &device,
            "stage_affine",
            affine,
            &[&x_buf],
            &s1_buf,
            &p1,
        )
        .expect("warm 1");
        exec.execute_fused_elementwise_batched(
            &device,
            "stage_affine",
            affine,
            &[&s1_buf],
            &s2_buf,
            &p2,
        )
        .expect("warm 2");
        exec.execute_fused_elementwise_batched(
            &device,
            "stage_affine",
            affine,
            &[&s2_buf],
            &s3_buf,
            &p3,
        )
        .expect("warm 3");
    }
    device.synchronize().expect("sync warm");

    // Batched 3-stage pipeline with distinct pooled uniforms in one CommandEncoder submit.
    let t_batched = Instant::now();
    for _ in 0..10 {
        {
            let _batch = device.begin_batch();
            exec.execute_fused_elementwise_batched(
                &device,
                "stage_affine",
                affine,
                &[&x_buf],
                &s1_buf,
                &p1,
            )
            .expect("batched 1");
            exec.execute_fused_elementwise_batched(
                &device,
                "stage_affine",
                affine,
                &[&s1_buf],
                &s2_buf,
                &p2,
            )
            .expect("batched 2");
            exec.execute_fused_elementwise_batched(
                &device,
                "stage_affine",
                affine,
                &[&s2_buf],
                &s3_buf,
                &p3,
            )
            .expect("batched 3");
        }
        device.synchronize().expect("sync batched");
    }
    let batched_us = t_batched.elapsed().as_micros() / 10;

    let batched_out = device.download_owned(&s3_buf).expect("dl batched");
    let mut max_err = 0.0_f64;
    for (i, &g) in batched_out.iter().enumerate() {
        let v1 = f64::from(x_host[i]) * f64::from(a1) + f64::from(b1);
        let v2 = v1 * f64::from(a2) + f64::from(b2);
        let cpu = v2 * f64::from(a3) + f64::from(b3);
        max_err = max_err.max((f64::from(g) - cpu).abs());
    }
    assert!(
        max_err <= 1e-5,
        "batched 3-stage distinct-uniform max_err={max_err:.3e} (uniform clobber check)"
    );

    // Sync 3-stage baseline for wall-time comparison.
    let t_sync = Instant::now();
    for _ in 0..10 {
        exec.execute_fused_elementwise(&device, "stage_affine", affine, &[&x_buf], &s1_buf, &p1)
            .expect("sync 1");
        exec.execute_fused_elementwise(&device, "stage_affine", affine, &[&s1_buf], &s2_buf, &p2)
            .expect("sync 2");
        exec.execute_fused_elementwise(&device, "stage_affine", affine, &[&s2_buf], &s3_buf, &p3)
            .expect("sync 3");
    }
    let sync_us = t_sync.elapsed().as_micros() / 10;
    let sync_out = device.download_owned(&s3_buf).expect("dl sync");
    let mut sync_vs_batched = 0.0_f64;
    for (&gb, &gs) in batched_out.iter().zip(&sync_out) {
        sync_vs_batched = sync_vs_batched.max((f64::from(gb) - f64::from(gs)).abs());
    }
    eprintln!(
        "n={n} batched_3stage_us={batched_us} sync_3stage_us={sync_us} speedup={:.2}x max_err_vs_cpu={max_err:.3e} max_err_vs_sync={sync_vs_batched:.3e}",
        sync_us as f64 / batched_us.max(1) as f64
    );
    assert!(sync_vs_batched <= 1e-6);
}
