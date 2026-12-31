//! Live GPU integration tests for `WgpuAdaptiveIrExecutor`, monomorphized
//! automatic fused-kernel synthesis, dynamic CSE/FMA DAG execution, fused
//! map-reduce, and bounded lazy `FusionPipelineCache` regression checks (#704, #705).

use std::sync::Arc;
use std::time::Instant;

use hephaestus_core::{
    AdaptiveDispatchRegulator, ComputeDevice, FusedElementwiseOps, FusedExpression,
    SystemMemoryRegulator, Wgsl,
};
use hephaestus_ir::{BinaryOp, FusedExprGraph, Input, IrExprExt, ReduceOp, UniformScalar};
use hephaestus_wgpu::{
    DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY, WgpuAdaptiveIrExecutor, WgpuDevice, WgpuFusionOps,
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
    let n = 1 << 16; // 65,536 elements
    let a = device.upload(&vec![0.5_f32; n]).expect("upload a");
    let b = device.upload(&vec![0.25_f32; n]).expect("upload b");
    let out = device.alloc_zeroed::<f32>(n).expect("alloc out");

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
                &out,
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
                &out,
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
            hephaestus_core::DynamicStridedView::new(&out, &layout),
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
                hephaestus_core::DynamicStridedView::new(&out, &layout),
            )
            .expect("silu");
        device.synchronize().expect("sync unfused");
    }
    let unfused_us = t_unfused.elapsed().as_micros() / 10;
    let out_fused = device.download_owned(&out).expect("download fused");
    eprintln!(
        "fused_single_pass_us={fused_us} unfused_3pass_us={unfused_us} speedup={:.2}x intermediates=0_vs_2",
        unfused_us as f64 / fused_us.max(1) as f64
    );
    let expected = (0.5_f32 * 0.25_f32 + 0.5_f32) / (1.0 + (-(0.5_f32 * 0.25_f32 + 0.5_f32)).exp());
    assert!(
        (out_fused[0] - expected).abs() < 1e-5,
        "unfused={:.6} expected={expected:.6}",
        out_fused[0]
    );
    assert!(
        (out_fused[n - 1] - expected).abs() < 1e-5,
        "unfused_last={:.6} expected={expected:.6}",
        out_fused[n - 1]
    );
}
