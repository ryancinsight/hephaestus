//! Deferred command-encoder batching regression contracts.

use hephaestus_core::{
    Adam, AdamParameters, AddOp, AttentionForwardOperands, AttentionMask, AttentionOps, BlockWidth,
    CatOps, ComputeDevice, ElementwiseOps, GtOp, LeakyReluOp, MulOp, NegOp, ParameterizedUnaryOps,
    Sgd, SgdParameters, StatefulUpdateOperands, StatefulUpdateOps, StridedView, SumOp,
};
use hephaestus_wgpu::{
    StridedOperand, WgpuAttentionOps, WgpuCatOps, WgpuElementwiseOps, WgpuParameterizedUnaryOps,
    WgpuStatefulUpdateOps, matmul_into, prepare_reduce_axis_into, scalar_elementwise_into,
    scalar_elementwise_strided_into,
};
use leto::Layout;

pub(super) fn batch_uniform_non_clobber_and_ordering() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    // 1. Uniform non-clobber across many batched ops using pooled uniforms.
    let base = device
        .upload(&[1.0_f32, 2.0, 3.0, 4.0])
        .expect("upload base");
    let mut outs = Vec::with_capacity(32);
    for _ in 0..32 {
        outs.push(device.alloc_zeroed::<f32>(4).expect("alloc out"));
    }
    device
        .with_batch(|dev| {
            for (i, out) in outs.iter().enumerate() {
                scalar_elementwise_into::<AddOp, f32>(
                    dev,
                    &base,
                    (i + 1) as f32 * 10.0,
                    out,
                    BlockWidth::DEFAULT,
                )?;
            }
            Ok(())
        })
        .expect("with_batch uniform non-clobber");
    for (i, out) in outs.iter().enumerate() {
        let s = (i + 1) as f32 * 10.0;
        let got = device.download_owned(out).expect("dl out");
        assert_eq!(got, vec![1.0 + s, 2.0 + s, 3.0 + s, 4.0 + s], "op {i}");
    }

    // 2. write_buffer RAW ordering: queued GPU write before host write_buffer must flush first.
    let dst = device.alloc_zeroed::<f32>(4).expect("alloc dst");
    let after = device.alloc_zeroed::<f32>(4).expect("alloc after");
    device
        .with_batch(|dev| {
            scalar_elementwise_into::<AddOp, f32>(dev, &base, 100.0, &dst, BlockWidth::DEFAULT)?;
            // Must auto-flush so the GPU op does not overwrite the host write below.
            dev.write_buffer(&dst, &[9.0, 8.0, 7.0, 6.0])?;
            scalar_elementwise_into::<AddOp, f32>(dev, &dst, 1.0, &after, BlockWidth::DEFAULT)?;
            Ok(())
        })
        .expect("with_batch write_buffer RAW");
    assert_eq!(
        device.download_owned(&dst).expect("dl dst"),
        vec![9.0, 8.0, 7.0, 6.0]
    );
    assert_eq!(
        device.download_owned(&after).expect("dl after"),
        vec![10.0, 9.0, 8.0, 7.0]
    );

    // 3. download auto-flush inside an open batch guard.
    let guard = device.begin_batch();
    scalar_elementwise_into::<AddOp, f32>(&device, &base, 5.0, &dst, BlockWidth::DEFAULT)
        .expect("op 1");
    assert_eq!(
        device.download_owned(&dst).expect("dl inside guard"),
        vec![6.0, 7.0, 8.0, 9.0]
    );
    scalar_elementwise_into::<AddOp, f32>(&device, &dst, 2.0, &after, BlockWidth::DEFAULT)
        .expect("op 2");
    guard.finish().expect("finish outer guard");
    assert_eq!(
        device.download_owned(&after).expect("dl after guard"),
        vec![8.0, 9.0, 10.0, 11.0]
    );

    // 4. Nested begin_batch guards and auto-flush past 256 ops.
    let outer = device.begin_batch();
    let acc = device.upload(&[0.0_f32; 4]).expect("upload acc");
    let tmp = device.alloc_zeroed::<f32>(4).expect("alloc tmp");
    {
        let inner = device.begin_batch();
        for _ in 0..140 {
            scalar_elementwise_into::<AddOp, f32>(&device, &acc, 1.0, &tmp, BlockWidth::DEFAULT)
                .expect("nested add 1");
            scalar_elementwise_into::<AddOp, f32>(&device, &tmp, 1.0, &acc, BlockWidth::DEFAULT)
                .expect("nested add 2");
        }
        inner.finish().expect("inner finish");
    }
    outer.finish().expect("outer finish");
    assert_eq!(
        device.download_owned(&acc).expect("dl nested acc"),
        vec![280.0; 4]
    );

    // 5. Mixing batched matmul_into with cat_into inside with_batch preserves exact ordering.
    let a = device.upload(&[1.0_f32, 2.0, 3.0, 4.0]).expect("mm a");
    let b = device.upload(&[2.0_f32, 0.0, 0.0, 3.0]).expect("mm b");
    let c = device.alloc_zeroed::<f32>(4).expect("mm c");
    let d2 = device
        .upload(&[10.0_f32, 20.0, 30.0, 40.0])
        .expect("cat d2");
    let cat_out = device.alloc_zeroed::<f32>(8).expect("cat out");
    let l2 = Layout::c_contiguous([2, 2]).expect("l2");
    let l4 = Layout::c_contiguous([4, 2]).expect("l4");
    device
        .with_batch(|dev| {
            matmul_into(
                dev,
                StridedOperand {
                    buffer: &a,
                    layout: &l2,
                },
                StridedOperand {
                    buffer: &b,
                    layout: &l2,
                },
                StridedOperand {
                    buffer: &c,
                    layout: &l2,
                },
            )?;
            WgpuCatOps.cat_into(
                dev,
                &[StridedView::new(&c, &l2), StridedView::new(&d2, &l2)],
                0,
                StridedView::new(&cat_out, &l4),
            )
        })
        .expect("with_batch matmul + cat");
    assert_eq!(
        device.download_owned(&cat_out).expect("dl cat out"),
        vec![2.0, 6.0, 6.0, 12.0, 10.0, 20.0, 30.0, 40.0]
    );
}

/// Regression for Bug #1: `PreparedElementwise` dropped before batch flush
/// across unary, binary, scalar, and typed-binary seam dispatches.
pub(super) fn batch_retains_prepared_elementwise_uniforms_after_drop() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let ops = WgpuElementwiseOps;
    let base_vals = [-2.0_f32, -0.5, 0.5, 1.5, 3.0, -4.0, 2.0, 5.0];
    let rhs_vals = [1.0_f32, -1.0, 0.25, 2.0, 3.0, -1.0, 4.0, 1.0];
    let base = device.upload(&base_vals).expect("upload base");
    let rhs = device.upload(&rhs_vals).expect("upload rhs");

    let shapes: [[usize; 2]; 4] = [[2, 4], [4, 2], [1, 8], [8, 1]];
    let scalars = [10.0_f32, -25.0, 77.5, 3.25];
    let layouts: Vec<Layout<2>> = shapes
        .iter()
        .map(|&s| Layout::c_contiguous(s).expect("layout"))
        .collect();

    type Ew = WgpuElementwiseOps;
    type Dev = hephaestus_wgpu::WgpuDevice;
    fn dispatch_u(
        dev: &Dev,
        p: &hephaestus_wgpu::PreparedElementwise,
    ) -> hephaestus_core::Result<()> {
        <Ew as ElementwiseOps<Dev, f32>>::dispatch_unary::<2>(&WgpuElementwiseOps, dev, p)
    }
    fn dispatch_b(
        dev: &Dev,
        p: &hephaestus_wgpu::PreparedElementwise,
    ) -> hephaestus_core::Result<()> {
        <Ew as ElementwiseOps<Dev, f32>>::dispatch_binary::<2>(&WgpuElementwiseOps, dev, p)
    }
    fn dispatch_s(
        dev: &Dev,
        p: &hephaestus_wgpu::PreparedElementwise,
    ) -> hephaestus_core::Result<()> {
        <Ew as ElementwiseOps<Dev, f32>>::dispatch_scalar::<2>(&WgpuElementwiseOps, dev, p)
    }
    fn dispatch_t(
        dev: &Dev,
        p: &hephaestus_wgpu::PreparedElementwise,
    ) -> hephaestus_core::Result<()> {
        <Ew as ElementwiseOps<Dev, f32>>::dispatch_typed_binary::<2>(&WgpuElementwiseOps, dev, p)
    }

    // Unbatched ground truth.
    let mut exp_unary = Vec::new();
    let mut exp_binary = Vec::new();
    let mut exp_scalar = Vec::new();
    let mut exp_typed = Vec::new();
    for (layout, &scalar) in layouts.iter().zip(&scalars) {
        let u_out = device.alloc_zeroed::<f32>(8).expect("u_out");
        let b_out = device.alloc_zeroed::<f32>(8).expect("b_out");
        let s_out = device.alloc_zeroed::<f32>(8).expect("s_out");
        let t_out = device.alloc_zeroed::<f32>(8).expect("t_out");
        let pu = ops
            .prepare_unary_into::<NegOp, 2>(
                &device,
                StridedView::new(&base, layout),
                StridedView::new(&u_out, layout),
            )
            .expect("pu");
        dispatch_u(&device, &pu).expect("du");
        let pb = ops
            .prepare_binary_into::<AddOp, 2>(
                &device,
                StridedView::new(&base, layout),
                StridedView::new(&rhs, layout),
                StridedView::new(&b_out, layout),
            )
            .expect("pb");
        dispatch_b(&device, &pb).expect("db");
        let ps = ops
            .prepare_scalar_into::<MulOp, 2>(
                &device,
                StridedView::new(&base, layout),
                scalar,
                StridedView::new(&s_out, layout),
            )
            .expect("ps");
        dispatch_s(&device, &ps).expect("ds");
        let pt = ops
            .prepare_typed_binary_into::<GtOp, 2>(
                &device,
                StridedView::new(&base, layout),
                StridedView::new(&rhs, layout),
                StridedView::new(&t_out, layout),
            )
            .expect("pt");
        dispatch_t(&device, &pt).expect("dt");
        exp_unary.push(device.download_owned(&u_out).expect("dl u"));
        exp_binary.push(device.download_owned(&b_out).expect("dl b"));
        exp_scalar.push(device.download_owned(&s_out).expect("dl s"));
        exp_typed.push(device.download_owned(&t_out).expect("dl t"));
    }

    // Batched: dispatch each prepared handle and immediately drop it before
    // the next preparation recycles from the uniform pool.
    let mut got_u_bufs = Vec::new();
    let mut got_b_bufs = Vec::new();
    let mut got_s_bufs = Vec::new();
    let mut got_t_bufs = Vec::new();
    for _ in 0..layouts.len() {
        got_u_bufs.push(device.alloc_zeroed::<f32>(8).expect("u_out"));
        got_b_bufs.push(device.alloc_zeroed::<f32>(8).expect("b_out"));
        got_s_bufs.push(device.alloc_zeroed::<f32>(8).expect("s_out"));
        got_t_bufs.push(device.alloc_zeroed::<f32>(8).expect("t_out"));
    }
    device
        .with_batch(|dev| {
            for (i, (layout, &scalar)) in layouts.iter().zip(&scalars).enumerate() {
                let pu = ops.prepare_unary_into::<NegOp, 2>(
                    dev,
                    StridedView::new(&base, layout),
                    StridedView::new(&got_u_bufs[i], layout),
                )?;
                dispatch_u(dev, &pu)?;
                drop(pu);

                let pb = ops.prepare_binary_into::<AddOp, 2>(
                    dev,
                    StridedView::new(&base, layout),
                    StridedView::new(&rhs, layout),
                    StridedView::new(&got_b_bufs[i], layout),
                )?;
                dispatch_b(dev, &pb)?;
                drop(pb);

                let ps = ops.prepare_scalar_into::<MulOp, 2>(
                    dev,
                    StridedView::new(&base, layout),
                    scalar,
                    StridedView::new(&got_s_bufs[i], layout),
                )?;
                dispatch_s(dev, &ps)?;
                drop(ps);

                let pt = ops.prepare_typed_binary_into::<GtOp, 2>(
                    dev,
                    StridedView::new(&base, layout),
                    StridedView::new(&rhs, layout),
                    StridedView::new(&got_t_bufs[i], layout),
                )?;
                dispatch_t(dev, &pt)?;
                drop(pt);
            }
            // Extra broadcast-offset dispatches using the same uniform pool bucket.
            let slice_layout = Layout::try_new([2, 2], [2, 1], 4).expect("slice");
            let dummy_out = dev.alloc_zeroed::<f32>(4).expect("dummy");
            let ps_extra = ops.prepare_scalar_into::<AddOp, 2>(
                dev,
                StridedView::new(&base, &slice_layout),
                999.0,
                StridedView::new(&dummy_out, &Layout::c_contiguous([2, 2]).expect("c22")),
            )?;
            dispatch_s(dev, &ps_extra)?;
            drop(ps_extra);
            Ok(())
        })
        .expect("with_batch prepared elementwise");

    for i in 0..layouts.len() {
        assert_eq!(
            device.download_owned(&got_u_bufs[i]).expect("dl u"),
            exp_unary[i],
            "unary {i}"
        );
        assert_eq!(
            device.download_owned(&got_b_bufs[i]).expect("dl b"),
            exp_binary[i],
            "binary {i}"
        );
        assert_eq!(
            device.download_owned(&got_s_bufs[i]).expect("dl s"),
            exp_scalar[i],
            "scalar {i}"
        );
        assert_eq!(
            device.download_owned(&got_t_bufs[i]).expect("dl t"),
            exp_typed[i],
            "typed_binary {i}"
        );
    }
}

/// Regression for Bugs #2, #3, #4: `parameterized_unary_into`,
/// `stateful_update` (1-state SGD and 2-state Adam), and
/// `scalar_elementwise_strided_into` retain all pooled uniform buffers until
/// batch flush.
pub(super) fn batch_retains_parameterized_stateful_and_strided_scalar_uniforms() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    // Bug #2: parameterized unary with distinct slopes and shapes.
    let x_vals = [-3.0_f32, -1.0, 0.5, 2.0, -4.0, 1.0, 3.0, -0.25];
    let x = device.upload(&x_vals).expect("upload x");
    let slopes = [0.01_f32, 0.2, 0.5, 0.75, 0.1, 0.9];
    let shapes: [[usize; 2]; 6] = [[2, 4], [4, 2], [1, 8], [8, 1], [2, 4], [4, 2]];
    let layouts: Vec<Layout<2>> = shapes
        .iter()
        .map(|&s| Layout::c_contiguous(s).expect("layout"))
        .collect();
    let mut exp_param = Vec::new();
    let mut got_param_bufs = Vec::new();
    for (&slope, layout) in slopes.iter().zip(&layouts) {
        let out = device.alloc_zeroed::<f32>(8).expect("out");
        WgpuParameterizedUnaryOps
            .parameterized_unary_into::<LeakyReluOp, 2>(
                &device,
                StridedView::new(&x, layout),
                [slope, 0.0],
                StridedView::new(&out, layout),
            )
            .expect("unbatched parameterized unary");
        exp_param.push(device.download_owned(&out).expect("dl exp param"));
        got_param_bufs.push(device.alloc_zeroed::<f32>(8).expect("got param"));
    }
    device
        .with_batch(|dev| {
            for (i, (&slope, layout)) in slopes.iter().zip(&layouts).enumerate() {
                WgpuParameterizedUnaryOps.parameterized_unary_into::<LeakyReluOp, 2>(
                    dev,
                    StridedView::new(&x, layout),
                    [slope, 0.0],
                    StridedView::new(&got_param_bufs[i], layout),
                )?;
            }
            Ok(())
        })
        .expect("with_batch parameterized unary");
    for (i, buf) in got_param_bufs.iter().enumerate() {
        assert_eq!(
            device.download_owned(buf).expect("dl got param"),
            exp_param[i],
            "parameterized unary {i}"
        );
    }

    // Bug #3: stateful_update with distinct learning rates/momenta (SGD 1-state + Adam 2-state).
    let l1 = Layout::c_contiguous([4]).expect("l1");
    let init_p = [1.0_f32, 2.0, 3.0, 4.0];
    let init_g = [0.5_f32, -1.0, 2.0, 0.25];
    let init_s = [0.1_f32, 0.2, -0.3, 0.4];
    let sgd_lrs = [0.05_f32, 0.1, 0.25, 0.5];
    let sgd_moms = [0.0_f32, 0.5, 0.9, 0.2];
    let mut exp_sgd = Vec::new();
    let mut sgd_bufs = Vec::new();
    let grad = device.upload(&init_g).expect("grad");
    for (&lr, &mom) in sgd_lrs.iter().zip(&sgd_moms) {
        let p = device.upload(&init_p).expect("p");
        let s = device.upload(&init_s).expect("s");
        let states = [StridedView::new(&s, &l1)];
        WgpuStatefulUpdateOps
            .stateful_update::<Sgd, f32, 1>(
                &device,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&p, &l1),
                    gradient: StridedView::new(&grad, &l1),
                    states: &states,
                },
                SgdParameters::new(lr, mom).expect("sgd params"),
            )
            .expect("unbatched sgd");
        exp_sgd.push((
            device.download_owned(&p).expect("dl sgd p"),
            device.download_owned(&s).expect("dl sgd s"),
        ));
        sgd_bufs.push((
            device.upload(&init_p).expect("p"),
            device.upload(&init_s).expect("s"),
        ));
    }
    let adam_lrs = [0.01_f32, 0.05, 0.1, 0.2];
    let mut exp_adam = Vec::new();
    let mut adam_bufs = Vec::new();
    for (step, &lr) in adam_lrs.iter().enumerate() {
        let p = device.upload(&init_p).expect("p");
        let m = device.upload(&init_s).expect("m");
        let v = device.upload(&[0.5_f32, 0.25, 1.0, 2.0]).expect("v");
        let states = [StridedView::new(&m, &l1), StridedView::new(&v, &l1)];
        WgpuStatefulUpdateOps
            .stateful_update::<Adam, f32, 1>(
                &device,
                StatefulUpdateOperands {
                    parameter: StridedView::new(&p, &l1),
                    gradient: StridedView::new(&grad, &l1),
                    states: &states,
                },
                AdamParameters::new(lr, 0.9, 0.999, 1e-8, step + 1).expect("adam params"),
            )
            .expect("unbatched adam");
        exp_adam.push((
            device.download_owned(&p).expect("dl adam p"),
            device.download_owned(&m).expect("dl adam m"),
            device.download_owned(&v).expect("dl adam v"),
        ));
        adam_bufs.push((
            device.upload(&init_p).expect("p"),
            device.upload(&init_s).expect("m"),
            device.upload(&[0.5_f32, 0.25, 1.0, 2.0]).expect("v"),
        ));
    }
    device
        .with_batch(|dev| {
            for (i, (&lr, &mom)) in sgd_lrs.iter().zip(&sgd_moms).enumerate() {
                let (ref p, ref s) = sgd_bufs[i];
                let states = [StridedView::new(s, &l1)];
                WgpuStatefulUpdateOps.stateful_update::<Sgd, f32, 1>(
                    dev,
                    StatefulUpdateOperands {
                        parameter: StridedView::new(p, &l1),
                        gradient: StridedView::new(&grad, &l1),
                        states: &states,
                    },
                    SgdParameters::new(lr, mom)?,
                )?;
            }
            for (i, &lr) in adam_lrs.iter().enumerate() {
                let (ref p, ref m, ref v) = adam_bufs[i];
                let states = [StridedView::new(m, &l1), StridedView::new(v, &l1)];
                WgpuStatefulUpdateOps.stateful_update::<Adam, f32, 1>(
                    dev,
                    StatefulUpdateOperands {
                        parameter: StridedView::new(p, &l1),
                        gradient: StridedView::new(&grad, &l1),
                        states: &states,
                    },
                    AdamParameters::new(lr, 0.9, 0.999, 1e-8, i + 1)?,
                )?;
            }
            Ok(())
        })
        .expect("with_batch stateful update");
    for (i, (p, s)) in sgd_bufs.iter().enumerate() {
        assert_eq!(
            (
                device.download_owned(p).expect("dl sgd p"),
                device.download_owned(s).expect("dl sgd s"),
            ),
            exp_sgd[i],
            "sgd {i}"
        );
    }
    for (i, (p, m, v)) in adam_bufs.iter().enumerate() {
        assert_eq!(
            (
                device.download_owned(p).expect("dl adam p"),
                device.download_owned(m).expect("dl adam m"),
                device.download_owned(v).expect("dl adam v"),
            ),
            exp_adam[i],
            "adam {i}"
        );
    }

    // Bug #4: scalar_elementwise_strided_into with distinct scalars and layouts.
    let s_scalars = [1.5_f32, -3.0, 12.25, 0.5, 42.0, -9.75, 7.0, 100.0];
    let mut exp_strided = Vec::new();
    let mut strided_bufs = Vec::new();
    for (i, &sc) in s_scalars.iter().enumerate() {
        let layout = &layouts[i % layouts.len()];
        let out = device.alloc_zeroed::<f32>(8).expect("strided out");
        scalar_elementwise_strided_into::<AddOp, f32, 2>(
            &device,
            StridedOperand { buffer: &x, layout },
            sc,
            StridedOperand {
                buffer: &out,
                layout,
            },
            BlockWidth::DEFAULT,
        )
        .expect("unbatched strided scalar");
        exp_strided.push(device.download_owned(&out).expect("dl strided"));
        strided_bufs.push(device.alloc_zeroed::<f32>(8).expect("strided out"));
    }
    device
        .with_batch(|dev| {
            for (i, &sc) in s_scalars.iter().enumerate() {
                let layout = &layouts[i % layouts.len()];
                scalar_elementwise_strided_into::<AddOp, f32, 2>(
                    dev,
                    StridedOperand { buffer: &x, layout },
                    sc,
                    StridedOperand {
                        buffer: &strided_bufs[i],
                        layout,
                    },
                    BlockWidth::DEFAULT,
                )?;
            }
            Ok(())
        })
        .expect("with_batch strided scalar");
    for (i, buf) in strided_bufs.iter().enumerate() {
        assert_eq!(
            device.download_owned(buf).expect("dl strided"),
            exp_strided[i],
            "strided scalar {i}"
        );
    }
}

/// Regression for Bugs #5 & #6: `PreparedAxisReduction::dispatch` and
/// `PreparedAttentionForward` dispatch dropped before batch flush.
pub(super) fn batch_retains_prepared_reduction_and_attention_uniforms_after_drop() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    // Bug #5: PreparedAxisReduction with distinct shapes and axes, dropped
    // immediately after dispatch inside with_batch.
    let vals = [
        1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let input = device.upload(&vals).expect("upload vals");
    let cases: [([usize; 2], usize, [usize; 2]); 4] = [
        ([3, 4], 1, [3, 1]),
        ([3, 4], 0, [1, 4]),
        ([4, 3], 1, [4, 1]),
        ([2, 6], 0, [1, 6]),
    ];
    let mut exp_red = Vec::new();
    let mut got_red_bufs = Vec::new();
    for &(in_shape, axis, out_shape) in &cases {
        let in_l = Layout::c_contiguous(in_shape).expect("in_l");
        let out_l = Layout::c_contiguous(out_shape).expect("out_l");
        let out_len = out_shape[0] * out_shape[1];
        let out = device.alloc_zeroed::<f32>(out_len).expect("out");
        let prep = prepare_reduce_axis_into::<SumOp, f32>(
            &device,
            StridedOperand {
                buffer: &input,
                layout: &in_l,
            },
            axis,
            StridedOperand {
                buffer: &out,
                layout: &out_l,
            },
            BlockWidth::DEFAULT,
        )
        .expect("prep");
        prep.dispatch(&device).expect("dispatch");
        exp_red.push(device.download_owned(&out).expect("dl red"));
        got_red_bufs.push(device.alloc_zeroed::<f32>(out_len).expect("out"));
    }
    device
        .with_batch(|dev| {
            for (i, &(in_shape, axis, out_shape)) in cases.iter().enumerate() {
                let in_l = Layout::c_contiguous(in_shape).expect("in_l");
                let out_l = Layout::c_contiguous(out_shape).expect("out_l");
                let prep = prepare_reduce_axis_into::<SumOp, f32>(
                    dev,
                    StridedOperand {
                        buffer: &input,
                        layout: &in_l,
                    },
                    axis,
                    StridedOperand {
                        buffer: &got_red_bufs[i],
                        layout: &out_l,
                    },
                    BlockWidth::DEFAULT,
                )?;
                prep.dispatch(dev)?;
                drop(prep);
            }
            Ok(())
        })
        .expect("with_batch prepared axis reduction");
    for (i, buf) in got_red_bufs.iter().enumerate() {
        assert_eq!(
            device.download_owned(buf).expect("dl red"),
            exp_red[i],
            "prepared axis reduction {i}"
        );
    }

    // Bug #6: PreparedAttentionForward dropped inside with_batch, followed by
    // another prepare_attention_forward with a distinct scale/shape before the
    // batch flushes (so the recycled AttentionMeta uniform slot would be
    // overwritten if dispatch_kernels did not retain Arc<PooledBuffer>).
    let q_vals = [1.0_f32, 0.0, 0.0, 1.0, 0.5, -0.5, 1.0, 1.0];
    let k_vals = [1.0_f32, 0.0, 0.0, 1.0, -0.5, 0.5, 0.5, -0.5];
    let v_vals = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let q = device.upload(&q_vals).expect("q");
    let k = device.upload(&k_vals).expect("k");
    let v = device.upload(&v_vals).expect("v");
    let l_qkv = Layout::c_contiguous([2, 2, 2]).expect("qkv");
    let l_w = Layout::c_contiguous([2, 2, 2]).expect("w");

    let exp_out = device.alloc_zeroed::<f32>(8).expect("exp_out");
    let exp_w = device.alloc_zeroed::<f32>(8).expect("exp_w");
    let prep_ref = WgpuAttentionOps
        .prepare_attention_forward(
            &device,
            AttentionForwardOperands {
                query: StridedView::new(&q, &l_qkv),
                key: StridedView::new(&k, &l_qkv),
                value: StridedView::new(&v, &l_qkv),
                mask: AttentionMask::unrestricted(),
                scale: 0.25_f32,
                output: StridedView::new(&exp_out, &l_qkv),
                weights: StridedView::new(&exp_w, &l_w),
            },
        )
        .expect("prep ref");
    WgpuAttentionOps
        .dispatch_attention_forward(&device, &prep_ref)
        .expect("dispatch ref");
    let expected_out = device.download_owned(&exp_out).expect("dl exp_out");
    let expected_w = device.download_owned(&exp_w).expect("dl exp_w");

    let got_out = device.alloc_zeroed::<f32>(8).expect("got_out");
    let got_w = device.alloc_zeroed::<f32>(8).expect("got_w");
    let clobber_out = device.alloc_zeroed::<f32>(8).expect("clobber_out");
    let l_clobber_qkv = Layout::c_contiguous([1, 4, 2]).expect("clobber_qkv");
    let l_clobber_w = Layout::c_contiguous([1, 4, 4]).expect("clobber_w");
    let clobber_w_buf = device.alloc_zeroed::<f32>(16).expect("clobber_w_buf");
    device
        .with_batch(|dev| {
            let prep = WgpuAttentionOps.prepare_attention_forward(
                dev,
                AttentionForwardOperands {
                    query: StridedView::new(&q, &l_qkv),
                    key: StridedView::new(&k, &l_qkv),
                    value: StridedView::new(&v, &l_qkv),
                    mask: AttentionMask::unrestricted(),
                    scale: 0.25_f32,
                    output: StridedView::new(&got_out, &l_qkv),
                    weights: StridedView::new(&got_w, &l_w),
                },
            )?;
            WgpuAttentionOps.dispatch_attention_forward(dev, &prep)?;
            drop(prep);

            // Preparing (without dispatching/flushing) another attention op
            // pulls from the exact same AttentionMeta uniform pool bucket.
            let _clobber_prep = WgpuAttentionOps.prepare_attention_forward(
                dev,
                AttentionForwardOperands {
                    query: StridedView::new(&q, &l_clobber_qkv),
                    key: StridedView::new(&k, &l_clobber_qkv),
                    value: StridedView::new(&v, &l_clobber_qkv),
                    mask: AttentionMask::causal(),
                    scale: 16.0_f32,
                    output: StridedView::new(&clobber_out, &l_clobber_qkv),
                    weights: StridedView::new(&clobber_w_buf, &l_clobber_w),
                },
            )?;
            Ok(())
        })
        .expect("with_batch prepared attention");
    assert_eq!(
        device.download_owned(&got_out).expect("dl got_out"),
        expected_out,
        "attention output"
    );
    assert_eq!(
        device.download_owned(&got_w).expect("dl got_w"),
        expected_w,
        "attention weights"
    );
}
