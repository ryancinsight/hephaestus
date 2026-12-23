//! Deferred command-encoder batching regression contracts.

use hephaestus_core::{AddOp, BlockWidth, CatOps, ComputeDevice, StridedView};
use hephaestus_wgpu::{StridedOperand, WgpuCatOps, matmul_into, scalar_elementwise_into};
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
