//! Live contracts for coalesced batch compute passes, size-class slab pooling,
//! `clear_buffer_zero`, odd-length `F16` full reduction, and direct elementwise.

use hephaestus_core::{
    AddOp, CommandStream, ComputeDevice, DeviceBuffer, DeviceFeature, ElementwiseOps, GtOp,
    KernelDevice, MulOp, NegOp, StridedView, SumOp,
};
use hephaestus_wgpu::{StridedOperand, WgpuElementwiseOps, matmul_into, reduction};
use leto::Layout;

/// Dependent `A -> B -> C -> D` read-after-write chain inside a single
/// `with_batch` scope exercising coalesced `ComputePass` barriers interleaved
/// with `clear_buffer_zero` (which must close and reopen the pass cleanly).
pub(super) fn coalesced_batch_raw_chain_and_clear_zero() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    let n = 1024_usize;
    let layout = Layout::c_contiguous([n]).expect("1d layout");
    let a_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 12.0).collect();
    let e_host: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.5).collect();
    let a = device.upload(&a_host).expect("upload a");
    let b = device.alloc_uninitialized::<f32>(n).expect("alloc b");
    let c = device.alloc_uninitialized::<f32>(n).expect("alloc c");
    let d = device.alloc_uninitialized::<f32>(n).expect("alloc d");
    let e = device.upload(&e_host).expect("upload e");
    let cleared = device.upload(&vec![99.0_f32; n]).expect("upload cleared");
    let after_clear = device
        .alloc_uninitialized::<f32>(n)
        .expect("alloc after_clear");

    // Matmul operands: [1, 32] * [32, 32] -> [1, 32]
    let m_lhs_host: Vec<f32> = (0..32).map(|i| (i + 1) as f32 * 0.1).collect();
    let m_rhs_host: Vec<f32> = (0..32 * 32)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let m_lhs = device.upload(&m_lhs_host).expect("upload m_lhs");
    let m_rhs = device.upload(&m_rhs_host).expect("upload m_rhs");
    let m_out = device.alloc_uninitialized::<f32>(32).expect("alloc m_out");
    let m_out2 = device.alloc_uninitialized::<f32>(32).expect("alloc m_out2");
    let ml_lhs = Layout::c_contiguous([1, 32]).expect("lhs layout");
    let ml_rhs = Layout::c_contiguous([32, 32]).expect("rhs layout");
    let ml_out = Layout::c_contiguous([1, 32]).expect("out layout");

    device
        .with_batch(|dev| {
            // A -> B -> C -> D read-after-write chain inside one coalesced ComputePass.
            WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                dev,
                StridedView::new(&a, &layout),
                3.0,
                StridedView::new(&b, &layout),
            )?;
            WgpuElementwiseOps.unary_into::<NegOp, 1>(
                dev,
                StridedView::new(&b, &layout),
                StridedView::new(&c, &layout),
            )?;
            WgpuElementwiseOps.binary_into::<MulOp, 1>(
                dev,
                StridedView::new(&c, &layout),
                StridedView::new(&e, &layout),
                StridedView::new(&d, &layout),
            )?;
            // clear_buffer_zero must close the open compute pass cleanly before encoding clear_buffer.
            dev.clear_buffer_zero(&cleared)?;
            // Subsequent compute dispatch reopens a compute pass and observes the zeros.
            WgpuElementwiseOps.binary_into::<AddOp, 1>(
                dev,
                StridedView::new(&d, &layout),
                StridedView::new(&cleared, &layout),
                StridedView::new(&after_clear, &layout),
            )?;
            // Dependent matmul -> unary chain in the reopened compute pass.
            matmul_into(
                dev,
                StridedOperand {
                    buffer: &m_lhs,
                    layout: &ml_lhs,
                },
                StridedOperand {
                    buffer: &m_rhs,
                    layout: &ml_rhs,
                },
                StridedOperand {
                    buffer: &m_out,
                    layout: &ml_out,
                },
            )?;
            WgpuElementwiseOps.unary_into::<NegOp, 2>(
                dev,
                StridedView::new(&m_out, &ml_out),
                StridedView::new(&m_out2, &ml_out),
            )?;
            Ok(())
        })
        .expect("coalesced batch RAW chain");

    let got_d = device.download_owned(&d).expect("dl d");
    let got_after = device.download_owned(&after_clear).expect("dl after_clear");
    let got_cleared = device.download_owned(&cleared).expect("dl cleared");
    for i in 0..n {
        let expected = -(a_host[i] + 3.0) * e_host[i];
        assert!(
            (got_d[i] - expected).abs() < 1e-4,
            "d[{i}]: {} vs {expected}",
            got_d[i]
        );
        assert!(
            (got_after[i] - expected).abs() < 1e-4,
            "after[{i}]: {} vs {expected}",
            got_after[i]
        );
        assert_eq!(got_cleared[i], 0.0, "cleared[{i}]");
    }

    let got_m2 = device.download_owned(&m_out2).expect("dl m_out2");
    for col in 0..32 {
        let mut expected = 0.0_f32;
        for k in 0..32 {
            expected += m_lhs_host[k] * m_rhs_host[k * 32 + col];
        }
        expected = -expected;
        assert!(
            (got_m2[col] - expected).abs() < 1e-3,
            "m_out2[{col}]: {} vs {expected}",
            got_m2[col]
        );
    }

    // Verify typed_binary_into direct contiguous fast path as well.
    let cmp_out = device.alloc_uninitialized::<f32>(n).expect("alloc cmp_out");
    WgpuElementwiseOps
        .typed_binary_into::<GtOp, 1>(
            &device,
            StridedView::new(&a, &layout),
            StridedView::new(&e, &layout),
            StridedView::new(&cmp_out, &layout),
        )
        .expect("typed_binary_into");
    let got_cmp = device.download_owned(&cmp_out).expect("dl cmp_out");
    for i in 0..n {
        let expected = if a_host[i] > e_host[i] { 1.0 } else { 0.0 };
        assert_eq!(got_cmp[i], expected, "cmp[{i}]");
    }
}

/// Size-class slab pooling preserves exact logical lengths, tracks stats,
/// prevents stale tail byte corruption in odd-length `F16` full reductions,
/// and supports `stream::copy` between mismatched physical slab sizes.
pub(super) fn slab_pool_safety_odd_f16_reduction_and_copy() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    device.drain_storage_pool();
    let before = device.storage_pool_stats();

    // 1. Allocate a 40-element f32 slab (160B class), fill with huge poison values, recycle.
    let big = device
        .allocate_uninitialized_slab::<f32>(40)
        .expect("alloc big slab");
    assert_eq!(big.len(), 40);
    assert_eq!(big.raw().size(), 160);
    device
        .write_buffer(&big, &vec![1000.0_f32; 40])
        .expect("poison big");
    device.recycle_storage_buffer(big);
    let mid = device.storage_pool_stats();
    assert_eq!(mid.misses, before.misses + 1);
    assert_eq!(mid.pooled_bytes, 160);
    assert!(mid.peak_bytes >= 160);

    // 2. Reuse that 160B slab for a 33-element f32 request (padded 132B -> 160B class).
    let reused = device
        .allocate_uninitialized_slab::<f32>(33)
        .expect("alloc reused slab");
    assert_eq!(reused.len(), 33);
    assert_eq!(reused.raw().size(), 160);
    let after_hit = device.storage_pool_stats();
    assert_eq!(after_hit.hits, before.hits + 1);
    assert_eq!(after_hit.pooled_bytes, 0);

    // Overwrite only the 33 logical elements with 1.0; tail 7 f32 slots still hold 1000.0!
    device
        .write_buffer(&reused, &vec![1.0_f32; 33])
        .expect("write logical 33");
    let sum_buf = reduction::<SumOp, f32>(&device, &reused).expect("reduce f32 slab");
    let sum_val = device.download_owned(&sum_buf).expect("dl f32 sum");
    assert_eq!(
        sum_val,
        vec![33.0_f32],
        "oversized f32 slab tail must not leak into reduction"
    );

    // 3. stream::copy between exact-sized buffer (132B physical) and oversized slab (160B physical).
    let exact = device.alloc_zeroed::<f32>(33).expect("alloc exact 33");
    assert_eq!(exact.raw().size(), 132);
    let mut stream = device.stream().expect("stream");
    stream.copy(&reused, &exact).expect("copy slab -> exact");
    stream.submit().expect("submit slab -> exact");
    assert_eq!(
        device.download_owned(&exact).expect("dl exact"),
        vec![1.0_f32; 33]
    );

    let exact_src = device.upload(&vec![2.5_f32; 33]).expect("upload exact_src");
    let mut stream2 = device.stream().expect("stream2");
    stream2
        .copy(&exact_src, &reused)
        .expect("copy exact -> slab");
    stream2.submit().expect("submit exact -> slab");
    assert_eq!(
        device.download_owned(&reused).expect("dl reused"),
        vec![2.5_f32; 33]
    );

    // 4. Odd-length F16 full reduction on a poisoned recycled slab (160B class).
    if device.supports_device_feature(DeviceFeature::ShaderF16) {
        let f16_buf = device
            .allocate_uninitialized_slab::<eunomia::F16>(65)
            .expect("alloc odd f16 slab");
        // 65 * 2 = 130B -> padded 132B -> 160B class (same recycled slab full of 1000.0 f32!)
        assert_eq!(f16_buf.len(), 65);
        assert_eq!(f16_buf.raw().size(), 160);
        let f16_vals = vec![eunomia::F16::from_f32(1.0); 65];
        device
            .write_buffer(&f16_buf, &f16_vals)
            .expect("write 65 f16");
        let f16_sum_buf =
            reduction::<SumOp, eunomia::F16>(&device, &f16_buf).expect("reduce odd f16 slab");
        let f16_sum = device.download_owned(&f16_sum_buf).expect("dl f16 sum");
        assert_eq!(
            f16_sum[0].to_f32(),
            65.0_f32,
            "odd-length F16 reduction must not include stale tail bytes"
        );
        device.recycle_storage_buffer(f16_buf);
    }

    device.recycle_storage_buffer(reused);
    assert!(device.storage_pool_stats().pooled_bytes >= 160);
    device.drain_storage_pool();
    assert_eq!(device.storage_pool_stats().pooled_bytes, 0);
}

/// Direct `WgpuElementwiseOps` rejects foreign-device buffers without error scopes,
/// double-recycling a cloned slab handle never hands out aliasing allocations,
/// and batching past `BATCH_AUTO_FLUSH_OPS` (2048 -> 2049) rolls over cleanly.
pub(super) fn direct_elementwise_owner_double_recycle_and_2049_batch() {
    let Some(device) = super::device_or_skip() else {
        return;
    };
    let foreign = hephaestus_wgpu::WgpuDevice::try_default("hephaestus-foreign-owner-test")
        .expect("acquire foreign device");

    let n = 16_usize;
    let layout = Layout::c_contiguous([n]).expect("1d");
    let local_a = device.upload(&vec![1.0_f32; n]).expect("local_a");
    let local_b = device.upload(&vec![2.0_f32; n]).expect("local_b");
    let local_out = device.alloc_uninitialized::<f32>(n).expect("local_out");
    let foreign_a = foreign.upload(&vec![3.0_f32; n]).expect("foreign_a");

    assert!(matches!(
        WgpuElementwiseOps.unary_into::<NegOp, 1>(
            &device,
            StridedView::new(&foreign_a, &layout),
            StridedView::new(&local_out, &layout),
        ),
        Err(hephaestus_core::HephaestusError::DispatchFailed { .. })
    ));
    assert!(matches!(
        WgpuElementwiseOps.binary_into::<AddOp, 1>(
            &device,
            StridedView::new(&local_a, &layout),
            StridedView::new(&foreign_a, &layout),
            StridedView::new(&local_out, &layout),
        ),
        Err(hephaestus_core::HephaestusError::DispatchFailed { .. })
    ));
    assert!(matches!(
        WgpuElementwiseOps.scalar_into::<AddOp, 1>(
            &device,
            StridedView::new(&foreign_a, &layout),
            5.0,
            StridedView::new(&local_out, &layout),
        ),
        Err(hephaestus_core::HephaestusError::DispatchFailed { .. })
    ));
    assert!(matches!(
        WgpuElementwiseOps.typed_binary_into::<GtOp, 1>(
            &device,
            StridedView::new(&foreign_a, &layout),
            StridedView::new(&local_b, &layout),
            StridedView::new(&local_out, &layout),
        ),
        Err(hephaestus_core::HephaestusError::DispatchFailed { .. })
    ));

    // Double-recycle regression test.
    device.drain_storage_pool();
    let s1 = device
        .allocate_uninitialized_slab::<f32>(16)
        .expect("alloc s1");
    let s1_clone = s1.clone();
    device.recycle_storage_buffer(s1_clone);
    device.recycle_storage_buffer(s1);
    assert_eq!(
        device.storage_pool_stats().pooled_bytes,
        64,
        "double-recycle must ignore duplicate handle"
    );
    let r1 = device
        .allocate_uninitialized_slab::<f32>(16)
        .expect("alloc r1");
    let r2 = device
        .allocate_uninitialized_slab::<f32>(16)
        .expect("alloc r2");
    assert_ne!(
        r1.raw(),
        r2.raw(),
        "pool must never hand out aliasing handles"
    );
    device.recycle_storage_buffer(r1);
    device.recycle_storage_buffer(r2);
    device.drain_storage_pool();

    // BATCH_AUTO_FLUSH_OPS rollover (2048 -> 2049 ops) inside one `with_batch`.
    let dst_a = device.alloc_uninitialized::<f32>(n).expect("dst_a");
    let dst_b = device.alloc_uninitialized::<f32>(n).expect("dst_b");
    let mut current_in = local_a;
    device
        .with_batch(|dev| {
            for step in 0..2049_usize {
                let target = if step % 2 == 0 { &dst_a } else { &dst_b };
                WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                    dev,
                    StridedView::new(&current_in, &layout),
                    1.0,
                    StridedView::new(target, &layout),
                )?;
                current_in = target.clone();
            }
            Ok(())
        })
        .expect("2049-op batch rollover");
    let got = device.download_owned(&current_in).expect("dl 2049");
    assert_eq!(got, vec![2050.0_f32; n]);
}
