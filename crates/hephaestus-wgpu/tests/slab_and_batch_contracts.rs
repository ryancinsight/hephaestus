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
        .write_buffer(&big, &[1000.0_f32; 40])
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
        .write_buffer(&reused, &[1.0_f32; 33])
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

    let exact_src = device.upload(&[2.5_f32; 33]).expect("upload exact_src");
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

/// Multi-op batched sequence (matmul, rms_norm, rope, swiglu, elementwise,
/// flash_decode, arg_reduce, cat, embedding gather) with distinct uniforms
/// produces exact parity against unbatched execution.
pub(super) fn batch_uniform_arena_multi_op_parity_vs_unbatched() {
    use hephaestus_core::{
        ArgReduceOps, CatOps, EmbeddingOps, FlashAttentionDecodeOps, FlashDecodeConfig, RmsNormOps,
        RotaryEmbeddingOps, SwiGluOps,
    };
    use hephaestus_wgpu::{
        WgpuArgReduceOps, WgpuCatOps, WgpuEmbeddingOps, WgpuFlashAttentionDecodeOps,
        WgpuRmsNormOps, WgpuRotaryEmbeddingOps, WgpuSwiGluOps,
    };

    let Some(device) = super::device_or_skip() else {
        return;
    };

    let mm_lhs_h: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let mm_rhs_h: Vec<f32> = (0..16 * 16)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
        .collect();
    let mm_lhs = device.upload(&mm_lhs_h).expect("mm_lhs");
    let mm_rhs = device.upload(&mm_rhs_h).expect("mm_rhs");
    let ml_lhs = Layout::c_contiguous([1, 16]).expect("ml_lhs");
    let ml_rhs = Layout::c_contiguous([16, 16]).expect("ml_rhs");
    let ml_out = Layout::c_contiguous([1, 16]).expect("ml_out");

    let rn_x_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.125 - 1.5).collect();
    let rn_w_h: Vec<f32> = (0..16).map(|i| 0.5 + (i as f32) * 0.05).collect();
    let rn_x = device.upload(&rn_x_h).expect("rn_x");
    let rn_w = device.upload(&rn_w_h).expect("rn_w");

    let rope_x_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let rope_cos_h: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.1).cos()).collect();
    let rope_sin_h: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.1).sin()).collect();
    let rope_x = device.upload(&rope_x_h).expect("rope_x");
    let rope_cos = device.upload(&rope_cos_h).expect("rope_cos");
    let rope_sin = device.upload(&rope_sin_h).expect("rope_sin");

    let gate_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.05 - 0.8).collect();
    let up_h: Vec<f32> = (0..32).map(|i| 1.0 - (i as f32) * 0.04).collect();
    let gate = device.upload(&gate_h).expect("gate");
    let up = device.upload(&up_h).expect("up");

    let ew_a_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25).collect();
    let ew_b_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let ew_a = device.upload(&ew_a_h).expect("ew_a");
    let ew_b = device.upload(&ew_b_h).expect("ew_b");
    let ew_layout = Layout::c_contiguous([32]).expect("ew_layout");

    // Flash decode: batch=1, n_q=2, n_kv=1, d_head=16, seq_len=16
    let q_h: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let k_h: Vec<f32> = (0..16 * 16)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.08)
        .collect();
    let v_h: Vec<f32> = (0..16 * 16)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.12)
        .collect();
    let q_buf = device.upload(&q_h).expect("q");
    let k_buf = device.upload(&k_h).expect("k");
    let v_buf = device.upload(&v_h).expect("v");

    let arg_h: Vec<f32> = (0..64)
        .map(|i| ((i * 17) % 64) as f32 * 0.1 - 3.0)
        .collect();
    let arg_buf = device.upload(&arg_h).expect("arg");
    let arg_in_layout = Layout::c_contiguous([2, 32]).expect("arg_in_layout");
    let arg_out_layout = Layout::c_contiguous([2, 1]).expect("arg_out_layout");

    let cat_a = device.upload(&[1.0_f32, 2.0, 3.0]).expect("cat_a");
    let cat_b = device.upload(&[4.0_f32, 5.0]).expect("cat_b");
    let cat_a_l = Layout::c_contiguous([3]).expect("cat_a_l");
    let cat_b_l = Layout::c_contiguous([2]).expect("cat_b_l");
    let cat_out_l = Layout::c_contiguous([5]).expect("cat_out_l");

    let emb_tbl_h: Vec<f32> = (0..8 * 4).map(|i| i as f32 * 0.5).collect();
    let emb_tbl = device.upload(&emb_tbl_h).expect("emb_tbl");
    let emb_idx = device.upload(&[3_u32, 0, 7, 2]).expect("emb_idx");

    let run_seq = |batched: bool| {
        let mm_out = device.alloc_uninitialized::<f32>(16).expect("mm_out");
        let rn_out1 = device.alloc_uninitialized::<f32>(32).expect("rn_out1");
        let rn_out2 = device.alloc_uninitialized::<f32>(16).expect("rn_out2");
        let rope_out1 = device.alloc_uninitialized::<f32>(32).expect("rope_out1");
        let rope_out2 = device.alloc_uninitialized::<f32>(32).expect("rope_out2");
        let swiglu_out = device.alloc_uninitialized::<f32>(32).expect("swiglu_out");
        let ew_u = device.alloc_uninitialized::<f32>(32).expect("ew_u");
        let ew_bin = device.alloc_uninitialized::<f32>(32).expect("ew_bin");
        let ew_s1 = device.alloc_uninitialized::<f32>(32).expect("ew_s1");
        let ew_s2 = device.alloc_uninitialized::<f32>(32).expect("ew_s2");
        let fd_out1 = device.alloc_uninitialized::<f32>(32).expect("fd_out1");
        let fd_out2 = device.alloc_uninitialized::<f32>(32).expect("fd_out2");
        let arg_out = device.alloc_uninitialized::<u32>(2).expect("arg_out");
        let cat_out = device.alloc_uninitialized::<f32>(5).expect("cat_out");
        let emb_out = device.alloc_uninitialized::<f32>(16).expect("emb_out");

        let body = |dev: &hephaestus_wgpu::WgpuDevice| -> hephaestus_core::Result<()> {
            matmul_into(
                dev,
                StridedOperand {
                    buffer: &mm_lhs,
                    layout: &ml_lhs,
                },
                StridedOperand {
                    buffer: &mm_rhs,
                    layout: &ml_rhs,
                },
                StridedOperand {
                    buffer: &mm_out,
                    layout: &ml_out,
                },
            )?;
            WgpuRmsNormOps.rms_norm_into(dev, &rn_x, &rn_w, &rn_out1, 2, 16, 1e-5)?;
            WgpuRmsNormOps.rms_norm_offset_into(dev, &rn_x, 16, &rn_w, &rn_out2, 1, 16, 1e-3)?;
            WgpuRotaryEmbeddingOps.rope_into(
                dev, &rope_x, &rope_cos, &rope_sin, &rope_out1, 1, 2, 2, 8, 0,
            )?;
            WgpuRotaryEmbeddingOps.rope_into(
                dev, &rope_x, &rope_cos, &rope_sin, &rope_out2, 1, 2, 2, 8, 2,
            )?;
            WgpuSwiGluOps.swiglu_into(dev, &gate, &up, &swiglu_out, 32)?;
            WgpuElementwiseOps.unary_into::<NegOp, 1>(
                dev,
                StridedView::new(&ew_a, &ew_layout),
                StridedView::new(&ew_u, &ew_layout),
            )?;
            WgpuElementwiseOps.binary_into::<AddOp, 1>(
                dev,
                StridedView::new(&ew_u, &ew_layout),
                StridedView::new(&ew_b, &ew_layout),
                StridedView::new(&ew_bin, &ew_layout),
            )?;
            WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                dev,
                StridedView::new(&ew_bin, &ew_layout),
                3.25,
                StridedView::new(&ew_s1, &ew_layout),
            )?;
            WgpuElementwiseOps.scalar_into::<MulOp, 1>(
                dev,
                StridedView::new(&ew_s1, &ew_layout),
                -2.0,
                StridedView::new(&ew_s2, &ew_layout),
            )?;
            let fd_cfg1 = FlashDecodeConfig {
                batch: 1,
                n_q: 2,
                n_kv: 1,
                d_head: 16,
                kv_stride: 16,
                kv_len: 16,
                scale: 0.25,
                num_sink_tokens: 0,
                window_size: None,
            };
            let fd_cfg2 = FlashDecodeConfig {
                scale: 0.5,
                kv_len: 12,
                ..fd_cfg1
            };
            WgpuFlashAttentionDecodeOps
                .flash_decode_into(dev, &q_buf, &k_buf, &v_buf, &fd_out1, fd_cfg1)?;
            WgpuFlashAttentionDecodeOps
                .flash_decode_into(dev, &q_buf, &k_buf, &v_buf, &fd_out2, fd_cfg2)?;
            WgpuArgReduceOps.argmax_axis_into(
                dev,
                StridedView::new(&arg_buf, &arg_in_layout),
                1,
                StridedView::new(&arg_out, &arg_out_layout),
            )?;
            WgpuCatOps.cat_into(
                dev,
                &[
                    StridedView::new(&cat_a, &cat_a_l),
                    StridedView::new(&cat_b, &cat_b_l),
                ],
                0,
                StridedView::new(&cat_out, &cat_out_l),
            )?;
            WgpuEmbeddingOps.gather_into_unchecked(dev, &emb_tbl, 8, 4, &emb_idx, &emb_out)?;
            Ok(())
        };

        if batched {
            device.with_batch(body).expect("batched multi-op");
        } else {
            body(&device).expect("unbatched multi-op");
        }

        (
            device.download_owned(&mm_out).expect("dl mm"),
            device.download_owned(&rn_out1).expect("dl rn1"),
            device.download_owned(&rn_out2).expect("dl rn2"),
            device.download_owned(&rope_out1).expect("dl rope1"),
            device.download_owned(&rope_out2).expect("dl rope2"),
            device.download_owned(&swiglu_out).expect("dl swiglu"),
            device.download_owned(&ew_s2).expect("dl ew"),
            device.download_owned(&fd_out1).expect("dl fd1"),
            device.download_owned(&fd_out2).expect("dl fd2"),
            device.download_owned(&arg_out).expect("dl arg"),
            device.download_owned(&cat_out).expect("dl cat"),
            device.download_owned(&emb_out).expect("dl emb"),
        )
    };

    let unbatched = run_seq(false);
    let batched = run_seq(true);
    assert_eq!(batched.0, unbatched.0, "matmul mismatch");
    assert_eq!(batched.1, unbatched.1, "rms_norm mismatch");
    assert_eq!(batched.2, unbatched.2, "rms_norm_offset mismatch");
    assert_eq!(batched.3, unbatched.3, "rope(0) mismatch");
    assert_eq!(batched.4, unbatched.4, "rope(2) mismatch");
    assert_eq!(batched.5, unbatched.5, "swiglu mismatch");
    assert_eq!(batched.6, unbatched.6, "elementwise chain mismatch");
    assert_eq!(batched.7, unbatched.7, "flash_decode(1) mismatch");
    assert_eq!(batched.8, unbatched.8, "flash_decode(2) mismatch");
    assert_eq!(batched.9, unbatched.9, "argmax mismatch");
    assert_eq!(batched.10, unbatched.10, "cat mismatch");
    assert_eq!(batched.11, unbatched.11, "embedding gather mismatch");
}

/// Staging > 512 KiB of distinct uniforms inside a single `with_batch`
/// (2,100 strided `scalar_into` ops = 2 × 256 B × 2,100 > 1 MiB) auto-flushes
/// cleanly across multiple arena boundaries and `BATCH_AUTO_FLUSH_OPS` with
/// zero corruption or split uniform pairs.
pub(super) fn batch_uniform_arena_overflow_auto_flushes_without_corruption() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    let ops = 2100_usize;
    let base_val = 10.0_f32;
    let input = device.upload(&[base_val]).expect("upload base");
    let out = device.alloc_zeroed::<f32>(ops).expect("alloc out");
    let in_layout = Layout::try_new([1], [1], 0).expect("in layout");

    device
        .with_batch(|dev| {
            for step in 0..ops {
                // Non-zero output offset forces the strided scalar path, which
                // stages `(StridedMeta, scalar)` as a pair (two aligned slots).
                let out_layout = Layout::try_new([1], [1], step).expect("out layout");
                let scalar = (step as f32) * 0.25 + 1.0;
                WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                    dev,
                    StridedView::new(&input, &in_layout),
                    scalar,
                    StridedView::new(&out, &out_layout),
                )?;
            }
            Ok(())
        })
        .expect("arena overflow batch");

    let got = device.download_owned(&out).expect("dl overflow out");
    assert_eq!(got.len(), ops);
    for (step, &val) in got.iter().enumerate() {
        let expected = base_val + (step as f32) * 0.25 + 1.0;
        assert_eq!(val, expected, "arena overflow mismatch at step {step}");
    }
}

/// Consecutive `with_batch` scopes reusing pooled arena buffers never clobber
/// each other's uniform values across queue submissions.
pub(super) fn batch_uniform_arena_consecutive_batches_no_clobbering() {
    let Some(device) = super::device_or_skip() else {
        return;
    };

    let n = 64_usize;
    let layout = Layout::c_contiguous([n]).expect("layout");
    let base = device
        .upload(&(0..n).map(|i| i as f32).collect::<Vec<_>>())
        .expect("upload base");
    let mut outputs = Vec::with_capacity(16);

    for batch_idx in 0..16_usize {
        let mid = device.alloc_uninitialized::<f32>(n).expect("alloc mid");
        let out = device.alloc_uninitialized::<f32>(n).expect("alloc out");
        let add_val = (batch_idx + 1) as f32 * 10.0;
        let mul_val = (batch_idx + 1) as f32 * 0.5;
        device
            .with_batch(|dev| {
                WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                    dev,
                    StridedView::new(&base, &layout),
                    add_val,
                    StridedView::new(&mid, &layout),
                )?;
                WgpuElementwiseOps.scalar_into::<MulOp, 1>(
                    dev,
                    StridedView::new(&mid, &layout),
                    mul_val,
                    StridedView::new(&out, &layout),
                )?;
                Ok(())
            })
            .expect("consecutive batch");
        outputs.push((out, add_val, mul_val));
    }

    for (batch_idx, (out, add_val, mul_val)) in outputs.iter().enumerate() {
        let got = device.download_owned(out).expect("dl consecutive out");
        for (i, &val) in got.iter().enumerate() {
            let expected = (i as f32 + add_val) * mul_val;
            assert_eq!(val, expected, "batch {batch_idx} elem {i}");
        }
    }
}

/// Dynamic-offset `BindGroupCache` hits on repeated batched dispatches with
/// varying uniform metadata, isolates `ContigMeta` vs `StridedMeta` sizes,
/// bypasses caching for unbatched `Pooled` uniforms, clears on pool drains,
/// and avoids `PipelineKey` collisions with `PreparedElementwise`.
pub(super) fn bind_group_cache_hits_invalidation_and_prepared_isolation() {
    use hephaestus_core::{RmsNormOps, RotaryEmbeddingOps, SwiGluOps};
    use hephaestus_wgpu::{WgpuRmsNormOps, WgpuRotaryEmbeddingOps, WgpuSwiGluOps};

    let Some(device) = super::device_or_skip() else {
        return;
    };

    device.clear_transient_pools();
    device.drain_storage_pool();
    assert_eq!(device.bind_group_cache_stats().entries, 0);

    let n = 64_usize;
    let layout_1d = Layout::c_contiguous([n]).expect("1d");
    let mm_lhs_l = Layout::c_contiguous([1, 16]).expect("mm lhs");
    let mm_rhs_l = Layout::c_contiguous([16, 16]).expect("mm rhs");
    let mm_out_l = Layout::c_contiguous([1, 16]).expect("mm out");
    let mm_lhs_l2 = Layout::c_contiguous([2, 16]).expect("mm lhs2");
    let mm_out_l2 = Layout::c_contiguous([2, 16]).expect("mm out2");

    let mm_lhs_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let mm_rhs_h: Vec<f32> = (0..256).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let mm_lhs = device.upload(&mm_lhs_h).expect("mm_lhs");
    let mm_rhs = device.upload(&mm_rhs_h).expect("mm_rhs");
    let mm_out = device.alloc_uninitialized::<f32>(32).expect("mm_out");

    let rn_x_h: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 - 1.2).collect();
    let rn_w_h: Vec<f32> = (0..16).map(|i| 0.5 + (i as f32) * 0.03).collect();
    let rn_x = device.upload(&rn_x_h).expect("rn_x");
    let rn_w = device.upload(&rn_w_h).expect("rn_w");
    let rn_out = device.alloc_uninitialized::<f32>(64).expect("rn_out");

    let rope_x_h: Vec<f32> = (0..32).map(|i| (i as f32) * 0.07 - 2.0).collect();
    let rope_cos_h: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).cos()).collect();
    let rope_sin_h: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).sin()).collect();
    let rope_x = device.upload(&rope_x_h).expect("rope_x");
    let rope_cos = device.upload(&rope_cos_h).expect("rope_cos");
    let rope_sin = device.upload(&rope_sin_h).expect("rope_sin");
    let rope_out = device.alloc_uninitialized::<f32>(32).expect("rope_out");

    let gate = device
        .upload(&(0..n).map(|i| (i as f32) * 0.03 - 0.9).collect::<Vec<_>>())
        .expect("gate");
    let up = device
        .upload(&(0..n).map(|i| 1.0 - (i as f32) * 0.02).collect::<Vec<_>>())
        .expect("up");
    let sg_out = device.alloc_uninitialized::<f32>(n).expect("sg_out");

    let ew_a_h: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let ew_b_h: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let ew_a = device.upload(&ew_a_h).expect("ew_a");
    let ew_b = device.upload(&ew_b_h).expect("ew_b");
    let ew_u = device.alloc_uninitialized::<f32>(n).expect("ew_u");
    let ew_bin = device.alloc_uninitialized::<f32>(n).expect("ew_bin");
    let ew_s = device.alloc_uninitialized::<f32>(n).expect("ew_s");
    let ew_strided = device.alloc_uninitialized::<f32>(n).expect("ew_strided");
    let strided_in_l = Layout::try_new([32], [1], 8).expect("strided in");
    let strided_out_l = Layout::try_new([32], [1], 4).expect("strided out");

    // 1. Unbatched dispatches (UniformBinding::Pooled) must succeed and must NOT
    // populate or hit BindGroupCache.
    let before_unbatched = device.bind_group_cache_stats();
    matmul_into(
        &device,
        StridedOperand {
            buffer: &mm_lhs,
            layout: &mm_lhs_l,
        },
        StridedOperand {
            buffer: &mm_rhs,
            layout: &mm_rhs_l,
        },
        StridedOperand {
            buffer: &mm_out,
            layout: &mm_out_l,
        },
    )
    .expect("unbatched matmul");
    WgpuRmsNormOps
        .rms_norm_into(&device, &rn_x, &rn_w, &rn_out, 4, 16, 1e-5)
        .expect("unbatched rms");
    WgpuRotaryEmbeddingOps
        .rope_into(
            &device, &rope_x, &rope_cos, &rope_sin, &rope_out, 1, 2, 2, 8, 1,
        )
        .expect("unbatched rope");
    WgpuSwiGluOps
        .swiglu_into(&device, &gate, &up, &sg_out, n)
        .expect("unbatched swiglu");
    WgpuElementwiseOps
        .scalar_into::<AddOp, 1>(
            &device,
            StridedView::new(&ew_a, &strided_in_l),
            7.0,
            StridedView::new(&ew_strided, &strided_out_l),
        )
        .expect("unbatched strided scalar");
    let after_unbatched = device.bind_group_cache_stats();
    assert_eq!(after_unbatched.entries, before_unbatched.entries);
    assert_eq!(after_unbatched.hits, before_unbatched.hits);
    assert_eq!(after_unbatched.misses, before_unbatched.misses);

    // 2. Repeated batched dispatches reusing the same buffers with varying
    // uniform metadata must record cache hits and produce exact results.
    let mut snap_mm1 = Vec::new();
    let mut snap_mm2 = Vec::new();
    let mut snap_rn1 = Vec::new();
    let mut snap_rn2 = Vec::new();
    let mut snap_rope1 = Vec::new();
    let mut snap_rope2 = Vec::new();
    let mut snap_s1 = Vec::new();
    let mut snap_s2 = Vec::new();

    device
        .with_batch(|dev| {
            // Pass 1 (misses -> inserts into BindGroupCache)
            matmul_into(
                dev,
                StridedOperand {
                    buffer: &mm_lhs,
                    layout: &mm_lhs_l,
                },
                StridedOperand {
                    buffer: &mm_rhs,
                    layout: &mm_rhs_l,
                },
                StridedOperand {
                    buffer: &mm_out,
                    layout: &mm_out_l,
                },
            )?;
            WgpuRmsNormOps.rms_norm_into(dev, &rn_x, &rn_w, &rn_out, 4, 16, 1e-5)?;
            WgpuRotaryEmbeddingOps
                .rope_into(dev, &rope_x, &rope_cos, &rope_sin, &rope_out, 1, 2, 2, 8, 0)?;
            WgpuSwiGluOps.swiglu_into(dev, &gate, &up, &sg_out, n)?;
            WgpuElementwiseOps.unary_into::<NegOp, 1>(
                dev,
                StridedView::new(&ew_a, &layout_1d),
                StridedView::new(&ew_u, &layout_1d),
            )?;
            WgpuElementwiseOps.binary_into::<AddOp, 1>(
                dev,
                StridedView::new(&ew_a, &layout_1d),
                StridedView::new(&ew_b, &layout_1d),
                StridedView::new(&ew_bin, &layout_1d),
            )?;
            WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                dev,
                StridedView::new(&ew_a, &layout_1d),
                2.5,
                StridedView::new(&ew_s, &layout_1d),
            )?;
            // Strided variant on the same buffers (144B StridedMeta vs 16B ContigMeta)
            WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                dev,
                StridedView::new(&ew_a, &strided_in_l),
                9.5,
                StridedView::new(&ew_strided, &strided_out_l),
            )?;
            Ok(())
        })
        .expect("cache warmup batch");

    let after_warmup = device.bind_group_cache_stats();
    assert!(
        after_warmup.entries >= 8,
        "expected >= 8 cached bind groups, got {after_warmup:?}"
    );
    assert!(after_warmup.misses > before_unbatched.misses);

    // Repeat with different uniform metadata inside a fresh batch (same arena buffer).
    let run_variant = |second: bool| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        device
            .with_batch(|dev| {
                if second {
                    matmul_into(
                        dev,
                        StridedOperand {
                            buffer: &mm_lhs,
                            layout: &mm_lhs_l2,
                        },
                        StridedOperand {
                            buffer: &mm_rhs,
                            layout: &mm_rhs_l,
                        },
                        StridedOperand {
                            buffer: &mm_out,
                            layout: &mm_out_l2,
                        },
                    )?;
                    WgpuRmsNormOps.rms_norm_into(dev, &rn_x, &rn_w, &rn_out, 4, 16, 1e-2)?;
                    WgpuRotaryEmbeddingOps
                        .rope_into(dev, &rope_x, &rope_cos, &rope_sin, &rope_out, 1, 2, 2, 8, 3)?;
                    WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                        dev,
                        StridedView::new(&ew_a, &layout_1d),
                        100.0,
                        StridedView::new(&ew_s, &layout_1d),
                    )?;
                } else {
                    matmul_into(
                        dev,
                        StridedOperand {
                            buffer: &mm_lhs,
                            layout: &mm_lhs_l,
                        },
                        StridedOperand {
                            buffer: &mm_rhs,
                            layout: &mm_rhs_l,
                        },
                        StridedOperand {
                            buffer: &mm_out,
                            layout: &mm_out_l,
                        },
                    )?;
                    WgpuRmsNormOps.rms_norm_into(dev, &rn_x, &rn_w, &rn_out, 4, 16, 1e-5)?;
                    WgpuRotaryEmbeddingOps
                        .rope_into(dev, &rope_x, &rope_cos, &rope_sin, &rope_out, 1, 2, 2, 8, 0)?;
                    WgpuElementwiseOps.scalar_into::<AddOp, 1>(
                        dev,
                        StridedView::new(&ew_a, &layout_1d),
                        2.5,
                        StridedView::new(&ew_s, &layout_1d),
                    )?;
                }
                Ok(())
            })
            .expect("variant batch");
        (
            device.download_owned(&mm_out).expect("dl mm"),
            device.download_owned(&rn_out).expect("dl rn"),
            device.download_owned(&rope_out).expect("dl rope"),
            device.download_owned(&ew_s).expect("dl ew_s"),
        )
    };

    let (m1, r1, p1, s1) = run_variant(false);
    snap_mm1.extend_from_slice(&m1[..16]);
    snap_rn1.extend_from_slice(&r1[..32]);
    snap_rope1.extend_from_slice(&p1[..32]);
    snap_s1.extend_from_slice(&s1);

    let (m2, r2, p2, s2) = run_variant(true);
    snap_mm2.extend_from_slice(&m2[..32]);
    snap_rn2.extend_from_slice(&r2);
    snap_rope2.extend_from_slice(&p2[..32]);
    snap_s2.extend_from_slice(&s2);

    let after_hits = device.bind_group_cache_stats();
    assert!(
        after_hits.hits > after_warmup.hits,
        "expected bind group cache hits across recycled arena dispatches: before={after_warmup:?} after={after_hits:?}"
    );

    // Varying dynamic-offset metadata must produce distinct, exact outputs.
    assert_eq!(&snap_mm2[..16], &snap_mm1[..]);
    for col in 0..16 {
        let mut expected = 0.0_f32;
        for k in 0..16 {
            expected += mm_lhs_h[16 + k] * mm_rhs_h[k * 16 + col];
        }
        assert!((snap_mm2[16 + col] - expected).abs() < 1e-4);
    }
    assert_ne!(snap_rn1[..16], snap_rn2[..16], "rms eps must take effect");
    assert_ne!(snap_rope1, snap_rope2, "rope pos_offset must take effect");
    for i in 0..n {
        assert_eq!(snap_s1[i], ew_a_h[i] + 2.5);
        assert_eq!(snap_s2[i], ew_a_h[i] + 100.0);
    }

    // 3. PreparedElementwise must coexist with direct strided dispatches without
    // PipelineKey collision (auto-derived static layout vs explicit dynamic layout).
    let prep_out = device.alloc_uninitialized::<f32>(n).expect("prep_out");
    let prep_u = WgpuElementwiseOps
        .prepare_unary_into::<NegOp, 1>(
            &device,
            StridedView::new(&ew_a, &strided_in_l),
            StridedView::new(&prep_out, &strided_out_l),
        )
        .expect("prepare_unary_into");
    <WgpuElementwiseOps as ElementwiseOps<_, f32>>::dispatch_unary::<1>(
        &WgpuElementwiseOps,
        &device,
        &prep_u,
    )
    .expect("dispatch_unary");
    let got_prep_u = device.download_owned(&prep_out).expect("dl prep_u");
    for i in 0..32 {
        assert_eq!(got_prep_u[4 + i], -ew_a_h[8 + i]);
    }

    let prep_b = WgpuElementwiseOps
        .prepare_binary_into::<AddOp, 1>(
            &device,
            StridedView::new(&ew_a, &strided_in_l),
            StridedView::new(&ew_b, &strided_in_l),
            StridedView::new(&prep_out, &strided_out_l),
        )
        .expect("prepare_binary_into");
    <WgpuElementwiseOps as ElementwiseOps<_, f32>>::dispatch_binary::<1>(
        &WgpuElementwiseOps,
        &device,
        &prep_b,
    )
    .expect("dispatch_binary");
    let got_prep_b = device.download_owned(&prep_out).expect("dl prep_b");
    for i in 0..32 {
        assert_eq!(got_prep_b[4 + i], ew_a_h[8 + i] + ew_b_h[8 + i]);
    }

    let prep_s = WgpuElementwiseOps
        .prepare_scalar_into::<AddOp, 1>(
            &device,
            StridedView::new(&ew_a, &strided_in_l),
            -4.0,
            StridedView::new(&prep_out, &strided_out_l),
        )
        .expect("prepare_scalar_into");
    <WgpuElementwiseOps as ElementwiseOps<_, f32>>::dispatch_scalar::<1>(
        &WgpuElementwiseOps,
        &device,
        &prep_s,
    )
    .expect("dispatch_scalar");
    let got_prep_s = device.download_owned(&prep_out).expect("dl prep_s");
    for i in 0..32 {
        assert_eq!(got_prep_s[4 + i], ew_a_h[8 + i] - 4.0);
    }

    // Also run direct strided unary/binary right after PreparedElementwise.
    WgpuElementwiseOps
        .unary_into::<NegOp, 1>(
            &device,
            StridedView::new(&ew_a, &strided_in_l),
            StridedView::new(&ew_strided, &strided_out_l),
        )
        .expect("direct strided unary");
    WgpuElementwiseOps
        .binary_into::<AddOp, 1>(
            &device,
            StridedView::new(&ew_a, &strided_in_l),
            StridedView::new(&ew_b, &strided_in_l),
            StridedView::new(&ew_strided, &strided_out_l),
        )
        .expect("direct strided binary");

    // 4. Batched Split-K flash_decode uses the batch-owned scratch buffer and
    // hits BindGroupCache on repeat dispatches; unbatched Split-K bypasses it;
    // mid-batch scratch resize retains the retired buffer safely through submit.
    {
        use hephaestus_core::{FlashAttentionDecodeOps, FlashDecodeConfig};
        use hephaestus_wgpu::WgpuFlashAttentionDecodeOps;

        let fd_cfg = FlashDecodeConfig {
            batch: 1,
            n_q: 2,
            n_kv: 1,
            d_head: 32,
            kv_stride: 600,
            kv_len: 600,
            scale: 1.0 / (32.0_f32).sqrt(),
            window_size: None,
            num_sink_tokens: 0,
        };
        let q_h: Vec<f32> = (0..2 * 32)
            .map(|i| (((i * 7) % 11) as f32 - 5.0) * 0.08)
            .collect();
        let k_h: Vec<f32> = (0..600 * 32)
            .map(|i| {
                let t = i / 32;
                let d = i % 32;
                (((t * 13 + d * 5) % 19) as f32 - 9.0) * 0.05
            })
            .collect();
        let q = device.upload(&q_h).expect("fd q");
        let k = device.upload(&k_h).expect("fd k");
        let v_h: Vec<f32> = (0..600 * 32)
            .map(|i| {
                let t = i / 32;
                let d = i % 32;
                (((t * 17 + d * 3) % 23) as f32 - 11.0) * 0.04
            })
            .collect();
        let v = device.upload(&v_h).expect("fd v");
        let out_small = device
            .alloc_uninitialized::<f32>(2 * 32)
            .expect("fd out small");
        let out_small_ref = device
            .alloc_uninitialized::<f32>(2 * 32)
            .expect("fd out small ref");

        // Unbatched Split-K bypasses BindGroupCache.
        let before_unbatched = device.bind_group_cache_stats();
        WgpuFlashAttentionDecodeOps
            .flash_decode_into(&device, &q, &k, &v, &out_small_ref, fd_cfg)
            .expect("unbatched splitk flash_decode");
        let after_unbatched = device.bind_group_cache_stats();
        assert_eq!(after_unbatched.entries, before_unbatched.entries);
        assert_eq!(after_unbatched.hits, before_unbatched.hits);
        assert_eq!(after_unbatched.misses, before_unbatched.misses);

        // Batched repeat Split-K hits BindGroupCache (both Stage 1 and Merge).
        let before_splitk = device.bind_group_cache_stats();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps
                    .flash_decode_into(dev, &q, &k, &v, &out_small, fd_cfg)?;
                WgpuFlashAttentionDecodeOps
                    .flash_decode_into(dev, &q, &k, &v, &out_small, fd_cfg)?;
                Ok(())
            })
            .expect("batched splitk flash_decode");
        let after_splitk = device.bind_group_cache_stats();
        assert!(
            after_splitk.hits >= before_splitk.hits + 2,
            "expected batched Split-K cache hits: before={before_splitk:?} after={after_splitk:?}"
        );

        // Mid-batch scratch resize: first op needs < 64 KiB, second op needs
        // batch*n_q*num_splits*(d_head+2)*4 = 2*32*16*66*4 = 270,336 B (> 64 KiB).
        let fd_big_cfg = FlashDecodeConfig {
            batch: 2,
            n_q: 32,
            n_kv: 1,
            d_head: 64,
            kv_stride: 2048,
            kv_len: 2048,
            scale: 1.0 / (64.0_f32).sqrt(),
            window_size: None,
            num_sink_tokens: 0,
        };
        let q_big_h: Vec<f32> = (0..2 * 32 * 64)
            .map(|i| (((i * 11) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let k_big_h: Vec<f32> = (0..2 * 2048 * 64)
            .map(|i| {
                let t = (i / 64) % 2048;
                let d = i % 64;
                (((t * 19 + d * 7) % 29) as f32 - 14.0) * 0.03
            })
            .collect();
        let v_big_h: Vec<f32> = (0..2 * 2048 * 64)
            .map(|i| {
                let t = (i / 64) % 2048;
                let d = i % 64;
                (((t * 23 + d * 5) % 31) as f32 - 15.0) * 0.03
            })
            .collect();
        let q_big = device.upload(&q_big_h).expect("fd q big");
        let k_big = device.upload(&k_big_h).expect("fd k big");
        let v_big = device.upload(&v_big_h).expect("fd v big");
        let out_big = device
            .alloc_uninitialized::<f32>(2 * 32 * 64)
            .expect("fd out big");
        let out_big_ref = device
            .alloc_uninitialized::<f32>(2 * 32 * 64)
            .expect("fd out big ref");
        WgpuFlashAttentionDecodeOps
            .flash_decode_into(&device, &q_big, &k_big, &v_big, &out_big_ref, fd_big_cfg)
            .expect("unbatched big splitk ref");
        let out_small_after_resize = device
            .alloc_uninitialized::<f32>(2 * 32)
            .expect("fd out small resize");
        // Drain pools so this batch starts cold at 64 KiB and forces an in-batch grow.
        device.clear_transient_pools();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps.flash_decode_into(
                    dev,
                    &q,
                    &k,
                    &v,
                    &out_small_after_resize,
                    fd_cfg,
                )?;
                WgpuFlashAttentionDecodeOps
                    .flash_decode_into(dev, &q_big, &k_big, &v_big, &out_big, fd_big_cfg)?;
                Ok(())
            })
            .expect("batched splitk with mid-batch scratch resize");
        let got_small = device
            .download_owned(&out_small_after_resize)
            .expect("dl small after resize");
        let ref_small = device.download_owned(&out_small_ref).expect("dl small ref");
        assert_eq!(got_small.len(), ref_small.len());
        for (i, (&got, &exp)) in got_small.iter().zip(ref_small.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "mid-batch resize corrupted earlier dispatch at [{i}]: {got} vs {exp}"
            );
        }
        let got_big = device.download_owned(&out_big).expect("dl big");
        let ref_big = device.download_owned(&out_big_ref).expect("dl big ref");
        assert_eq!(got_big.len(), ref_big.len());
        for (i, (&got, &exp)) in got_big.iter().zip(ref_big.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-4,
                "big splitk output mismatch at [{i}]: {got} vs {exp}"
            );
        }
    }

    // 4b. Inside with_batch: repeated fused Quest, 2-stage (>1024), and parallel
    // 2-stage global Quest (!per_kv_head, middle_avail * bh >= 16) all HIT
    // BindGroupCache; unbatched 2-stage Quest bypasses it; parallel global Quest
    // matches host reference exactly.
    {
        use hephaestus_core::{FlashAttentionDecodeOps, QuestSelectConfig};
        use hephaestus_wgpu::WgpuFlashAttentionDecodeOps;

        let fused_cfg = QuestSelectConfig {
            batch: 1,
            n_q: 2,
            n_kv: 1,
            d_head: 8,
            num_blocks: 12,
            top_k_blocks: 3,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: true,
        };
        let q = device.upload(&[0.25_f32; 2 * 8]).expect("quest q");
        let k_min = device.upload(&[-0.1_f32; 12 * 8]).expect("quest kmin");
        let k_max = device.upload(&[0.5_f32; 12 * 8]).expect("quest kmax");
        let out = device
            .alloc_uninitialized::<u32>(fused_cfg.blocks_per_head())
            .expect("quest out");

        let before_quest_fused = device.bind_group_cache_stats();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps
                    .quest_select_blocks_into(dev, &q, &k_min, &k_max, &out, fused_cfg)?;
                WgpuFlashAttentionDecodeOps
                    .quest_select_blocks_into(dev, &q, &k_min, &k_max, &out, fused_cfg)?;
                Ok(())
            })
            .expect("batched fused quest");
        let after_quest_fused = device.bind_group_cache_stats();
        assert!(
            after_quest_fused.hits > before_quest_fused.hits,
            "expected fused Quest cache hit: before={before_quest_fused:?} after={after_quest_fused:?}"
        );

        let twostage_cfg = QuestSelectConfig {
            num_blocks: 1030,
            top_k_blocks: 4,
            ..fused_cfg
        };
        let k_min_big = device
            .upload(&vec![-0.1_f32; 1030 * 8])
            .expect("quest kmin big");
        let k_max_big = device
            .upload(&vec![0.5_f32; 1030 * 8])
            .expect("quest kmax big");
        let out_big = device
            .alloc_uninitialized::<u32>(twostage_cfg.blocks_per_head())
            .expect("quest out big");
        let before_quest_unbatched = device.bind_group_cache_stats();
        WgpuFlashAttentionDecodeOps
            .quest_select_blocks_into(&device, &q, &k_min_big, &k_max_big, &out_big, twostage_cfg)
            .expect("unbatched 2stage quest");
        let after_quest_unbatched = device.bind_group_cache_stats();
        assert_eq!(
            after_quest_unbatched.entries,
            before_quest_unbatched.entries
        );
        assert_eq!(after_quest_unbatched.hits, before_quest_unbatched.hits);
        assert_eq!(after_quest_unbatched.misses, before_quest_unbatched.misses);

        let before_quest_2s = device.bind_group_cache_stats();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps.quest_select_blocks_into(
                    dev,
                    &q,
                    &k_min_big,
                    &k_max_big,
                    &out_big,
                    twostage_cfg,
                )?;
                WgpuFlashAttentionDecodeOps.quest_select_blocks_into(
                    dev,
                    &q,
                    &k_min_big,
                    &k_max_big,
                    &out_big,
                    twostage_cfg,
                )?;
                Ok(())
            })
            .expect("batched 2stage quest");
        let after_quest_2s = device.bind_group_cache_stats();
        assert!(
            after_quest_2s.hits >= before_quest_2s.hits + 2,
            "expected batched 2-stage Quest cache hits: before={before_quest_2s:?} after={after_quest_2s:?}"
        );

        // Parallel 2-stage global Quest (!per_kv_head, middle_avail=10, bh=2*2=4 => 40 >= 16).
        let pglobal_cfg = QuestSelectConfig {
            batch: 2,
            n_q: 4,
            n_kv: 2,
            d_head: 8,
            num_blocks: 12,
            top_k_blocks: 3,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        let pq_h: Vec<f32> = (0..2 * 4 * 8)
            .map(|i| (((i * 17) % 13) as f32 - 6.0) * 0.25)
            .collect();
        let pkmin_h: Vec<f32> = (0..2 * 2 * 12 * 8)
            .map(|i| (((i * 29) % 11) as f32 - 5.0) * 0.2 - 0.5)
            .collect();
        let pkmax_h: Vec<f32> = pkmin_h
            .iter()
            .enumerate()
            .map(|(i, &lo)| lo + (((i * 7) % 5) as f32 + 1.0) * 0.3)
            .collect();
        let pq = device.upload(&pq_h).expect("pglobal q");
        let pkmin = device.upload(&pkmin_h).expect("pglobal kmin");
        let pkmax = device.upload(&pkmax_h).expect("pglobal kmax");
        let pout = device
            .alloc_uninitialized::<u32>(
                pglobal_cfg.batch * pglobal_cfg.n_kv * pglobal_cfg.blocks_per_head(),
            )
            .expect("pglobal out");

        let before_pglobal = device.bind_group_cache_stats();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps.quest_select_blocks_into(
                    dev,
                    &pq,
                    &pkmin,
                    &pkmax,
                    &pout,
                    pglobal_cfg,
                )?;
                WgpuFlashAttentionDecodeOps.quest_select_blocks_into(
                    dev,
                    &pq,
                    &pkmin,
                    &pkmax,
                    &pout,
                    pglobal_cfg,
                )?;
                Ok(())
            })
            .expect("batched parallel global quest");
        let after_pglobal = device.bind_group_cache_stats();
        assert!(
            after_pglobal.hits >= before_pglobal.hits + 2,
            "expected batched parallel global Quest cache hits: before={before_pglobal:?} after={after_pglobal:?}"
        );

        let got_pglobal = device.download_owned(&pout).expect("dl pglobal");
        // Host reference for !per_kv_head Quest block selection.
        let mut ref_scores: Vec<(f32, u32)> = (1..11)
            .map(|blk| {
                let mut total = 0.0_f32;
                for b in 0..2_usize {
                    for kv_h in 0..2_usize {
                        let g = b * 2 + kv_h;
                        let k_base = (g * 12 + blk) * 8;
                        let mut best = f32::NEG_INFINITY;
                        for r in 0..2_usize {
                            let q_h = kv_h * 2 + r;
                            let q_base = (b * 4 + q_h) * 8;
                            let mut dot = 0.0_f32;
                            for d in 0..8 {
                                let qv = pq_h[q_base + d];
                                dot += (qv * pkmin_h[k_base + d]).max(qv * pkmax_h[k_base + d]);
                            }
                            best = best.max(dot);
                        }
                        total += best;
                    }
                }
                (total, blk as u32)
            })
            .collect();
        ref_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut expected_row = vec![0_u32];
        let mut picked: Vec<u32> = ref_scores.iter().take(3).map(|&(_, blk)| blk).collect();
        picked.sort_unstable();
        expected_row.extend(picked);
        expected_row.push(11);
        for g in 0..4 {
            let start = g * pglobal_cfg.blocks_per_head();
            assert_eq!(
                &got_pglobal[start..start + pglobal_cfg.blocks_per_head()],
                expected_row.as_slice(),
                "parallel global Quest mismatch at g={g}"
            );
        }

        // Boundary check: middle_avail * bh == 15 stays fused (1 cache miss),
        // while middle_avail * bh == 16 routes to 2-stage (2 cache misses).
        let cfg_15 = QuestSelectConfig {
            batch: 1,
            n_q: 3,
            n_kv: 3,
            d_head: 8,
            num_blocks: 7, // middle_avail = 5, bh = 3 => 5 * 3 = 15
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        let cfg_16 = QuestSelectConfig {
            batch: 1,
            n_q: 2,
            n_kv: 2,
            d_head: 8,
            num_blocks: 10, // middle_avail = 8, bh = 2 => 8 * 2 = 16
            top_k_blocks: 2,
            num_sink_blocks: 1,
            num_recent_blocks: 1,
            per_kv_head: false,
        };
        let q15 = device.upload(&[0.2_f32; 3 * 8]).expect("q15");
        let kmin15 = device.upload(&vec![-0.1_f32; 3 * 7 * 8]).expect("kmin15");
        let kmax15 = device.upload(&vec![0.4_f32; 3 * 7 * 8]).expect("kmax15");
        let out15 = device
            .alloc_uninitialized::<u32>(3 * cfg_15.blocks_per_head())
            .expect("out15");
        device.clear_bind_group_cache();
        let b15 = device.bind_group_cache_stats();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps
                    .quest_select_blocks_into(dev, &q15, &kmin15, &kmax15, &out15, cfg_15)
            })
            .expect("quest boundary 15");
        let a15 = device.bind_group_cache_stats();
        assert_eq!(
            a15.misses - b15.misses,
            1,
            "middle_avail*bh==15 must stay fused (1 bind group)"
        );

        let q16 = device.upload(&[0.2_f32; 2 * 8]).expect("q16");
        let kmin16 = device.upload(&vec![-0.1_f32; 2 * 10 * 8]).expect("kmin16");
        let kmax16 = device.upload(&vec![0.4_f32; 2 * 10 * 8]).expect("kmax16");
        let out16 = device
            .alloc_uninitialized::<u32>(2 * cfg_16.blocks_per_head())
            .expect("out16");
        device.clear_bind_group_cache();
        let b16 = device.bind_group_cache_stats();
        device
            .with_batch(|dev| {
                WgpuFlashAttentionDecodeOps
                    .quest_select_blocks_into(dev, &q16, &kmin16, &kmax16, &out16, cfg_16)
            })
            .expect("quest boundary 16");
        let a16 = device.bind_group_cache_stats();
        assert_eq!(
            a16.misses - b16.misses,
            2,
            "middle_avail*bh==16 must route to 2-stage (2 bind groups)"
        );
    }

    // 5. Both drain_storage_pool() and clear_transient_pools() clear the cache.
    assert!(device.bind_group_cache_stats().entries > 0);
    device.drain_storage_pool();
    assert_eq!(device.bind_group_cache_stats().entries, 0);

    device
        .with_batch(|dev| {
            WgpuSwiGluOps.swiglu_into(dev, &gate, &up, &sg_out, n)?;
            Ok(())
        })
        .expect("repopulate cache");
    assert!(device.bind_group_cache_stats().entries > 0);
    device.clear_transient_pools();
    assert_eq!(device.bind_group_cache_stats().entries, 0);
}
