//! Head-masked SparseMoH Flash-Decoding with optional head-tiered KV windows.
//!
//! Workgroups whose per-head weight equals `0.0` write exact zeros (or empty Split-K
//! partials) and exit **before** reading a single byte of `q`, `k`, or `v`.
//! Active heads scale their output by `head_weights[...]` in-register so the
//! standard Split-K merge shader is reused unchanged with zero extra bindings.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HeadMaskedFlashDecodeConfig, HephaestusError,
    Result, Wgsl, validate_head_masked_flash_decode_config,
    validate_head_masked_flash_decode_multi_query_config,
};

use crate::application::flash_decode_seam::{
    FlashDecodeMergeKernel, FlashDecodeMeta, choose_num_splits, d_cap_for_head_dim,
    flash_decode_merge_shader, supports_fixed_32_subgroups, visible_window,
};
use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MohFlashDecodeMeta {
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    seq_q: u32,
    shared_window_size: u32,
    shared_sink_tokens: u32,
    shared_has_window: u32,
    routed_window_size: u32,
    routed_sink_tokens: u32,
    routed_has_window: u32,
    num_shared_kv_heads: u32,
    num_splits: u32,
    split_len: u32,
    scale: f32,
    bidirectional_block: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = assert!(core::mem::size_of::<MohFlashDecodeMeta>() == 80);

mod shaders;
use shaders::{
    moh_fd_mq_scalar_shader, moh_fd_mq_vec4_shader, moh_fd_single_scalar_shader,
    moh_fd_single_vec4_shader,
};

struct MohFdVec4SingleKernel;
struct MohFdVec4SplitKernel;
struct MohFdScalarSingleKernel;
struct MohFdScalarSplitKernel;
struct MohFdMqVec4Kernel;
struct MohFdMqScalarKernel;

fn ensure_f16<T: 'static>(device: &WgpuDevice, op: &str) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: format!("F16 {op} requires DeviceFeature::ShaderF16"),
        });
    }
    Ok(())
}

fn build_meta(
    cfg: HeadMaskedFlashDecodeConfig,
    seq_q: usize,
    num_splits: usize,
    split_len: usize,
    bidirectional_block: bool,
) -> Result<MohFlashDecodeMeta> {
    let (routed_win, routed_sink) = if cfg.routed_window_size.is_some() {
        (cfg.routed_window_size, cfg.routed_sink_tokens)
    } else {
        (cfg.base.window_size, cfg.base.num_sink_tokens)
    };
    Ok(MohFlashDecodeMeta {
        n_q: to_u32(cfg.base.n_q, "moh_fd n_q")?,
        n_kv: to_u32(cfg.base.n_kv, "moh_fd n_kv")?,
        d_head: to_u32(cfg.base.d_head, "moh_fd d_head")?,
        kv_stride: to_u32(cfg.base.kv_stride, "moh_fd kv_stride")?,
        kv_len: to_u32(cfg.base.kv_len, "moh_fd kv_len")?,
        seq_q: to_u32(seq_q, "moh_fd seq_q")?,
        shared_window_size: to_u32(cfg.base.window_size.unwrap_or(0), "moh_fd shared_win")?,
        shared_sink_tokens: to_u32(cfg.base.num_sink_tokens, "moh_fd shared_sink")?,
        shared_has_window: u32::from(cfg.base.window_size.is_some()),
        routed_window_size: to_u32(routed_win.unwrap_or(0), "moh_fd routed_win")?,
        routed_sink_tokens: to_u32(routed_sink, "moh_fd routed_sink")?,
        routed_has_window: u32::from(routed_win.is_some()),
        num_shared_kv_heads: to_u32(cfg.num_shared_kv_heads, "moh_fd num_shared_kv")?,
        num_splits: to_u32(num_splits, "moh_fd num_splits")?,
        split_len: to_u32(split_len, "moh_fd split_len")?,
        scale: cfg.base.scale,
        bidirectional_block: u32::from(bidirectional_block),
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    })
}

pub(crate) fn dispatch_flash_decode_head_masked<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    k: &WgpuBuffer<T>,
    v: &WgpuBuffer<T>,
    head_weights: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    cfg: HeadMaskedFlashDecodeConfig,
) -> Result<()> {
    ensure_f16::<T>(device, "flash_decode_head_masked")?;
    validate_head_masked_flash_decode_config(
        q.len(),
        k.len(),
        v.len(),
        head_weights.len(),
        out.len(),
        cfg,
    )?;
    if out.aliases(q) || out.aliases(k) || out.aliases(v) || out.aliases(head_weights) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "flash_decode_head_masked output must not alias inputs".to_owned(),
        });
    }
    let b = cfg.base.batch;
    if b == 0 || cfg.base.n_q == 0 || cfg.base.n_kv == 0 || cfg.base.d_head == 0 {
        return Ok(());
    }
    let (_, _, vis_shared) = visible_window(
        cfg.base.kv_len,
        cfg.base.window_size,
        cfg.base.num_sink_tokens,
    );
    let (_, _, vis_routed) = match cfg.routed_window_size {
        Some(w) => visible_window(cfg.base.kv_len, Some(w), cfg.routed_sink_tokens),
        None => (0, 0, vis_shared),
    };
    let max_vis = vis_shared.max(vis_routed);
    if max_vis == 0 {
        return device.clear_buffer_zero(out);
    }

    let num_splits = choose_num_splits(max_vis, b.saturating_mul(cfg.base.n_q));
    let is_split = num_splits > 1;
    let split_len = max_vis.div_ceil(num_splits);
    let limits = device.cached_limits();
    if limits.max_storage_buffers_per_shader_stage < 5 {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "flash_decode_head_masked requires 5 storage buffers per stage, device limit is {}",
                limits.max_storage_buffers_per_shader_stage
            ),
        });
    }
    let max_bind = limits.max_storage_buffer_binding_size;
    for sz in [
        q.raw().size(),
        k.raw().size(),
        v.raw().size(),
        out.raw().size(),
        head_weights.raw().size(),
    ] {
        if sz > max_bind {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "flash_decode_head_masked buffer ({sz} bytes) exceeds max_storage_buffer_binding_size ({max_bind} bytes)"
                ),
            });
        }
    }
    let max_wg = limits.max_compute_workgroups_per_dimension;
    let wg_y = to_u32(cfg.base.n_q, "moh_fd wg_y")?;
    let wg_z = to_u32(b, "moh_fd wg_z")?;
    let wg_x_chk = to_u32(num_splits, "moh_fd wg_x")?;
    if wg_x_chk > max_wg || wg_y > max_wg || wg_z > max_wg {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "flash_decode_head_masked grid ({wg_x_chk}, {wg_y}, {wg_z}) exceeds max_compute_workgroups_per_dimension={max_wg}"
            ),
        });
    }
    let meta = build_meta(cfg, 1, num_splits, split_len, false)?;
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodePaged);
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let use_vec4 = cfg.base.d_head <= 128
        && cfg.base.d_head.is_multiple_of(4)
        && supports_fixed_32_subgroups(device)
        && q.raw().size().is_multiple_of(vec4_bytes)
        && k.raw().size().is_multiple_of(vec4_bytes)
        && v.raw().size().is_multiple_of(vec4_bytes)
        && out.raw().size().is_multiple_of(vec4_bytes);
    let d_cap = d_cap_for_head_dim(cfg.base.d_head);
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");

    let stage1 = if use_vec4 {
        let marker = if is_split {
            TypeId::of::<MohFdVec4SplitKernel>()
        } else {
            TypeId::of::<MohFdVec4SingleKernel>()
        };
        try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), 1),
            "hephaestus-moh-fd-vec4",
            bgl,
            || moh_fd_single_vec4_shader::<T>(is_split),
        )
        .unwrap_or_else(|_| {
            let sm = if is_split {
                TypeId::of::<MohFdScalarSplitKernel>()
            } else {
                TypeId::of::<MohFdScalarSingleKernel>()
            };
            cached_pipeline_with_layout(
                device,
                (sm, TypeId::of::<T>(), d_cap_u32),
                "hephaestus-moh-fd-scalar",
                bgl,
                || moh_fd_single_scalar_shader::<T>(d_cap, is_split),
            )
        })
    } else {
        let sm = if is_split {
            TypeId::of::<MohFdScalarSplitKernel>()
        } else {
            TypeId::of::<MohFdScalarSingleKernel>()
        };
        cached_pipeline_with_layout(
            device,
            (sm, TypeId::of::<T>(), d_cap_u32),
            "hephaestus-moh-fd-scalar",
            bgl,
            || moh_fd_single_scalar_shader::<T>(d_cap, is_split),
        )
    };

    if !is_split {
        let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
        let bg = device.cached_dynamic_bind_group(
            DynamicLayoutKind::FlashDecodePaged,
            "hephaestus-moh-fd-bg",
            &[
                (u_buf, u_size),
                (q.raw(), None),
                (k.raw(), None),
                (v.raw(), None),
                (out.raw(), None),
                (head_weights.raw(), None),
            ],
            cacheable,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-moh-fd-single",
            u_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&stage1);
                pass.set_bind_group(0, &bg, &[u_off]);
                pass.dispatch_workgroups(1, wg_y, wg_z);
            },
        );
    }

    let partial_len = b
        .checked_mul(cfg.base.n_q)
        .and_then(|v| v.checked_mul(num_splits))
        .and_then(|v| v.checked_mul(cfg.base.d_head + 2))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_head_masked split partials overflow usize".to_owned(),
        })?;
    let partial_bytes = partial_len
        .checked_mul(core::mem::size_of::<f32>())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "flash_decode_head_masked split partials bytes overflow u64".to_owned(),
        })?;
    let limits = device.cached_limits();
    let max_scratch = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if partial_bytes > max_scratch {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "flash_decode_head_masked scratch ({partial_bytes} bytes) exceeds device storage limit ({max_scratch} bytes)"
            ),
        });
    }
    let merge_meta = FlashDecodeMeta {
        n_q: meta.n_q,
        n_kv: meta.n_kv,
        d_head: meta.d_head,
        kv_stride: meta.kv_stride,
        sink_end: 0,
        win_start: 0,
        total_visible: to_u32(max_vis, "moh_fd merge vis")?,
        num_splits: meta.num_splits,
        split_len: meta.split_len,
        blocks_per_head: 0,
        block_size: 1,
        scale: meta.scale,
        kv1_len: 0,
        kv2_stride: 0,
        split_offset: 0,
        _pad: 0,
    };
    let merge_bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeMerge);
    let p_merge = cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<FlashDecodeMergeKernel>(),
            TypeId::of::<T>(),
            d_cap_u32,
        ),
        "hephaestus-flash-decode-merge",
        merge_bgl,
        || flash_decode_merge_shader::<T>(d_cap),
    );
    // Stage uniforms BEFORE acquiring batch scratch so any arena-overflow
    // auto-flush completes before attaching the scratch buffer to this batch.
    let (u_binding, u_merge) = device.stage_uniform_pair(
        eunomia::layout::bytes_of(&meta),
        eunomia::layout::bytes_of(&merge_meta),
    )?;
    let (partials, scratch_cacheable) = device.acquire_batch_scratch(partial_bytes)?;
    let (u_buf, u_size, u_off, u_cacheable) = u_binding.dynamic_binding();
    let (um_buf, um_size, um_off, um_cacheable) = u_merge.dynamic_binding();
    let bg1 = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodePaged,
        "hephaestus-moh-fd-split-bg",
        &[
            (u_buf, u_size),
            (q.raw(), None),
            (k.raw(), None),
            (v.raw(), None),
            (&partials, None),
            (head_weights.raw(), None),
        ],
        u_cacheable && scratch_cacheable,
    );
    let bg_merge = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodeMerge,
        "hephaestus-moh-fd-merge-bg",
        &[(um_buf, um_size), (&partials, None), (out.raw(), None)],
        um_cacheable && scratch_cacheable,
    );
    let wg_x = to_u32(num_splits, "moh_fd wg_x")?;
    device.submit_pass_or_batch_retained(
        "hephaestus-moh-fd-split",
        u_binding
            .into_retained()
            .into_iter()
            .chain(u_merge.into_retained()),
        |pass| {
            pass.set_pipeline(&stage1);
            pass.set_bind_group(0, &bg1, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
            pass.set_pipeline(&p_merge);
            pass.set_bind_group(0, &bg_merge, &[um_off]);
            pass.dispatch_workgroups(wg_y, wg_z, 1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_flash_decode_multi_query_head_masked<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    k: &WgpuBuffer<T>,
    v: &WgpuBuffer<T>,
    head_weights: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    cfg: HeadMaskedFlashDecodeConfig,
    seq_q: usize,
    bidirectional_block: bool,
) -> Result<()> {
    ensure_f16::<T>(device, "flash_decode_multi_query_head_masked")?;
    validate_head_masked_flash_decode_multi_query_config(
        q.len(),
        k.len(),
        v.len(),
        head_weights.len(),
        out.len(),
        cfg,
        seq_q,
    )?;
    if out.aliases(q) || out.aliases(k) || out.aliases(v) || out.aliases(head_weights) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "flash_decode_multi_query_head_masked output must not alias inputs".to_owned(),
        });
    }
    if cfg.base.batch == 0
        || cfg.base.n_q == 0
        || cfg.base.n_kv == 0
        || cfg.base.d_head == 0
        || seq_q == 0
    {
        return Ok(());
    }
    let limits = device.cached_limits();
    if limits.max_storage_buffers_per_shader_stage < 5 {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "flash_decode_multi_query_head_masked requires 5 storage buffers per stage, device limit is {}",
                limits.max_storage_buffers_per_shader_stage
            ),
        });
    }
    let max_bind = limits.max_storage_buffer_binding_size;
    for sz in [
        q.raw().size(),
        k.raw().size(),
        v.raw().size(),
        out.raw().size(),
        head_weights.raw().size(),
    ] {
        if sz > max_bind {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "flash_decode_multi_query_head_masked buffer ({sz} bytes) exceeds max_storage_buffer_binding_size ({max_bind} bytes)"
                ),
            });
        }
    }
    let max_wg = limits.max_compute_workgroups_per_dimension;
    let wg_x = to_u32(seq_q, "moh_fd_mq wg_x")?;
    let wg_y = to_u32(cfg.base.n_q, "moh_fd_mq wg_y")?;
    let wg_z = to_u32(cfg.base.batch, "moh_fd_mq wg_z")?;
    if wg_x > max_wg || wg_y > max_wg || wg_z > max_wg {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "flash_decode_multi_query_head_masked grid ({wg_x}, {wg_y}, {wg_z}) exceeds max_compute_workgroups_per_dimension={max_wg}"
            ),
        });
    }
    let meta = build_meta(cfg, seq_q, 1, 0, bidirectional_block)?;
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodePaged);
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let use_vec4 = cfg.base.d_head <= 128
        && cfg.base.d_head.is_multiple_of(4)
        && supports_fixed_32_subgroups(device)
        && q.raw().size().is_multiple_of(vec4_bytes)
        && k.raw().size().is_multiple_of(vec4_bytes)
        && v.raw().size().is_multiple_of(vec4_bytes)
        && out.raw().size().is_multiple_of(vec4_bytes);
    let d_cap = d_cap_for_head_dim(cfg.base.d_head);
    let d_cap_u32 = u32::try_from(d_cap).expect("d_cap fits u32");

    let pipeline = if use_vec4 {
        try_cached_pipeline_with_layout(
            device,
            (TypeId::of::<MohFdMqVec4Kernel>(), TypeId::of::<T>(), 1),
            "hephaestus-moh-fd-mq-vec4",
            bgl,
            || moh_fd_mq_vec4_shader::<T>(),
        )
        .unwrap_or_else(|_| {
            cached_pipeline_with_layout(
                device,
                (
                    TypeId::of::<MohFdMqScalarKernel>(),
                    TypeId::of::<T>(),
                    d_cap_u32,
                ),
                "hephaestus-moh-fd-mq-scalar",
                bgl,
                || moh_fd_mq_scalar_shader::<T>(d_cap),
            )
        })
    } else {
        cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<MohFdMqScalarKernel>(),
                TypeId::of::<T>(),
                d_cap_u32,
            ),
            "hephaestus-moh-fd-mq-scalar",
            bgl,
            || moh_fd_mq_scalar_shader::<T>(d_cap),
        )
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bg = device.cached_dynamic_bind_group(
        DynamicLayoutKind::FlashDecodePaged,
        "hephaestus-moh-fd-mq-bg",
        &[
            (u_buf, u_size),
            (q.raw(), None),
            (k.raw(), None),
            (v.raw(), None),
            (out.raw(), None),
            (head_weights.raw(), None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-moh-fd-mq",
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        },
    )
}
