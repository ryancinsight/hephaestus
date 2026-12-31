//! WGPU implementations of [`hephaestus_core::SparseDepthLoopOps`] and
//! [`hephaestus_core::RowIndexedDecodeOps`].

mod shaders;

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, HeadMaskedFlashDecodeConfig, HephaestusError, ModRouteConfig,
    MolHaltStepConfig, Result, RowIndexedDecodeOps, SparseDepthLoopOps,
    validate_flash_decode_row_indexed, validate_gather_scatter_rows, validate_mod_route_tokens,
    validate_moe_down_active_rows, validate_moe_gate_up_active_rows, validate_mol_halt_step,
    validate_quant_gate_up_active_rows, validate_quant_head_masked_active_rows,
    validate_quant_matmul_active_rows,
};

use self::shaders::{
    flash_decode_row_indexed_shader, flash_decode_row_indexed_vec4_shader, gather_rows_shader,
    init_mol_state_shader, mod_route_tokens_shader, mol_halt_step_shader,
    scatter_add_weighted_rows_shader,
};
use crate::application::flash_decode_seam::supports_fixed_32_subgroups;
use crate::application::moe_quant_seam::{
    dispatch_matmul_head_masked_opt, dispatch_moe_down_reduce_indexed_opt,
    dispatch_moe_gate_up_swiglu_indexed_opt,
};
use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
use crate::application::q4_seam::{
    dispatch_q4_gate_up_swiglu_opt, dispatch_q4_matmul_opt, dispatch_q8_gate_up_swiglu_opt,
    dispatch_q8_matmul_opt,
};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// WGPU device marker implementing [`SparseDepthLoopOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuSparseDepthLoopOps;

/// WGPU device marker implementing [`RowIndexedDecodeOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuRowIndexedDecodeOps;

struct InitMolStateKernel;
struct MolHaltStepKernel;
struct ModRouteKernel;
struct GatherRowsKernel;
struct ScatterAddRowsKernel;
struct FlashDecodeRowIndexedKernel;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InitMolMeta {
    batch: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MolMeta {
    rows: u32,
    hidden: u32,
    is_last_loop: u32,
    hard_exit: u32,
    allow_exit: u32,
    is_first_accum: u32,
    has_pre_norm: u32,
    _pad: u32,
    gate_b: f32,
    exit_threshold: f32,
    norm_eps: f32,
    norm_feature_weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ModMeta {
    batch: u32,
    seq_len: u32,
    hidden: u32,
    capacity: u32,
    use_threshold: u32,
    has_parent_active: u32,
    has_pre_norm: u32,
    _pad: u32,
    router_b: f32,
    threshold: f32,
    norm_eps: f32,
    norm_feature_weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RowMeta {
    max_rows: u32,
    hidden: u32,
    scale: f32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FdRowMeta {
    batch: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    kv_stride: u32,
    kv_len: u32,
    max_rows: u32,
    head_masked: u32,
    shared_window_size: u32,
    shared_sink_tokens: u32,
    shared_has_window: u32,
    routed_window_size: u32,
    routed_sink_tokens: u32,
    routed_has_window: u32,
    num_shared_kv_heads: u32,
    scale: f32,
}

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

fn check_storage_count(device: &WgpuDevice, need: u32, label: &str) -> Result<()> {
    let limit = device.cached_limits().max_storage_buffers_per_shader_stage;
    if limit < need {
        return Err(HephaestusError::Unsupported {
            message: format!("{label} requires {need} storage buffers per stage, limit is {limit}"),
        });
    }
    Ok(())
}

macro_rules! impl_wgpu_sparse_depth_loop {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SparseDepthLoopOps<WgpuDevice, $ty> for WgpuSparseDepthLoopOps {
                fn mol_halt_step_into(
                    &self,
                    device: &WgpuDevice,
                    h_in: &WgpuBuffer<$ty>,
                    pre_norm_weight: &WgpuBuffer<$ty>,
                    gate_w: &WgpuBuffer<f32>,
                    gate_b: f32,
                    remain: &WgpuBuffer<f32>,
                    cum_halt: &WgpuBuffer<f32>,
                    active_mask: &WgpuBuffer<u32>,
                    mol_weighted: &WgpuBuffer<$ty>,
                    out_active_rows: &WgpuBuffer<u32>,
                    out_active_count: &WgpuBuffer<u32>,
                    cfg: MolHaltStepConfig,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "mol_halt_step")?;
                    check_storage_count(device, 9, "mol_halt_step")?;
                    validate_mol_halt_step(
                        h_in.len(), pre_norm_weight.len(), gate_w.len(), remain.len(),
                        cum_halt.len(), active_mask.len(), mol_weighted.len(),
                        out_active_rows.len(), out_active_count.len(), gate_b, cfg,
                    )?;
                    if cfg.rows == 0 {
                        device.flush_batch()?;
                        device.queue().write_buffer(
                            out_active_count.raw(),
                            0,
                            eunomia::layout::bytes_of(&[0_u32, 1, 1, 0]),
                        );
                        return Ok(());
                    }
                    let rw_raws = [
                        remain.raw(), cum_halt.raw(), active_mask.raw(),
                        mol_weighted.raw(), out_active_rows.raw(), out_active_count.raw(),
                    ];
                    let ro_raws = [h_in.raw(), pre_norm_weight.raw(), gate_w.raw()];
                    for &rw in &rw_raws {
                        for &ro in &ro_raws {
                            if rw == ro {
                                return Err(HephaestusError::InvalidConfiguration {
                                    message: "mol_halt_step read and read_write buffers must not alias".to_owned(),
                                });
                            }
                        }
                    }
                    for i in 0..rw_raws.len() {
                        for j in (i + 1)..rw_raws.len() {
                            if rw_raws[i] == rw_raws[j] {
                                return Err(HephaestusError::InvalidConfiguration {
                                    message: "mol_halt_step output/state buffers must not alias".to_owned(),
                                });
                            }
                        }
                    }
                    let meta = MolMeta {
                        rows: to_u32(cfg.rows, "mol rows")?,
                        hidden: to_u32(cfg.hidden, "mol hidden")?,
                        is_last_loop: u32::from(cfg.is_last_loop),
                        hard_exit: u32::from(cfg.hard_exit),
                        allow_exit: u32::from(cfg.allow_exit),
                        is_first_accum: u32::from(cfg.is_first_accum),
                        has_pre_norm: u32::from(cfg.has_pre_norm),
                        _pad: 0,
                        gate_b,
                        exit_threshold: cfg.exit_threshold,
                        norm_eps: cfg.norm_eps,
                        norm_feature_weight: cfg.norm_feature_weight,
                    };
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::MolHaltStep);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<MolHaltStepKernel>(), TypeId::of::<$ty>(), 0),
                        "hephaestus-mol-halt-step",
                        bgl,
                        mol_halt_step_shader::<$ty>,
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::MolHaltStep,
                        "hephaestus-mol-halt-step-bg",
                        &[
                            (u_buf, u_size),
                            (h_in.raw(), None),
                            (pre_norm_weight.raw(), None),
                            (gate_w.raw(), None),
                            (remain.raw(), None),
                            (cum_halt.raw(), None),
                            (active_mask.raw(), None),
                            (mol_weighted.raw(), None),
                            (out_active_rows.raw(), None),
                            (out_active_count.raw(), None),
                        ],
                        cacheable,
                    );
                    device.submit_pass_or_batch_retained(
                        "hephaestus-mol-halt-step",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(1, 1, 1);
                        },
                    )
                }

                fn mod_route_tokens_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    pre_norm_weight: &WgpuBuffer<$ty>,
                    router_w: &WgpuBuffer<f32>,
                    router_b: f32,
                    parent_active_mask: &WgpuBuffer<u32>,
                    out_selected_rows: &WgpuBuffer<u32>,
                    out_selected_weights: &WgpuBuffer<f32>,
                    out_active_count: &WgpuBuffer<u32>,
                    cfg: ModRouteConfig,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "mod_route_tokens")?;
                    check_storage_count(device, 7, "mod_route_tokens")?;
                    validate_mod_route_tokens(
                        x.len(), pre_norm_weight.len(), router_w.len(), parent_active_mask.len(),
                        out_selected_rows.len(), out_selected_weights.len(), out_active_count.len(),
                        router_b, cfg,
                    )?;
                    if cfg.batch == 0 || cfg.seq_len == 0 {
                        device.flush_batch()?;
                        device.queue().write_buffer(
                            out_active_count.raw(),
                            0,
                            eunomia::layout::bytes_of(&[0_u32, 1, 1, 0]),
                        );
                        return Ok(());
                    }
                    let ro_raws = [x.raw(), pre_norm_weight.raw(), router_w.raw(), parent_active_mask.raw()];
                    let rw_raws = [out_selected_rows.raw(), out_selected_weights.raw(), out_active_count.raw()];
                    for &rw in &rw_raws {
                        for &ro in &ro_raws {
                            if rw == ro {
                                return Err(HephaestusError::InvalidConfiguration {
                                    message: "mod_route_tokens read and read_write buffers must not alias".to_owned(),
                                });
                            }
                        }
                    }
                    for i in 0..rw_raws.len() {
                        for j in (i + 1)..rw_raws.len() {
                            if rw_raws[i] == rw_raws[j] {
                                return Err(HephaestusError::InvalidConfiguration {
                                    message: "mod_route_tokens output buffers must not alias".to_owned(),
                                });
                            }
                        }
                    }
                    if !cfg.use_threshold && cfg.seq_len > 512 {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: format!(
                                "GPU mod_route_tokens top-C currently supports seq_len <= 512, got {}",
                                cfg.seq_len
                            ),
                        });
                    }
                    let meta = ModMeta {
                        batch: to_u32(cfg.batch, "mod batch")?,
                        seq_len: to_u32(cfg.seq_len, "mod seq_len")?,
                        hidden: to_u32(cfg.hidden, "mod hidden")?,
                        capacity: to_u32(cfg.capacity, "mod capacity")?,
                        use_threshold: u32::from(cfg.use_threshold),
                        has_parent_active: u32::from(cfg.has_parent_active),
                        has_pre_norm: u32::from(cfg.has_pre_norm),
                        _pad: 0,
                        router_b,
                        threshold: cfg.threshold,
                        norm_eps: cfg.norm_eps,
                        norm_feature_weight: cfg.norm_feature_weight,
                    };
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ModRouteTokens);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<ModRouteKernel>(), TypeId::of::<$ty>(), 0),
                        "hephaestus-mod-route-tokens",
                        bgl,
                        mod_route_tokens_shader::<$ty>,
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::ModRouteTokens,
                        "hephaestus-mod-route-tokens-bg",
                        &[
                            (u_buf, u_size),
                            (x.raw(), None),
                            (pre_norm_weight.raw(), None),
                            (router_w.raw(), None),
                            (parent_active_mask.raw(), None),
                            (out_selected_rows.raw(), None),
                            (out_selected_weights.raw(), None),
                            (out_active_count.raw(), None),
                        ],
                        cacheable,
                    );
                    device.submit_pass_or_batch_retained(
                        "hephaestus-mod-route-tokens",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(1, 1, 1);
                        },
                    )
                }

                fn gather_rows_into(
                    &self,
                    device: &WgpuDevice,
                    src: &WgpuBuffer<$ty>,
                    row_ids: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    dst: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "gather_rows")?;
                    validate_gather_scatter_rows(
                        src.len(), row_ids.len(), None, active_count.len(), dst.len(),
                        max_rows, hidden, "gather_rows",
                    )?;
                    if max_rows == 0 || hidden == 0 {
                        return Ok(());
                    }
                    if dst.raw() == src.raw() || dst.raw() == row_ids.raw() || dst.raw() == active_count.raw() {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "gather_rows dst must not alias inputs".to_owned(),
                        });
                    }
                    let meta = RowMeta {
                        max_rows: to_u32(max_rows, "gather max_rows")?,
                        hidden: to_u32(hidden, "gather hidden")?,
                        scale: 1.0,
                        _pad1: 0,
                    };
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::Q4Matmul);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<GatherRowsKernel>(), TypeId::of::<$ty>(), 0),
                        "hephaestus-gather-rows",
                        bgl,
                        gather_rows_shader::<$ty>,
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::Q4Matmul,
                        "hephaestus-gather-rows-bg",
                        &[
                            (u_buf, u_size),
                            (src.raw(), None),
                            (row_ids.raw(), None),
                            (active_count.raw(), None),
                            (dst.raw(), None),
                        ],
                        cacheable,
                    );
                    let wy = to_u32(max_rows, "gather wy")?;
                    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
                    if wy > max_wg {
                        return Err(HephaestusError::DispatchFailed {
                            message: format!("gather_rows wy ({wy}) exceeds limit ({max_wg})"),
                        });
                    }
                    device.submit_pass_or_batch_retained(
                        "hephaestus-gather-rows",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(1, wy, 1);
                        },
                    )
                }

                fn scatter_add_weighted_rows_into(
                    &self,
                    device: &WgpuDevice,
                    src_delta: &WgpuBuffer<$ty>,
                    row_ids: &WgpuBuffer<u32>,
                    row_weights: &WgpuBuffer<f32>,
                    active_count: &WgpuBuffer<u32>,
                    dst: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                ) -> Result<()> {
                    self.scatter_add_weighted_scaled_rows_into(
                        device,
                        src_delta,
                        row_ids,
                        row_weights,
                        active_count,
                        dst,
                        max_rows,
                        hidden,
                        1.0,
                    )
                }

                fn init_mol_state_into(
                    &self,
                    device: &WgpuDevice,
                    remain: &WgpuBuffer<f32>,
                    cum_halt: &WgpuBuffer<f32>,
                    active_mask: &WgpuBuffer<u32>,
                    active_rows: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    batch: usize,
                ) -> Result<()> {
                    if remain.len() != batch
                        || cum_halt.len() != batch
                        || active_mask.len() != batch
                        || active_rows.len() != batch
                        || active_count.len() < 4
                    {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "init_mol_state buffer length mismatch".to_owned(),
                        });
                    }
                    let bufs = [
                        remain.raw(), cum_halt.raw(), active_mask.raw(),
                        active_rows.raw(), active_count.raw(),
                    ];
                    for i in 0..bufs.len() {
                        for j in (i + 1)..bufs.len() {
                            if bufs[i] == bufs[j] {
                                return Err(HephaestusError::InvalidConfiguration {
                                    message: "init_mol_state buffers must not alias".to_owned(),
                                });
                            }
                        }
                    }
                    let meta = InitMolMeta {
                        batch: to_u32(batch, "init_mol batch")?,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::InitMolState);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<InitMolStateKernel>(), TypeId::of::<u32>(), 0),
                        "hephaestus-init-mol-state",
                        bgl,
                        init_mol_state_shader,
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::InitMolState,
                        "hephaestus-init-mol-state-bg",
                        &[
                            (u_buf, u_size),
                            (remain.raw(), None),
                            (cum_halt.raw(), None),
                            (active_mask.raw(), None),
                            (active_rows.raw(), None),
                            (active_count.raw(), None),
                        ],
                        cacheable,
                    );
                    device.submit_pass_or_batch_retained(
                        "hephaestus-init-mol-state",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(1, 1, 1);
                        },
                    )
                }

                fn scatter_add_weighted_scaled_rows_into(
                    &self,
                    device: &WgpuDevice,
                    src_delta: &WgpuBuffer<$ty>,
                    row_ids: &WgpuBuffer<u32>,
                    row_weights: &WgpuBuffer<f32>,
                    active_count: &WgpuBuffer<u32>,
                    dst: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    hidden: usize,
                    scale: f32,
                ) -> Result<()> {
                    if !scale.is_finite() {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: format!("scatter_add_weighted_scaled_rows scale must be finite, got {scale}"),
                        });
                    }
                    ensure_f16::<$ty>(device, "scatter_add_weighted_scaled_rows")?;
                    validate_gather_scatter_rows(
                        src_delta.len(), row_ids.len(), Some(row_weights.len()),
                        active_count.len(), dst.len(), max_rows, hidden,
                        "scatter_add_weighted_scaled_rows",
                    )?;
                    if max_rows == 0 || hidden == 0 {
                        return Ok(());
                    }
                    if dst.raw() == src_delta.raw()
                        || dst.raw() == row_ids.raw()
                        || dst.raw() == row_weights.raw()
                        || dst.raw() == active_count.raw()
                    {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "scatter_add_weighted_scaled_rows dst must not alias inputs".to_owned(),
                        });
                    }
                    let meta = RowMeta {
                        max_rows: to_u32(max_rows, "scatter max_rows")?,
                        hidden: to_u32(hidden, "scatter hidden")?,
                        scale,
                        _pad1: 0,
                    };
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::MohRouterWeights);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<ScatterAddRowsKernel>(), TypeId::of::<$ty>(), 0),
                        "hephaestus-scatter-add-weighted-rows",
                        bgl,
                        scatter_add_weighted_rows_shader::<$ty>,
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::MohRouterWeights,
                        "hephaestus-scatter-add-weighted-rows-bg",
                        &[
                            (u_buf, u_size),
                            (src_delta.raw(), None),
                            (row_ids.raw(), None),
                            (row_weights.raw(), None),
                            (active_count.raw(), None),
                            (dst.raw(), None),
                        ],
                        cacheable,
                    );
                    let wy = to_u32(max_rows, "scatter wy")?;
                    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
                    if wy > max_wg {
                        return Err(HephaestusError::DispatchFailed {
                            message: format!("scatter_add_weighted_scaled_rows wy ({wy}) exceeds limit ({max_wg})"),
                        });
                    }
                    device.submit_pass_or_batch_retained(
                        "hephaestus-scatter-add-weighted-rows",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(1, wy, 1);
                        },
                    )
                }
            }

            impl RowIndexedDecodeOps<WgpuDevice, $ty> for WgpuRowIndexedDecodeOps {
                fn flash_decode_row_indexed_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    k_cache: &WgpuBuffer<$ty>,
                    v_cache: &WgpuBuffer<$ty>,
                    head_weights: &WgpuBuffer<$ty>,
                    row_ids: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    hm_cfg: HeadMaskedFlashDecodeConfig,
                    head_masked: bool,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "flash_decode_row_indexed")?;
                    check_storage_count(device, 7, "flash_decode_row_indexed")?;
                    validate_flash_decode_row_indexed(
                        q.len(), k_cache.len(), v_cache.len(), head_weights.len(),
                        row_ids.len(), active_count.len(), out.len(), max_rows, hm_cfg, head_masked,
                    )?;
                    if out.aliases(q)
                        || out.aliases(k_cache)
                        || out.aliases(v_cache)
                        || out.aliases(head_weights)
                        || out.raw() == row_ids.raw()
                        || out.raw() == active_count.raw()
                    {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "flash_decode_row_indexed out must not alias inputs".to_string(),
                        });
                    }
                    if max_rows == 0 {
                        return Ok(());
                    }
                    if hm_cfg.base.d_head > 256 {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: format!("flash_decode_row_indexed d_head ({}) > 256", hm_cfg.base.d_head),
                        });
                    }
                    let cfg = hm_cfg.base;
                    let (r_win, r_sink) = if hm_cfg.routed_window_size.is_some() {
                        (hm_cfg.routed_window_size, hm_cfg.routed_sink_tokens)
                    } else {
                        (cfg.window_size, cfg.num_sink_tokens)
                    };
                    let meta = FdRowMeta {
                        batch: to_u32(cfg.batch, "fd batch")?,
                        n_q: to_u32(cfg.n_q, "fd n_q")?,
                        n_kv: to_u32(cfg.n_kv, "fd n_kv")?,
                        d_head: to_u32(cfg.d_head, "fd d_head")?,
                        kv_stride: to_u32(cfg.kv_stride, "fd kv_stride")?,
                        kv_len: to_u32(cfg.kv_len, "fd kv_len")?,
                        max_rows: to_u32(max_rows, "fd max_rows")?,
                        head_masked: u32::from(head_masked),
                        shared_window_size: to_u32(cfg.window_size.unwrap_or(0), "fd s_win")?,
                        shared_sink_tokens: to_u32(cfg.num_sink_tokens, "fd s_sink")?,
                        shared_has_window: u32::from(cfg.window_size.is_some()),
                        routed_window_size: to_u32(r_win.unwrap_or(0), "fd r_win")?,
                        routed_sink_tokens: to_u32(r_sink, "fd r_sink")?,
                        routed_has_window: u32::from(r_win.is_some()),
                        num_shared_kv_heads: to_u32(hm_cfg.num_shared_kv_heads, "fd sh_kv")?,
                        scale: cfg.scale,
                    };
                    let wx = to_u32(cfg.n_q, "fd n_q")?;
                    let wz = to_u32(max_rows, "fd max_rows")?;
                    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
                    if wx > max_wg || wz > max_wg {
                        return Err(HephaestusError::DispatchFailed {
                            message: format!(
                                "flash_decode_row_indexed grid ({wx}, 1, {wz}) exceeds limit ({max_wg})"
                            ),
                        });
                    }
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodePagedTwoTier);
                    let vec4_bytes = 4 * core::mem::size_of::<$ty>() as u64;
                    let use_vec4 = cfg.d_head > 0
                        && cfg.d_head <= 128
                        && cfg.d_head.is_multiple_of(4)
                        && supports_fixed_32_subgroups(device)
                        && q.raw().size().is_multiple_of(vec4_bytes)
                        && k_cache.raw().size().is_multiple_of(vec4_bytes)
                        && v_cache.raw().size().is_multiple_of(vec4_bytes)
                        && out.raw().size().is_multiple_of(vec4_bytes);
                    let pipeline = if use_vec4 {
                        try_cached_pipeline_with_layout(
                            device,
                            (TypeId::of::<FlashDecodeRowIndexedKernel>(), TypeId::of::<$ty>(), 1),
                            "hephaestus-flash-decode-row-indexed-vec4",
                            bgl,
                            flash_decode_row_indexed_vec4_shader::<$ty>,
                        )
                        .unwrap_or_else(|_| {
                            cached_pipeline_with_layout(
                                device,
                                (TypeId::of::<FlashDecodeRowIndexedKernel>(), TypeId::of::<$ty>(), 0),
                                "hephaestus-flash-decode-row-indexed",
                                bgl,
                                flash_decode_row_indexed_shader::<$ty>,
                            )
                        })
                    } else {
                        cached_pipeline_with_layout(
                            device,
                            (TypeId::of::<FlashDecodeRowIndexedKernel>(), TypeId::of::<$ty>(), 0),
                            "hephaestus-flash-decode-row-indexed",
                            bgl,
                            flash_decode_row_indexed_shader::<$ty>,
                        )
                    };
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::FlashDecodePagedTwoTier,
                        "hephaestus-flash-decode-row-indexed-bg",
                        &[
                            (u_buf, u_size),
                            (q.raw(), None),
                            (k_cache.raw(), None),
                            (v_cache.raw(), None),
                            (head_weights.raw(), None),
                            (row_ids.raw(), None),
                            (out.raw(), None),
                            (active_count.raw(), None),
                        ],
                        cacheable,
                    );
                    device.submit_pass_or_batch_retained(
                        "hephaestus-flash-decode-row-indexed",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(wx, 1, wz);
                        },
                    )
                }

                fn quant_matmul_active_rows_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    q_weights: &WgpuBuffer<u32>,
                    scales_biases: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    n: usize,
                    k: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    validate_quant_matmul_active_rows(
                        a.len(), q_weights.len(), scales_biases.len(), out.len(),
                        active_count.len(), max_rows, n, k, is_q8,
                    )?;
                    if is_q8 {
                        dispatch_q8_matmul_opt(device, a, q_weights, scales_biases, out, max_rows, n, k, Some(active_count))
                    } else {
                        dispatch_q4_matmul_opt(device, a, q_weights, scales_biases, out, max_rows, n, k, Some(active_count))
                    }
                }

                fn quant_matmul_head_masked_active_rows_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    q_weights: &WgpuBuffer<u32>,
                    scales_biases: &WgpuBuffer<u32>,
                    head_weights: &WgpuBuffer<$ty>,
                    active_count: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    n: usize,
                    k: usize,
                    n_heads: usize,
                    d_head: usize,
                    mask_output_heads: bool,
                    is_q8: bool,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "quant_matmul_head_masked_active_rows")?;
                    if active_count.len() < 4 {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "quant_matmul_head_masked_active_rows active_count length must be >= 4".to_owned(),
                        });
                    }
                    validate_quant_head_masked_active_rows(
                        is_q8, a.len(), q_weights.len(), scales_biases.len(), head_weights.len(),
                        out.len(), max_rows, n, k, n_heads, d_head, mask_output_heads,
                    )?;
                    dispatch_matmul_head_masked_opt(
                        device, a, q_weights, scales_biases, head_weights, out,
                        max_rows, n, k, n_heads, d_head, mask_output_heads, is_q8, Some(active_count),
                    )
                }

                fn quant_gate_up_swiglu_active_rows_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    gate_q: &WgpuBuffer<u32>,
                    gate_sb: &WgpuBuffer<u32>,
                    up_q: &WgpuBuffer<u32>,
                    up_sb: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    inter: usize,
                    hidden: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    validate_quant_gate_up_active_rows(
                        a.len(), gate_q.len(), gate_sb.len(), up_q.len(), up_sb.len(), out.len(),
                        active_count.len(), max_rows, inter, hidden, is_q8,
                    )?;
                    if is_q8 {
                        dispatch_q8_gate_up_swiglu_opt(device, a, gate_q, gate_sb, up_q, up_sb, out, max_rows, inter, hidden, Some(active_count))
                    } else {
                        dispatch_q4_gate_up_swiglu_opt(device, a, gate_q, gate_sb, up_q, up_sb, out, max_rows, inter, hidden, Some(active_count))
                    }
                }

                fn quant_moe_gate_up_swiglu_active_rows_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    expert_indices: &WgpuBuffer<u32>,
                    gate_q: &WgpuBuffer<u32>,
                    gate_sb: &WgpuBuffer<u32>,
                    up_q: &WgpuBuffer<u32>,
                    up_sb: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    num_experts: usize,
                    top_k: usize,
                    inter: usize,
                    hidden: usize,
                    is_q8: bool,
                ) -> Result<()> {
                    if active_count.len() < 4 {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "quant_moe_gate_up_swiglu_active_rows active_count length must be >= 4".to_owned(),
                        });
                    }
                    validate_moe_gate_up_active_rows(
                        is_q8, a.len(), expert_indices.len(), gate_q.len(), gate_sb.len(),
                        up_q.len(), up_sb.len(), out.len(), max_rows, num_experts, top_k, inter, hidden,
                    )?;
                    dispatch_moe_gate_up_swiglu_indexed_opt(
                        device, a, expert_indices, gate_q, gate_sb, up_q, up_sb, out,
                        max_rows, num_experts, top_k, inter, hidden, is_q8, Some(active_count),
                    )
                }

                fn quant_moe_down_reduce_active_rows_into(
                    &self,
                    device: &WgpuDevice,
                    mlp_in: &WgpuBuffer<$ty>,
                    expert_indices: &WgpuBuffer<u32>,
                    expert_weights: &WgpuBuffer<f32>,
                    down_q: &WgpuBuffer<u32>,
                    down_sb: &WgpuBuffer<u32>,
                    active_count: &WgpuBuffer<u32>,
                    out: &WgpuBuffer<$ty>,
                    max_rows: usize,
                    num_experts: usize,
                    top_k: usize,
                    hidden: usize,
                    inter: usize,
                    accumulate: bool,
                    is_q8: bool,
                ) -> Result<()> {
                    if active_count.len() < 4 {
                        return Err(HephaestusError::InvalidConfiguration {
                            message: "quant_moe_down_reduce_active_rows active_count length must be >= 4".to_owned(),
                        });
                    }
                    validate_moe_down_active_rows(
                        is_q8, mlp_in.len(), expert_indices.len(), expert_weights.len(),
                        down_q.len(), down_sb.len(), out.len(), max_rows, num_experts, top_k, hidden, inter,
                    )?;
                    dispatch_moe_down_reduce_indexed_opt(
                        device, mlp_in, expert_indices, expert_weights, down_q, down_sb, out,
                        max_rows, num_experts, top_k, hidden, inter, accumulate, is_q8, Some(active_count),
                    )
                }
            }
        )+
    };
}

#[cfg(test)]
mod shader_compile_tests {
    use super::*;
    use hephaestus_core::DevicePreference;

    #[test]
    fn row_indexed_vec4_shader_compiles_without_fallback() {
        let mut limits = WgpuDevice::default_device_limits();
        limits.max_storage_buffers_per_shader_stage = Some(10);
        limits.max_buffers_and_acceleration_structures_per_shader_stage = Some(11);
        let Ok(dev) =
            WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
                "hephaestus-ri-compile-test",
                DevicePreference::HighPerformance,
                &[DeviceFeature::Subgroups, DeviceFeature::ShaderF16],
                limits,
            )
        else {
            return;
        };
        let bgl = dev.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodePagedTwoTier);
        let has_f16 = dev.supports_device_feature(DeviceFeature::ShaderF16);
        try_cached_pipeline_with_layout(
            &dev,
            (
                TypeId::of::<FlashDecodeRowIndexedKernel>(),
                TypeId::of::<f32>(),
                0,
            ),
            "test-ri-scalar-f32",
            bgl,
            flash_decode_row_indexed_shader::<f32>,
        )
        .expect("f32 row-indexed scalar shader must compile cleanly");
        if has_f16 {
            try_cached_pipeline_with_layout(
                &dev,
                (
                    TypeId::of::<FlashDecodeRowIndexedKernel>(),
                    TypeId::of::<F16>(),
                    0,
                ),
                "test-ri-scalar-f16",
                bgl,
                flash_decode_row_indexed_shader::<F16>,
            )
            .expect("f16 row-indexed scalar shader must compile cleanly");
        }
        if !supports_fixed_32_subgroups(&dev) {
            return;
        }
        try_cached_pipeline_with_layout(
            &dev,
            (
                TypeId::of::<FlashDecodeRowIndexedKernel>(),
                TypeId::of::<f32>(),
                1,
            ),
            "test-ri-vec4-f32",
            bgl,
            flash_decode_row_indexed_vec4_shader::<f32>,
        )
        .expect("f32 row-indexed vec4 shader must compile cleanly");
        if has_f16 {
            try_cached_pipeline_with_layout(
                &dev,
                (
                    TypeId::of::<FlashDecodeRowIndexedKernel>(),
                    TypeId::of::<F16>(),
                    1,
                ),
                "test-ri-vec4-f16",
                bgl,
                flash_decode_row_indexed_vec4_shader::<F16>,
            )
            .expect("f16 row-indexed vec4 shader must compile cleanly");
        }
    }
}

impl_wgpu_sparse_depth_loop!(f32, F16);
