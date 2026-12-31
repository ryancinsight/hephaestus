//! Indexed quantized sparse MoE kernels and head-masked quantized matmul kernels.
//!
//! Supports both `Q4Group64` and `Q8Group64` with `f32` and `eunomia::F16` activations:
//! - `moe_gate_up_swiglu_indexed`: reads `expert_indices[row * top_k + k_slot]` on device
//!   across stacked expert slabs with zero host roundtrips.
//! - `moe_down_reduce_indexed`: reads `expert_indices` + `expert_weights` on device,
//!   skips zero-weight slots, and accumulates weighted expert outputs in `f32`.
//! - `matmul_head_masked`: skips entire output-head `K`-loops (`q_only`) or entire
//!   input-head weight chunks (`o_proj`) when `head_weights == 0.0`.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, Result, Wgsl,
    validate_head_masked_quant_matmul_shapes, validate_moe_down_reduce_indexed_shapes,
    validate_moe_gate_up_swiglu_indexed_shapes,
};

use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MoeQuantMeta {
    m: u32,
    n: u32,
    k: u32,
    num_experts: u32,
    top_k: u32,
    accumulate: u32,
    n_heads: u32,
    d_head: u32,
}

const _: () = assert!(core::mem::size_of::<MoeQuantMeta>() == 32);

struct MoeGateUpKernel;
struct MoeGateUpGroupedKernel;
struct MoeDownReduceKernel;
struct MoeDownReduceGroupedKernel;
struct QuantMatmulHeadMaskedKernel;
struct ZeroActiveRowsKernel;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ZeroRowsMeta {
    max_rows: u32,
    n: u32,
    _pad0: u32,
    _pad1: u32,
}

const GROUPED_MAX_M: usize = 8;
const GROUPED_MAX_EXPERTS: usize = 32;
const GROUPED_MAX_SLOTS: usize = 64;

fn use_grouped_moe(m: usize, num_experts: usize, top_k: usize) -> bool {
    (2..=GROUPED_MAX_M).contains(&m)
        && num_experts <= GROUPED_MAX_EXPERTS
        && m.saturating_mul(top_k) <= GROUPED_MAX_SLOTS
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

/// WGSL helper computing `(dot_val, sum_a)` over one chunk (Q4 = 32 weights, Q8 = 16 weights).
mod shaders;
use shaders::{
    matmul_head_masked_shader, moe_down_reduce_grouped_shader, moe_down_reduce_shader,
    moe_gate_up_swiglu_grouped_shader, moe_gate_up_swiglu_shader, zero_active_rows_shader,
};
fn pick_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    marker: TypeId,
    cfg_bits: u32,
    layout: DynamicLayoutKind,
    label: &'static str,
    build: impl Fn(bool, bool) -> String,
) -> wgpu::ComputePipeline {
    let bgl = device.dynamic_bind_group_layout(layout);
    let fixed_32_sg = device.has_fixed_32_subgroups();
    if device.supports_device_feature(DeviceFeature::Subgroups) {
        let mode = if fixed_32_sg { 2 } else { 1 };
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), (cfg_bits << 2) | mode),
            label,
            bgl,
            || build(true, fixed_32_sg),
        ) {
            return p;
        }
    }
    cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), cfg_bits << 2),
        label,
        bgl,
        || build(false, false),
    )
}

fn check_grid_3d(device: &WgpuDevice, wx: u32, wy: u32, wz: u32, label: &str) -> Result<()> {
    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
    if wx > max_wg || wy > max_wg || wz > max_wg {
        return Err(HephaestusError::DispatchFailed {
            message: format!("{label} grid ({wx}, {wy}, {wz}) exceeds {max_wg}"),
        });
    }
    Ok(())
}

fn check_storage_limits(
    device: &WgpuDevice,
    required_buffers: u32,
    sizes: &[u64],
    label: &str,
) -> Result<()> {
    let limits = device.cached_limits();
    if limits.max_storage_buffers_per_shader_stage < required_buffers {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "{label} requires {required_buffers} storage buffers per stage, device limit is {}",
                limits.max_storage_buffers_per_shader_stage
            ),
        });
    }
    let max_bind = limits.max_storage_buffer_binding_size;
    for &sz in sizes {
        if sz > max_bind {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "{label} storage buffer ({sz} bytes) exceeds max_storage_buffer_binding_size ({max_bind} bytes)"
                ),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_gate_up_swiglu_indexed<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    is_q8: bool,
    a: &WgpuBuffer<T>,
    expert_indices: &WgpuBuffer<u32>,
    gate_q: &WgpuBuffer<u32>,
    gate_sb: &WgpuBuffer<u32>,
    up_q: &WgpuBuffer<u32>,
    up_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    dispatch_moe_gate_up_swiglu_indexed_opt(
        device,
        a,
        expert_indices,
        gate_q,
        gate_sb,
        up_q,
        up_sb,
        out,
        m,
        num_experts,
        top_k,
        n,
        k,
        is_q8,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_gate_up_swiglu_indexed_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    expert_indices: &WgpuBuffer<u32>,
    gate_q: &WgpuBuffer<u32>,
    gate_sb: &WgpuBuffer<u32>,
    up_q: &WgpuBuffer<u32>,
    up_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
    is_q8: bool,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    let label = if is_q8 {
        "q8_moe_gate_up_swiglu"
    } else {
        "q4_moe_gate_up_swiglu"
    };
    ensure_f16::<T>(device, label)?;
    validate_moe_gate_up_swiglu_indexed_shapes(
        is_q8,
        a.len(),
        expert_indices.len(),
        gate_q.len(),
        gate_sb.len(),
        up_q.len(),
        up_sb.len(),
        out.len(),
        m,
        num_experts,
        top_k,
        n,
        k,
    )?;
    if out.aliases(a)
        || out.raw() == expert_indices.raw()
        || out.raw() == gate_q.raw()
        || out.raw() == gate_sb.raw()
        || out.raw() == up_q.raw()
        || out.raw() == up_sb.raw()
        || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw())
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("{label} output must not alias inputs"),
        });
    }
    if m == 0 || top_k == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let has_active_count = indirect_active_count.is_some();
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("{label} active_count buffer must have len >= 4"),
        });
    }
    let grouped = use_grouped_moe(m, num_experts, top_k);
    let wx = to_u32(n.div_ceil(4), label)?;
    let (wy, wz) = if grouped {
        (to_u32(num_experts, label)?, 1)
    } else {
        (to_u32(m, label)?, to_u32(top_k, label)?)
    };
    check_grid_3d(device, wx, wy, wz, label)?;
    let required_buffers = if has_active_count { 8 } else { 7 };
    let mut sizes = vec![
        a.raw().size(),
        expert_indices.raw().size(),
        gate_q.raw().size(),
        gate_sb.raw().size(),
        up_q.raw().size(),
        up_sb.raw().size(),
        out.raw().size(),
    ];
    if let Some(active_count) = indirect_active_count {
        sizes.push(active_count.raw().size());
    }
    check_storage_limits(device, required_buffers, &sizes, label)?;
    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::MohRouterMlpWeights
    } else {
        DynamicLayoutKind::MoeGateUpSwiGluIndexed
    };
    let cfg_bits = u32::from(is_q8) | (u32::from(has_active_count) << 1);
    let pipeline = if grouped {
        pick_pipeline::<T>(
            device,
            TypeId::of::<MoeGateUpGroupedKernel>(),
            cfg_bits,
            layout_kind,
            "hephaestus-moe-gate-up-swiglu-grouped",
            |sg, f32sg| {
                moe_gate_up_swiglu_grouped_shader::<T>(is_q8, is_f16, sg, f32sg, has_active_count)
            },
        )
    } else {
        pick_pipeline::<T>(
            device,
            TypeId::of::<MoeGateUpKernel>(),
            cfg_bits,
            layout_kind,
            "hephaestus-moe-gate-up-swiglu",
            |sg, f32sg| moe_gate_up_swiglu_shader::<T>(is_q8, is_f16, sg, f32sg, has_active_count),
        )
    };
    let meta = MoeQuantMeta {
        m: to_u32(m, label)?,
        n: to_u32(n, label)?,
        k: to_u32(k, label)?,
        num_experts: to_u32(num_experts, label)?,
        top_k: to_u32(top_k, label)?,
        accumulate: 0,
        n_heads: 0,
        d_head: 0,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bg = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-moe-gate-up-active-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (expert_indices.raw(), None),
                (gate_q.raw(), None),
                (gate_sb.raw(), None),
                (up_q.raw(), None),
                (up_sb.raw(), None),
                (active_count.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-moe-gate-up-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (expert_indices.raw(), None),
                (gate_q.raw(), None),
                (gate_sb.raw(), None),
                (up_q.raw(), None),
                (up_sb.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(label, u_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wx, wy, wz);
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_down_reduce_indexed<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    is_q8: bool,
    mlp_in: &WgpuBuffer<T>,
    expert_indices: &WgpuBuffer<u32>,
    expert_weights: &WgpuBuffer<f32>,
    down_q: &WgpuBuffer<u32>,
    down_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
    accumulate: bool,
) -> Result<()> {
    dispatch_moe_down_reduce_indexed_opt(
        device,
        mlp_in,
        expert_indices,
        expert_weights,
        down_q,
        down_sb,
        out,
        m,
        num_experts,
        top_k,
        n,
        k,
        accumulate,
        is_q8,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_moe_down_reduce_indexed_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    mlp_in: &WgpuBuffer<T>,
    expert_indices: &WgpuBuffer<u32>,
    expert_weights: &WgpuBuffer<f32>,
    down_q: &WgpuBuffer<u32>,
    down_sb: &WgpuBuffer<u32>,
    out: &WgpuBuffer<T>,
    m: usize,
    num_experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
    accumulate: bool,
    is_q8: bool,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    let label = if is_q8 {
        "q8_moe_down_reduce"
    } else {
        "q4_moe_down_reduce"
    };
    ensure_f16::<T>(device, label)?;
    validate_moe_down_reduce_indexed_shapes(
        is_q8,
        mlp_in.len(),
        expert_indices.len(),
        expert_weights.len(),
        down_q.len(),
        down_sb.len(),
        out.len(),
        m,
        num_experts,
        top_k,
        n,
        k,
    )?;
    if out.aliases(mlp_in)
        || out.raw() == expert_indices.raw()
        || out.raw() == expert_weights.raw()
        || out.raw() == down_q.raw()
        || out.raw() == down_sb.raw()
        || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw())
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("{label} output must not alias inputs"),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let has_active_count = indirect_active_count.is_some();
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("{label} active_count buffer must have len >= 4"),
        });
    }
    if top_k == 0 {
        if accumulate {
            return Ok(());
        }
        if let Some(active_count) = indirect_active_count {
            let wx = to_u32(n.div_ceil(64), label)?;
            let wy = to_u32(m, label)?;
            check_grid_3d(device, wx, wy, 1, label)?;
            let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::FlashDecodeMerge);
            let pipeline = cached_pipeline_with_layout(
                device,
                (TypeId::of::<ZeroActiveRowsKernel>(), TypeId::of::<T>(), 0),
                "hephaestus-moe-zero-active-rows",
                bgl,
                zero_active_rows_shader::<T>,
            );
            let meta = ZeroRowsMeta {
                max_rows: wy,
                n: to_u32(n, label)?,
                _pad0: 0,
                _pad1: 0,
            };
            let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
            let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
            let bg = device.cached_dynamic_bind_group(
                DynamicLayoutKind::FlashDecodeMerge,
                "hephaestus-moe-zero-active-rows-bg",
                &[
                    (u_buf, u_size),
                    (active_count.raw(), None),
                    (out.raw(), None),
                ],
                cacheable,
            );
            return device.submit_pass_or_batch_retained(
                "hephaestus-moe-zero-active-rows",
                u_binding.into_retained(),
                |pass| {
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[u_off]);
                    pass.dispatch_workgroups(wx, wy, 1);
                },
            );
        }
        return device.clear_buffer_zero(out);
    }
    let grouped = top_k > 0 && use_grouped_moe(m, num_experts, top_k);
    let wx = to_u32(n.div_ceil(4), label)?;
    let wy = if grouped { 1 } else { to_u32(m, label)? };
    check_grid_3d(device, wx, wy, 1, label)?;
    let required_buffers = if has_active_count { 7 } else { 6 };
    let mut sizes = vec![
        mlp_in.raw().size(),
        expert_indices.raw().size(),
        expert_weights.raw().size(),
        down_q.raw().size(),
        down_sb.raw().size(),
        out.raw().size(),
    ];
    if let Some(active_count) = indirect_active_count {
        sizes.push(active_count.raw().size());
    }
    check_storage_limits(device, required_buffers, &sizes, label)?;
    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::MoeGateUpSwiGluIndexed
    } else {
        DynamicLayoutKind::Q4GateUpSwiGlu
    };
    let cfg_bits = u32::from(is_q8) | (u32::from(has_active_count) << 1);
    let pipeline = if grouped {
        pick_pipeline::<T>(
            device,
            TypeId::of::<MoeDownReduceGroupedKernel>(),
            cfg_bits,
            layout_kind,
            "hephaestus-moe-down-reduce-grouped",
            |sg, f32sg| {
                moe_down_reduce_grouped_shader::<T>(is_q8, is_f16, sg, f32sg, has_active_count)
            },
        )
    } else {
        pick_pipeline::<T>(
            device,
            TypeId::of::<MoeDownReduceKernel>(),
            cfg_bits,
            layout_kind,
            "hephaestus-moe-down-reduce",
            |sg, f32sg| moe_down_reduce_shader::<T>(is_q8, is_f16, sg, f32sg, has_active_count),
        )
    };
    let meta = MoeQuantMeta {
        m: to_u32(m, label)?,
        n: to_u32(n, label)?,
        k: to_u32(k, label)?,
        num_experts: to_u32(num_experts, label)?,
        top_k: to_u32(top_k, label)?,
        accumulate: u32::from(accumulate),
        n_heads: 0,
        d_head: 0,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bg = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-moe-down-active-bg",
            &[
                (u_buf, u_size),
                (mlp_in.raw(), None),
                (expert_indices.raw(), None),
                (expert_weights.raw(), None),
                (down_q.raw(), None),
                (down_sb.raw(), None),
                (active_count.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-moe-down-bg",
            &[
                (u_buf, u_size),
                (mlp_in.raw(), None),
                (expert_indices.raw(), None),
                (expert_weights.raw(), None),
                (down_q.raw(), None),
                (down_sb.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(label, u_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wx, wy, 1);
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_matmul_head_masked<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    is_q8: bool,
    a: &WgpuBuffer<T>,
    q_weights: &WgpuBuffer<u32>,
    scales_biases: &WgpuBuffer<u32>,
    head_weights: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    n_heads: usize,
    d_head: usize,
    mask_output_heads: bool,
) -> Result<()> {
    dispatch_matmul_head_masked_opt(
        device,
        a,
        q_weights,
        scales_biases,
        head_weights,
        out,
        m,
        n,
        k,
        n_heads,
        d_head,
        mask_output_heads,
        is_q8,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_matmul_head_masked_opt<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    q_weights: &WgpuBuffer<u32>,
    scales_biases: &WgpuBuffer<u32>,
    head_weights: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    m: usize,
    n: usize,
    k: usize,
    n_heads: usize,
    d_head: usize,
    mask_output_heads: bool,
    is_q8: bool,
    indirect_active_count: Option<&WgpuBuffer<u32>>,
) -> Result<()> {
    let label = if is_q8 {
        "q8_matmul_head_masked"
    } else {
        "q4_matmul_head_masked"
    };
    ensure_f16::<T>(device, label)?;
    validate_head_masked_quant_matmul_shapes(
        is_q8,
        a.len(),
        q_weights.len(),
        scales_biases.len(),
        head_weights.len(),
        out.len(),
        m,
        n,
        k,
        n_heads,
        d_head,
        mask_output_heads,
    )?;
    if out.aliases(a)
        || out.aliases(head_weights)
        || out.raw() == q_weights.raw()
        || out.raw() == scales_biases.raw()
        || indirect_active_count.is_some_and(|ac| out.raw() == ac.raw())
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("{label} output must not alias inputs"),
        });
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let has_active_count = indirect_active_count.is_some();
    if let Some(active_count) = indirect_active_count
        && active_count.len() < 4
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("{label} active_count buffer must have len >= 4"),
        });
    }
    let m_tile: u32 = if m <= 1 { 1 } else { 4 };
    let wx = to_u32(n.div_ceil(8), label)?;
    let wy = to_u32(m.div_ceil(m_tile as usize), label)?;
    check_grid_3d(device, wx, wy, 1, label)?;
    let required_buffers = if has_active_count { 6 } else { 5 };
    let mut sizes = vec![
        a.raw().size(),
        q_weights.raw().size(),
        scales_biases.raw().size(),
        out.raw().size(),
        head_weights.raw().size(),
    ];
    if let Some(active_count) = indirect_active_count {
        sizes.push(active_count.raw().size());
    }
    check_storage_limits(device, required_buffers, &sizes, label)?;
    let is_f16 = TypeId::of::<T>() == TypeId::of::<F16>();
    let layout_kind = if has_active_count {
        DynamicLayoutKind::Q4GateUpSwiGlu
    } else {
        DynamicLayoutKind::FlashDecodePaged
    };
    let cfg_bits = u32::from(is_q8)
        | (u32::from(mask_output_heads) << 1)
        | (u32::from(has_active_count) << 2)
        | (m_tile << 3);
    let pipeline = pick_pipeline::<T>(
        device,
        TypeId::of::<QuantMatmulHeadMaskedKernel>(),
        cfg_bits,
        layout_kind,
        "hephaestus-quant-matmul-head-masked",
        |sg, f32sg| {
            matmul_head_masked_shader::<T>(
                is_q8,
                is_f16,
                mask_output_heads,
                sg,
                f32sg,
                m_tile,
                has_active_count,
            )
        },
    );
    let meta = MoeQuantMeta {
        m: to_u32(m, label)?,
        n: to_u32(n, label)?,
        k: to_u32(k, label)?,
        num_experts: 0,
        top_k: 0,
        accumulate: 0,
        n_heads: to_u32(n_heads, label)?,
        d_head: to_u32(d_head, label)?,
    };
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bg = if let Some(active_count) = indirect_active_count {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-quant-matmul-hm-active-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (q_weights.raw(), None),
                (scales_biases.raw(), None),
                (head_weights.raw(), None),
                (active_count.raw(), None),
                (out.raw(), None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-quant-matmul-hm-bg",
            &[
                (u_buf, u_size),
                (a.raw(), None),
                (q_weights.raw(), None),
                (scales_biases.raw(), None),
                (out.raw(), None),
                (head_weights.raw(), None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(label, u_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[u_off]);
        pass.dispatch_workgroups(wx, wy, 1);
    })
}
