//! WGPU implementation of [`hephaestus_core::SparseRouterOps`].
//!
//! Runs pre-RMSNorm, linear gating, optional soft-cap (`tanh` clamped to avoid
//! Metal/Vulkan NaNs), Softmax/Sigmoid scoring, DeepSeek-V3 bias-shifted
//! deterministic top-K selection (lower slot index wins ties), and optional
//! MoH head-weight expansion completely on device with zero host syncs.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, MohHeadExpandConfig, Result,
    SparseRouterConfig, SparseRouterOps, SparseRouterScoreKind, Wgsl, validate_moh_router_config,
    validate_sparse_router_config,
};

use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SparseRouterMeta {
    rows: u32,
    hidden: u32,
    num_slots: u32,
    top_k: u32,
    score_kind: u32,
    has_pre_norm: u32,
    has_softcap: u32,
    norm_topk_prob: u32,
    norm_eps: f32,
    softcap: f32,
    routed_scale: f32,
    n_heads: u32,
    n_kv_heads: u32,
    num_shared_heads: u32,
    route_by_kv_group: u32,
    shared_weight_scale: f32,
}

const _: () = assert!(core::mem::size_of::<SparseRouterMeta>() == 64);

struct SparseRouterTopKKernel;
struct MohRouterWeightsKernel;

/// WGPU device marker implementing [`SparseRouterOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuSparseRouterOps;

fn router_common_wgsl<T: DialectScalar<Wgsl>>(
    expand_moh: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let out_bindings = if expand_moh {
        format!("@group(0) @binding(5) var<storage, read_write> out_head_weights: array<{ty}>;")
    } else {
        "@group(0) @binding(5) var<storage, read_write> out_indices: array<u32>;\n\
         @group(0) @binding(6) var<storage, read_write> out_weights: array<f32>;"
            .to_owned()
    };
    let sg_builtin = if use_subgroups && !fixed_32_sg {
        "\n    @builtin(subgroup_size) sg_size: u32,"
    } else {
        ""
    };
    let smem_reduce_fn = if use_subgroups && fixed_32_sg {
        ""
    } else {
        r"
var<workgroup> smem_red: array<f32, 32>;
fn wg_reduce_sum(val: f32, tid: u32) -> f32 {
    smem_red[tid] = val;
    workgroupBarrier();
    if (tid < 16u) { smem_red[tid] = smem_red[tid] + smem_red[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem_red[tid] = smem_red[tid] + smem_red[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem_red[tid] = smem_red[tid] + smem_red[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem_red[tid] = smem_red[tid] + smem_red[tid + 2u]; }
    workgroupBarrier();
    if (tid == 0u) { smem_red[0] = smem_red[0] + smem_red[1]; }
    workgroupBarrier();
    let total = smem_red[0];
    workgroupBarrier();
    return total;
}
"
    };
    let reduce_call = if use_subgroups && fixed_32_sg {
        "let sq_sum = subgroupAdd(local_sq);"
    } else if use_subgroups {
        "var sq_sum: f32 = 0.0;\n    if (sg_size == 32u) { sq_sum = subgroupAdd(local_sq); } else { sq_sum = wg_reduce_sum(local_sq, tid); }"
    } else {
        "let sq_sum = wg_reduce_sum(local_sq, tid);"
    };
    let dot_reduce_call = if use_subgroups && fixed_32_sg {
        "let full_dot = subgroupAdd(local_dot);"
    } else if use_subgroups {
        "var full_dot: f32 = 0.0;\n        if (sg_size == 32u) { full_dot = subgroupAdd(local_dot); } else { full_dot = wg_reduce_sum(local_dot, tid); }"
    } else {
        "let full_dot = wg_reduce_sum(local_dot, tid);"
    };
    let write_body = if expand_moh {
        format!(
            r"    if (tid == 0u) {{
        let hw_base = row * params.n_heads;
        for (var h: u32 = 0u; h < params.n_heads; h = h + 1u) {{
            out_head_weights[hw_base + h] = {ty}(0.0);
        }}
        let n_rep = params.n_heads / params.n_kv_heads;
        if (params.route_by_kv_group != 0u) {{
            for (var g: u32 = 0u; g < params.num_shared_heads; g = g + 1u) {{
                for (var r: u32 = 0u; r < n_rep; r = r + 1u) {{
                    out_head_weights[hw_base + g * n_rep + r] = {ty}(params.shared_weight_scale);
                }}
            }}
            for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {{
                let g = params.num_shared_heads + sel_idx[k_i];
                let w = {ty}(sel_prob[k_i] * inv_sel * params.routed_scale);
                for (var r: u32 = 0u; r < n_rep; r = r + 1u) {{
                    out_head_weights[hw_base + g * n_rep + r] = w;
                }}
            }}
        }} else {{
            for (var h: u32 = 0u; h < params.num_shared_heads; h = h + 1u) {{
                out_head_weights[hw_base + h] = {ty}(params.shared_weight_scale);
            }}
            for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {{
                let h = params.num_shared_heads + sel_idx[k_i];
                out_head_weights[hw_base + h] = {ty}(sel_prob[k_i] * inv_sel * params.routed_scale);
            }}
        }}
    }}"
        )
    } else {
        r"    if (tid == 0u) {
        let out_base = row * params.top_k;
        for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {
            out_indices[out_base + k_i] = sel_idx[k_i];
            out_weights[out_base + k_i] = sel_prob[k_i] * inv_sel * params.routed_scale;
        }
    }"
        .to_owned()
    };

    format!(
        r#"{prelude}
struct SparseRouterMeta {{
    rows: u32,
    hidden: u32,
    num_slots: u32,
    top_k: u32,
    score_kind: u32,
    has_pre_norm: u32,
    has_softcap: u32,
    norm_topk_prob: u32,
    norm_eps: f32,
    softcap: f32,
    routed_scale: f32,
    n_heads: u32,
    n_kv_heads: u32,
    num_shared_heads: u32,
    route_by_kv_group: u32,
    shared_weight_scale: f32,
}}

@group(0) @binding(0) var<uniform> params: SparseRouterMeta;
@group(0) @binding(1) var<storage, read> x: array<{ty}>;
@group(0) @binding(2) var<storage, read> pre_norm_w: array<{ty}>;
@group(0) @binding(3) var<storage, read> gate_w: array<f32>;
@group(0) @binding(4) var<storage, read> lb_bias: array<f32>;
{out_bindings}

var<workgroup> logits_sm: array<f32, 256>;
var<workgroup> probs_sm: array<f32, 256>;
var<workgroup> picked_sm: array<u32, 256>;
var<workgroup> sel_idx: array<u32, 256>;
var<workgroup> sel_prob: array<f32, 256>;
var<workgroup> inv_sel_sm: f32;
{smem_reduce_fn}
@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let row = wid.x;
    if (row >= params.rows) {{ return; }}
    let tid = lid.x;
    let x_base = row * params.hidden;

    var inv_rms: f32 = 1.0;
    if (params.has_pre_norm != 0u) {{
        var local_sq: f32 = 0.0;
        for (var c: u32 = tid; c < params.hidden; c = c + 32u) {{
            let v = f32(x[x_base + c]);
            local_sq = fma(v, v, local_sq);
        }}
        {reduce_call}
        inv_rms = inverseSqrt(sq_sum / f32(params.hidden) + params.norm_eps);
    }}

    for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
        let w_base = s * params.hidden;
        var local_dot: f32 = 0.0;
        for (var c: u32 = tid; c < params.hidden; c = c + 32u) {{
            var xv = f32(x[x_base + c]);
            if (params.has_pre_norm != 0u) {{
                xv = xv * inv_rms * f32(pre_norm_w[c]);
            }}
            local_dot = fma(xv, gate_w[w_base + c], local_dot);
        }}
        {dot_reduce_call}
        if (tid == 0u) {{
            var acc = full_dot;
            if (params.has_softcap != 0u) {{
                let scaled = clamp(acc / params.softcap, -20.0, 20.0);
                acc = params.softcap * tanh(scaled);
            }}
            logits_sm[s] = acc;
            picked_sm[s] = 0u;
        }}
    }}
    workgroupBarrier();

    if (tid == 0u) {{
        if (params.score_kind == 0u) {{
            var max_l: f32 = -3.402823466e38;
            var has_max: bool = false;
            for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
                if (!has_max || logits_sm[s] > max_l) {{ max_l = logits_sm[s]; has_max = true; }}
            }}
            var sum_e: f32 = 0.0;
            for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
                let diff = logits_sm[s] - max_l;
                let e = select(exp(clamp(diff, -88.0, 0.0)), 0.0, !has_max || (max_l - max_l != 0.0) || (diff != diff));
                probs_sm[s] = e;
                sum_e = sum_e + e;
            }}
            let inv_e = select(1.0 / sum_e, 0.0, sum_e <= 0.0);
            for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
                probs_sm[s] = probs_sm[s] * inv_e;
            }}
        }} else {{
            for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
                let lg = logits_sm[s];
                let e = exp(-abs(lg));
                probs_sm[s] = select(e / (1.0 + e), 1.0 / (1.0 + e), lg >= 0.0);
            }}
        }}

        var sum_sel: f32 = 0.0;
        for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {{
            var best_s: u32 = 0u;
            var best_score: f32 = -3.402823466e38;
            var found: bool = false;
            for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
                if (picked_sm[s] != 0u) {{ continue; }}
                let sc = probs_sm[s] + lb_bias[s];
                if (!found || sc > best_score) {{
                    best_score = sc;
                    best_s = s;
                    found = true;
                }}
            }}
            picked_sm[best_s] = 1u;
            sel_idx[k_i] = best_s;
            let p = probs_sm[best_s];
            sel_prob[k_i] = p;
            sum_sel = sum_sel + p;
        }}
        if (params.norm_topk_prob != 0u) {{
            inv_sel_sm = select(1.0 / sum_sel, 0.0, sum_sel <= 0.0);
        }} else {{
            inv_sel_sm = 1.0;
        }}
    }}
    workgroupBarrier();
    let inv_sel = inv_sel_sm;
{write_body}
}}
"#
    )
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

fn router_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    expand_moh: bool,
    layout_kind: DynamicLayoutKind,
) -> wgpu::ComputePipeline {
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let marker = if expand_moh {
        TypeId::of::<MohRouterWeightsKernel>()
    } else {
        TypeId::of::<SparseRouterTopKKernel>()
    };
    let fixed_32_sg = device.has_fixed_32_subgroups();
    if device.supports_device_feature(DeviceFeature::Subgroups) {
        let mode = if fixed_32_sg { 2 } else { 1 };
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), mode),
            "hephaestus-sparse-router-sg",
            bgl,
            || router_common_wgsl::<T>(expand_moh, true, fixed_32_sg),
        ) {
            return p;
        }
    }
    cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), 0),
        "hephaestus-sparse-router",
        bgl,
        || router_common_wgsl::<T>(expand_moh, false, false),
    )
}

fn build_meta(
    cfg: SparseRouterConfig,
    moh: Option<MohHeadExpandConfig>,
) -> Result<SparseRouterMeta> {
    let (n_heads, n_kv_heads, num_shared_heads, route_by_kv_group, shared_weight_scale) = match moh
    {
        Some(m) => (
            to_u32(m.n_heads, "moh_router n_heads")?,
            to_u32(m.n_kv_heads, "moh_router n_kv_heads")?,
            to_u32(m.num_shared_heads, "moh_router num_shared_heads")?,
            u32::from(m.route_by_kv_group),
            m.shared_weight_scale,
        ),
        None => (0, 0, 0, 0, 0.0),
    };
    Ok(SparseRouterMeta {
        rows: to_u32(cfg.rows, "sparse_router rows")?,
        hidden: to_u32(cfg.hidden, "sparse_router hidden")?,
        num_slots: to_u32(cfg.num_slots, "sparse_router num_slots")?,
        top_k: to_u32(cfg.top_k, "sparse_router top_k")?,
        score_kind: match cfg.score_kind {
            SparseRouterScoreKind::Softmax => 0,
            SparseRouterScoreKind::Sigmoid => 1,
        },
        has_pre_norm: u32::from(cfg.has_pre_norm),
        has_softcap: u32::from(cfg.logit_softcap.is_some()),
        norm_topk_prob: u32::from(cfg.norm_topk_prob),
        norm_eps: cfg.norm_eps,
        softcap: cfg.logit_softcap.unwrap_or(1.0),
        routed_scale: cfg.routed_scale,
        n_heads,
        n_kv_heads,
        num_shared_heads,
        route_by_kv_group,
        shared_weight_scale,
    })
}

fn check_grid(device: &WgpuDevice, rows: usize, op: &str) -> Result<u32> {
    let wg_x = to_u32(rows, op)?;
    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
    if wg_x > max_wg {
        return Err(HephaestusError::DispatchFailed {
            message: format!("{op} grid ({wg_x}, 1, 1) exceeds {max_wg}"),
        });
    }
    Ok(wg_x)
}

fn check_storage_limits(
    device: &WgpuDevice,
    required_buffers: u32,
    sizes: &[u64],
    op: &str,
) -> Result<()> {
    let limits = device.cached_limits();
    if limits.max_storage_buffers_per_shader_stage < required_buffers {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "{op} requires {required_buffers} storage buffers per stage, device limit is {}",
                limits.max_storage_buffers_per_shader_stage
            ),
        });
    }
    let max_bind = limits.max_storage_buffer_binding_size;
    for &sz in sizes {
        if sz > max_bind {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "{op} storage buffer ({sz} bytes) exceeds max_storage_buffer_binding_size ({max_bind} bytes)"
                ),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_sparse_router_topk<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    pre_norm_weight: &WgpuBuffer<T>,
    gate_w: &WgpuBuffer<f32>,
    load_balance_bias: &WgpuBuffer<f32>,
    out_indices: &WgpuBuffer<u32>,
    out_weights: &WgpuBuffer<f32>,
    cfg: SparseRouterConfig,
) -> Result<()> {
    ensure_f16::<T>(device, "sparse_router_topk")?;
    validate_sparse_router_config(
        x.len(),
        pre_norm_weight.len(),
        gate_w.len(),
        load_balance_bias.len(),
        out_indices.len(),
        out_weights.len(),
        cfg,
    )?;
    if out_indices.raw() == gate_w.raw()
        || out_indices.raw() == load_balance_bias.raw()
        || out_weights.raw() == gate_w.raw()
        || out_weights.raw() == load_balance_bias.raw()
        || out_indices.raw() == out_weights.raw()
        || out_indices.raw() == x.raw()
        || out_weights.raw() == x.raw()
        || out_indices.raw() == pre_norm_weight.raw()
        || out_weights.raw() == pre_norm_weight.raw()
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "sparse_router_topk outputs must not alias inputs or each other".to_owned(),
        });
    }
    if cfg.rows == 0 || cfg.top_k == 0 {
        return Ok(());
    }
    let wg_x = check_grid(device, cfg.rows, "sparse_router_topk")?;
    check_storage_limits(
        device,
        6,
        &[
            x.raw().size(),
            pre_norm_weight.raw().size(),
            gate_w.raw().size(),
            load_balance_bias.raw().size(),
            out_indices.raw().size(),
            out_weights.raw().size(),
        ],
        "sparse_router_topk",
    )?;
    let meta = build_meta(cfg, None)?;
    let pipeline = router_pipeline::<T>(device, false, DynamicLayoutKind::SparseRouterTopK);
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bg = device.cached_dynamic_bind_group(
        DynamicLayoutKind::SparseRouterTopK,
        "hephaestus-sparse-router-topk-bg",
        &[
            (u_buf, u_size),
            (x.raw(), None),
            (pre_norm_weight.raw(), None),
            (gate_w.raw(), None),
            (load_balance_bias.raw(), None),
            (out_indices.raw(), None),
            (out_weights.raw(), None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-sparse-router-topk",
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wg_x, 1, 1);
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moh_router_weights<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    pre_norm_weight: &WgpuBuffer<T>,
    gate_w: &WgpuBuffer<f32>,
    load_balance_bias: &WgpuBuffer<f32>,
    out_head_weights: &WgpuBuffer<T>,
    router_cfg: SparseRouterConfig,
    moh_cfg: MohHeadExpandConfig,
) -> Result<()> {
    ensure_f16::<T>(device, "moh_router_weights")?;
    validate_moh_router_config(
        x.len(),
        pre_norm_weight.len(),
        gate_w.len(),
        load_balance_bias.len(),
        out_head_weights.len(),
        router_cfg,
        moh_cfg,
    )?;
    if out_head_weights.aliases(x)
        || out_head_weights.aliases(pre_norm_weight)
        || out_head_weights.raw() == gate_w.raw()
        || out_head_weights.raw() == load_balance_bias.raw()
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "moh_router_weights output must not alias inputs".to_owned(),
        });
    }
    if router_cfg.rows == 0 {
        return Ok(());
    }
    let wg_x = check_grid(device, router_cfg.rows, "moh_router_weights")?;
    check_storage_limits(
        device,
        5,
        &[
            x.raw().size(),
            pre_norm_weight.raw().size(),
            gate_w.raw().size(),
            load_balance_bias.raw().size(),
            out_head_weights.raw().size(),
        ],
        "moh_router_weights",
    )?;
    let meta = build_meta(router_cfg, Some(moh_cfg))?;
    let pipeline = router_pipeline::<T>(device, true, DynamicLayoutKind::MohRouterWeights);
    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
    let bg = device.cached_dynamic_bind_group(
        DynamicLayoutKind::MohRouterWeights,
        "hephaestus-moh-router-weights-bg",
        &[
            (u_buf, u_size),
            (x.raw(), None),
            (pre_norm_weight.raw(), None),
            (gate_w.raw(), None),
            (load_balance_bias.raw(), None),
            (out_head_weights.raw(), None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-moh-router-weights",
        u_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(wg_x, 1, 1);
        },
    )
}

macro_rules! impl_wgpu_sparse_router {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SparseRouterOps<WgpuDevice, $ty> for WgpuSparseRouterOps {
                fn sparse_router_topk_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    pre_norm_weight: &WgpuBuffer<$ty>,
                    gate_w: &WgpuBuffer<f32>,
                    load_balance_bias: &WgpuBuffer<f32>,
                    out_indices: &WgpuBuffer<u32>,
                    out_weights: &WgpuBuffer<f32>,
                    cfg: SparseRouterConfig,
                ) -> Result<()> {
                    dispatch_sparse_router_topk(
                        device,
                        x,
                        pre_norm_weight,
                        gate_w,
                        load_balance_bias,
                        out_indices,
                        out_weights,
                        cfg,
                    )
                }

                fn moh_router_weights_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    pre_norm_weight: &WgpuBuffer<$ty>,
                    gate_w: &WgpuBuffer<f32>,
                    load_balance_bias: &WgpuBuffer<f32>,
                    out_head_weights: &WgpuBuffer<$ty>,
                    router_cfg: SparseRouterConfig,
                    moh_cfg: MohHeadExpandConfig,
                ) -> Result<()> {
                    dispatch_moh_router_weights(
                        device,
                        x,
                        pre_norm_weight,
                        gate_w,
                        load_balance_bias,
                        out_head_weights,
                        router_cfg,
                        moh_cfg,
                    )
                }
            }
        )+
    };
}

impl_wgpu_sparse_router!(f32, F16);
