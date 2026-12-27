//! WGPU implementation of [`hephaestus_core::SparseRouterMlpOps`].

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, MohHeadExpandConfig, Result,
    SPARSE_ROUTER_MAX_SLOTS, SparseRouterMlpConfig, SparseRouterMlpOps, SparseRouterScoreKind,
    Wgsl, validate_moh_router_mlp_config, validate_sparse_router_mlp_config,
};

use crate::application::pipeline::cached_pipeline_with_layout;
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// WGPU device marker implementing [`SparseRouterMlpOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuSparseRouterMlpOps;

struct SparseRouterMlpTopKKernel;
struct MohRouterMlpWeightsKernel;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SparseRouterMlpMeta {
    rows: u32,
    hidden: u32,
    mlp_hidden: u32,
    num_slots: u32,
    top_k: u32,
    score_kind: u32,
    has_pre_norm: u32,
    has_bias: u32,
    has_softcap: u32,
    norm_topk_prob: u32,
    norm_eps: f32,
    logit_softcap: f32,
    routed_scale: f32,
    norm_feature_weight: f32,
    n_heads: u32,
    n_kv_heads: u32,
    num_shared_heads: u32,
    route_by_kv_group: u32,
    shared_weight_scale: f32,
    _pad: u32,
}

const _: () = assert!(core::mem::size_of::<SparseRouterMlpMeta>() == 80);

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

fn router_mlp_wgsl<T: DialectScalar<Wgsl>>(expand_moh: bool) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let out_bindings = if expand_moh {
        format!("@group(0) @binding(8) var<storage, read_write> out_head_weights: array<{ty}>;")
    } else {
        "@group(0) @binding(8) var<storage, read_write> out_indices: array<u32>;\n\
         @group(0) @binding(9) var<storage, read_write> out_weights: array<f32>;"
            .to_owned()
    };
    let write_body = if expand_moh {
        format!(
            r"    let hw_base = row * params.n_heads;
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
            let w = sel_w[k_i] * inv_sel * params.routed_scale;
            for (var r: u32 = 0u; r < n_rep; r = r + 1u) {{
                out_head_weights[hw_base + g * n_rep + r] = {ty}(w);
            }}
        }}
    }} else {{
        for (var h: u32 = 0u; h < params.num_shared_heads; h = h + 1u) {{
            out_head_weights[hw_base + h] = {ty}(params.shared_weight_scale);
        }}
        for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {{
            let h = params.num_shared_heads + sel_idx[k_i];
            out_head_weights[hw_base + h] = {ty}(sel_w[k_i] * inv_sel * params.routed_scale);
        }}
    }}"
        )
    } else {
        r"    let r_base = row * params.top_k;
    for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {
        out_indices[r_base + k_i] = sel_idx[k_i];
        out_weights[r_base + k_i] = sel_w[k_i] * inv_sel * params.routed_scale;
    }"
        .to_owned()
    };
    format!(
        r"{prelude}
struct SparseRouterMlpMeta {{
    rows: u32,
    hidden: u32,
    mlp_hidden: u32,
    num_slots: u32,
    top_k: u32,
    score_kind: u32,
    has_pre_norm: u32,
    has_bias: u32,
    has_softcap: u32,
    norm_topk_prob: u32,
    norm_eps: f32,
    logit_softcap: f32,
    routed_scale: f32,
    norm_feature_weight: f32,
    n_heads: u32,
    n_kv_heads: u32,
    num_shared_heads: u32,
    route_by_kv_group: u32,
    shared_weight_scale: f32,
    _pad: u32,
}}
@group(0) @binding(0) var<uniform> params: SparseRouterMlpMeta;
@group(0) @binding(1) var<storage, read> x_in: array<{ty}>;
@group(0) @binding(2) var<storage, read> pre_norm_w: array<{ty}>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> b1: array<f32>;
@group(0) @binding(5) var<storage, read> w2: array<f32>;
@group(0) @binding(6) var<storage, read> b2: array<f32>;
@group(0) @binding(7) var<storage, read> lb_bias: array<f32>;
{out_bindings}

var<workgroup> hid_vals: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> logits: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> probs: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> picked: array<u32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> sel_idx: array<u32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> sel_w: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;

fn sigmoid_stable(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return 1.0 / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return e / (1.0 + e);
}}

@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {{
    let row = wid.x;
    if (row >= params.rows) {{
        return;
    }}
    let d = params.hidden;
    let rbase = row * d;
    var sq_sum: f32 = 0.0;
    for (var c: u32 = 0u; c < d; c = c + 1u) {{
        let v = f32(x_in[rbase + c]);
        sq_sum = sq_sum + v * v;
    }}
    let rms = sqrt(sq_sum / f32(d) + params.norm_eps);
    let inv_rms = select(0.0, 1.0 / rms, rms > 0.0);
    let norm_feat = select(0.0, params.norm_feature_weight * log(rms + params.norm_eps), params.norm_feature_weight != 0.0);

    for (var h: u32 = 0u; h < params.mlp_hidden; h = h + 1u) {{
        let wbase = h * d;
        var acc: f32 = 0.0;
        if (params.has_bias != 0u) {{
            acc = b1[h];
        }}
        for (var c: u32 = 0u; c < d; c = c + 1u) {{
            let xv = f32(x_in[rbase + c]);
            var nv = xv;
            if (params.has_pre_norm != 0u) {{
                nv = xv * inv_rms * f32(pre_norm_w[c]);
            }}
            acc = acc + nv * w1[wbase + c];
        }}
        hid_vals[h] = acc * sigmoid_stable(acc);
    }}

    var max_l: f32 = -1e38;
    for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
        let wbase = s * params.mlp_hidden;
        var acc: f32 = norm_feat;
        if (params.has_bias != 0u) {{
            acc = acc + b2[s];
        }}
        for (var h: u32 = 0u; h < params.mlp_hidden; h = h + 1u) {{
            acc = acc + hid_vals[h] * w2[wbase + h];
        }}
        if (params.has_softcap != 0u) {{
            let ratio = clamp(acc / params.logit_softcap, -20.0, 20.0);
            acc = params.logit_softcap * tanh(ratio);
        }}
        logits[s] = acc;
        max_l = max(max_l, acc);
        picked[s] = 0u;
    }}

    if (params.score_kind == 0u) {{
        var sum_e: f32 = 0.0;
        for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
            let e = exp(logits[s] - max_l);
            probs[s] = e;
            sum_e = sum_e + e;
        }}
        let inv = select(0.0, 1.0 / sum_e, sum_e > 0.0);
        for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
            probs[s] = probs[s] * inv;
        }}
    }} else {{
        for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
            probs[s] = sigmoid_stable(logits[s]);
        }}
    }}

    var sum_sel: f32 = 0.0;
    for (var k_i: u32 = 0u; k_i < params.top_k; k_i = k_i + 1u) {{
        var best_s: u32 = 0u;
        var best_sc: f32 = -1e38;
        var found: bool = false;
        for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
            if (picked[s] != 0u) {{
                continue;
            }}
            let sc = probs[s] + lb_bias[s];
            if (!found || sc > best_sc) {{
                best_sc = sc;
                best_s = s;
                found = true;
            }}
        }}
        picked[best_s] = 1u;
        sel_idx[k_i] = best_s;
        sel_w[k_i] = probs[best_s];
        sum_sel = sum_sel + probs[best_s];
    }}
    let inv_sel = select(1.0, select(0.0, 1.0 / sum_sel, sum_sel > 0.0), params.norm_topk_prob != 0u);
{write_body}
}}
"
    )
}

fn build_meta(
    cfg: SparseRouterMlpConfig,
    moh: Option<MohHeadExpandConfig>,
) -> Result<SparseRouterMlpMeta> {
    let base = cfg.base;
    let score_kind = match base.score_kind {
        SparseRouterScoreKind::Softmax => 0,
        SparseRouterScoreKind::Sigmoid => 1,
    };
    let (n_heads, n_kv_heads, num_shared_heads, route_by_kv_group, shared_weight_scale) = moh
        .map_or((0, 0, 0, 0, 0.0), |m| {
            (
                m.n_heads,
                m.n_kv_heads,
                m.num_shared_heads,
                usize::from(m.route_by_kv_group),
                m.shared_weight_scale,
            )
        });
    Ok(SparseRouterMlpMeta {
        rows: to_u32(base.rows, "mlp_router rows")?,
        hidden: to_u32(base.hidden, "mlp_router hidden")?,
        mlp_hidden: to_u32(cfg.mlp_hidden, "mlp_router mlp_hidden")?,
        num_slots: to_u32(base.num_slots, "mlp_router num_slots")?,
        top_k: to_u32(base.top_k, "mlp_router top_k")?,
        score_kind,
        has_pre_norm: u32::from(base.has_pre_norm),
        has_bias: u32::from(cfg.has_bias),
        has_softcap: u32::from(base.logit_softcap.is_some()),
        norm_topk_prob: u32::from(base.norm_topk_prob),
        norm_eps: base.norm_eps,
        logit_softcap: base.logit_softcap.unwrap_or(1.0),
        routed_scale: base.routed_scale,
        norm_feature_weight: cfg.norm_feature_weight,
        n_heads: to_u32(n_heads, "mlp_router n_heads")?,
        n_kv_heads: to_u32(n_kv_heads, "mlp_router n_kv_heads")?,
        num_shared_heads: to_u32(num_shared_heads, "mlp_router num_shared_heads")?,
        route_by_kv_group: to_u32(route_by_kv_group, "mlp_router route_by_kv_group")?,
        shared_weight_scale,
        _pad: 0,
    })
}

macro_rules! impl_wgpu_sparse_router_mlp {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl SparseRouterMlpOps<WgpuDevice, $ty> for WgpuSparseRouterMlpOps {
                fn sparse_router_mlp_topk_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    pre_norm_weight: &WgpuBuffer<$ty>,
                    w1: &WgpuBuffer<f32>,
                    b1: &WgpuBuffer<f32>,
                    w2: &WgpuBuffer<f32>,
                    b2: &WgpuBuffer<f32>,
                    load_balance_bias: &WgpuBuffer<f32>,
                    out_indices: &WgpuBuffer<u32>,
                    out_weights: &WgpuBuffer<f32>,
                    cfg: SparseRouterMlpConfig,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "sparse_router_mlp_topk")?;
                    let limit = device.limits().max_storage_buffers_per_shader_stage;
                    if limit < 9 {
                        return Err(HephaestusError::Unsupported {
                            message: format!("sparse_router_mlp_topk needs 9 storage buffers, limit is {limit}"),
                        });
                    }
                    validate_sparse_router_mlp_config(
                        x.len(), pre_norm_weight.len(), w1.len(), b1.len(), w2.len(), b2.len(),
                        load_balance_bias.len(), out_indices.len(), out_weights.len(), cfg,
                    )?;
                    if cfg.base.rows == 0 || cfg.base.top_k == 0 {
                        return Ok(());
                    }
                    let meta = build_meta(cfg, None)?;
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::SparseRouterMlpTopK);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<SparseRouterMlpTopKKernel>(), TypeId::of::<$ty>(), 0),
                        "hephaestus-sparse-router-mlp-topk",
                        bgl,
                        || router_mlp_wgsl::<$ty>(false),
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::SparseRouterMlpTopK,
                        "hephaestus-sparse-router-mlp-topk-bg",
                        &[
                            (u_buf, u_size),
                            (x.raw(), None), (pre_norm_weight.raw(), None),
                            (w1.raw(), None), (b1.raw(), None),
                            (w2.raw(), None), (b2.raw(), None),
                            (load_balance_bias.raw(), None),
                            (out_indices.raw(), None), (out_weights.raw(), None),
                        ],
                        cacheable,
                    );
                    let wg_x = to_u32(cfg.base.rows, "mlp_router wg_x")?;
                    device.submit_pass_or_batch_retained(
                        "hephaestus-sparse-router-mlp-topk",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(wg_x, 1, 1);
                        },
                    )
                }

                fn moh_router_mlp_weights_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    pre_norm_weight: &WgpuBuffer<$ty>,
                    w1: &WgpuBuffer<f32>,
                    b1: &WgpuBuffer<f32>,
                    w2: &WgpuBuffer<f32>,
                    b2: &WgpuBuffer<f32>,
                    load_balance_bias: &WgpuBuffer<f32>,
                    out_head_weights: &WgpuBuffer<$ty>,
                    cfg: SparseRouterMlpConfig,
                    moh_cfg: MohHeadExpandConfig,
                ) -> Result<()> {
                    ensure_f16::<$ty>(device, "moh_router_mlp_weights")?;
                    let limit = device.limits().max_storage_buffers_per_shader_stage;
                    if limit < 8 {
                        return Err(HephaestusError::Unsupported {
                            message: format!("moh_router_mlp_weights needs 8 storage buffers, limit is {limit}"),
                        });
                    }
                    validate_moh_router_mlp_config(
                        x.len(), pre_norm_weight.len(), w1.len(), b1.len(), w2.len(), b2.len(),
                        load_balance_bias.len(), out_head_weights.len(), cfg, moh_cfg,
                    )?;
                    if cfg.base.rows == 0 {
                        return Ok(());
                    }
                    let meta = build_meta(cfg, Some(moh_cfg))?;
                    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::MohRouterMlpWeights);
                    let pipeline = cached_pipeline_with_layout(
                        device,
                        (TypeId::of::<MohRouterMlpWeightsKernel>(), TypeId::of::<$ty>(), 0),
                        "hephaestus-moh-router-mlp-weights",
                        bgl,
                        || router_mlp_wgsl::<$ty>(true),
                    );
                    let u_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
                    let (u_buf, u_size, u_off, cacheable) = u_binding.dynamic_binding();
                    let bg = device.cached_dynamic_bind_group(
                        DynamicLayoutKind::MohRouterMlpWeights,
                        "hephaestus-moh-router-mlp-weights-bg",
                        &[
                            (u_buf, u_size),
                            (x.raw(), None), (pre_norm_weight.raw(), None),
                            (w1.raw(), None), (b1.raw(), None),
                            (w2.raw(), None), (b2.raw(), None),
                            (load_balance_bias.raw(), None),
                            (out_head_weights.raw(), None),
                        ],
                        cacheable,
                    );
                    let wg_x = to_u32(cfg.base.rows, "mlp_moh wg_x")?;
                    device.submit_pass_or_batch_retained(
                        "hephaestus-moh-router-mlp-weights",
                        u_binding.into_retained(),
                        |pass| {
                            pass.set_pipeline(&pipeline);
                            pass.set_bind_group(0, &bg, &[u_off]);
                            pass.dispatch_workgroups(wg_x, 1, 1);
                        },
                    )
                }
            }
        )+
    };
}

impl_wgpu_sparse_router_mlp!(f32, F16);
