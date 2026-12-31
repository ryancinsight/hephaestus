//! WGPU implementation of [`hephaestus_core::SparseRouterMlpOps`].

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, MohHeadExpandConfig, Result,
    SPARSE_ROUTER_MAX_SLOTS, SparseRouterMlpConfig, SparseRouterMlpOps, SparseRouterScoreKind,
    Wgsl, validate_moh_router_mlp_config, validate_sparse_router_mlp_config,
};

use crate::application::pipeline::{cached_pipeline_with_layout, try_cached_pipeline_with_layout};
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
// Workgroup shared memory budget: x_norm_sm (1024*4) + 6*MAX_SLOTS*4 + smem_sg (8*4)
// + smem_red (8*32*4 portable) + 2 scalars (8) must fit WGSL's 16,384 B minimum.
const _: () =
    assert!(1024 * 4 + 6 * SPARSE_ROUTER_MAX_SLOTS * 4 + 8 * 4 + 8 * 32 * 4 + 8 <= 16_384);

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

fn router_mlp_wgsl<T: DialectScalar<Wgsl>>(
    expand_moh: bool,
    use_subgroups: bool,
    fixed_32_sg: bool,
) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    let out_bindings = if expand_moh {
        format!("@group(0) @binding(8) var<storage, read_write> out_head_weights: array<{ty}>;")
    } else {
        "@group(0) @binding(8) var<storage, read_write> out_indices: array<u32>;\n\
         @group(0) @binding(9) var<storage, read_write> out_weights: array<f32>;"
            .to_owned()
    };
    let sg_builtin = "";
    let use_sg_add = use_subgroups && fixed_32_sg;
    let smem_reduce_fn = if use_sg_add {
        ""
    } else {
        r"
var<workgroup> smem_red: array<array<f32, 32>, 8>;
fn sg_reduce_sum(val: f32, tid: u32, sg: u32) -> f32 {
    smem_red[sg][tid] = val;
    workgroupBarrier();
    if (tid < 16u) { smem_red[sg][tid] = smem_red[sg][tid] + smem_red[sg][tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem_red[sg][tid] = smem_red[sg][tid] + smem_red[sg][tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem_red[sg][tid] = smem_red[sg][tid] + smem_red[sg][tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem_red[sg][tid] = smem_red[sg][tid] + smem_red[sg][tid + 2u]; }
    workgroupBarrier();
    if (tid == 0u) { smem_red[sg][0] = smem_red[sg][0] + smem_red[sg][1]; }
    workgroupBarrier();
    let total = smem_red[sg][0];
    workgroupBarrier();
    return total;
}
"
    };
    let reduce_expr = |out: &str, inp: &str| -> String {
        if use_sg_add {
            format!("let {out} = subgroupAdd({inp});")
        } else {
            format!("let {out} = sg_reduce_sum({inp}, tid, sg);")
        }
    };
    let red_sq = reduce_expr("sg_sq", "local_sq");
    let red_w1 = reduce_expr("full_w1", "local_w1");
    let red_w2 = reduce_expr("full_w2", "local_w2");

    let write_body = if expand_moh {
        format!(
            r"        let hw_base = row * params.n_heads;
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
        r"        let r_base = row * params.top_k;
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

var<workgroup> x_norm_sm: array<f32, 1024>;
var<workgroup> hid_vals: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> logits: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> probs: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> picked: array<u32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> sel_idx: array<u32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> sel_w: array<f32, {SPARSE_ROUTER_MAX_SLOTS}>;
var<workgroup> smem_sg: array<f32, 8>;
var<workgroup> smem_inv_rms: f32;
var<workgroup> smem_norm_feat: f32;
{smem_reduce_fn}
fn sigmoid_stable(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return 1.0 / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return e / (1.0 + e);
}}

@compute @workgroup_size(32, 8)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtin}
) {{
    let row = wid.x;
    if (row >= params.rows) {{
        return;
    }}
    let tid = lid.x;
    let sg = lid.y;
    let flat = sg * 32u + tid;
    let d = params.hidden;
    let rbase = row * d;
    let need_rms = (params.has_pre_norm != 0u) || (params.norm_feature_weight != 0.0);

    // Phase 1: Cooperative 256-thread RMS reduction.
    var local_sq: f32 = 0.0;
    if (need_rms) {{
        for (var c: u32 = flat; c < d; c = c + 256u) {{
            let v = f32(x_in[rbase + c]);
            local_sq = fma(v, v, local_sq);
        }}
    }}
    {red_sq}
    if (tid == 0u) {{
        smem_sg[sg] = sg_sq;
    }}
    workgroupBarrier();
    if (flat == 0u) {{
        if (need_rms) {{
            var sq_sum: f32 = 0.0;
            for (var s: u32 = 0u; s < 8u; s = s + 1u) {{
                sq_sum = sq_sum + smem_sg[s];
            }}
            let rms = sqrt(sq_sum / f32(d) + params.norm_eps);
            smem_inv_rms = select(0.0, 1.0 / rms, rms > 0.0);
            smem_norm_feat = select(
                0.0,
                params.norm_feature_weight * log(rms + params.norm_eps),
                params.norm_feature_weight != 0.0,
            );
        }} else {{
            smem_inv_rms = 1.0;
            smem_norm_feat = 0.0;
        }}
    }}
    workgroupBarrier();
    let inv_rms = smem_inv_rms;
    let norm_feat = smem_norm_feat;

    // Phase 2: Cache normalized input in workgroup memory when d <= 1024.
    let use_cached_x = d <= 1024u;
    if (use_cached_x) {{
        for (var c: u32 = flat; c < d; c = c + 256u) {{
            var nv = f32(x_in[rbase + c]);
            if (params.has_pre_norm != 0u) {{
                nv = nv * inv_rms * f32(pre_norm_w[c]);
            }}
            x_norm_sm[c] = nv;
        }}
    }}
    workgroupBarrier();

    // Phase 3: W1 GEMV + SiLU (8 hidden neurons per outer iteration, 32-lane dot).
    for (var h_base: u32 = 0u; h_base < params.mlp_hidden; h_base = h_base + 8u) {{
        let h = h_base + sg;
        var local_w1: f32 = 0.0;
        if (h < params.mlp_hidden) {{
            let wbase = h * d;
            if (use_cached_x) {{
                for (var c: u32 = tid; c < d; c = c + 32u) {{
                    local_w1 = fma(x_norm_sm[c], w1[wbase + c], local_w1);
                }}
            }} else {{
                for (var c: u32 = tid; c < d; c = c + 32u) {{
                    var nv = f32(x_in[rbase + c]);
                    if (params.has_pre_norm != 0u) {{
                        nv = nv * inv_rms * f32(pre_norm_w[c]);
                    }}
                    local_w1 = fma(nv, w1[wbase + c], local_w1);
                }}
            }}
        }}
        {red_w1}
        if (h < params.mlp_hidden && tid == 0u) {{
            var acc = full_w1;
            if (params.has_bias != 0u) {{
                acc = acc + b1[h];
            }}
            hid_vals[h] = acc * sigmoid_stable(acc);
        }}
    }}
    workgroupBarrier();

    // Phase 4: W2 GEMV + norm_feat + softcap (8 slots per outer iteration, 32-lane dot).
    for (var s_base: u32 = 0u; s_base < params.num_slots; s_base = s_base + 8u) {{
        let s = s_base + sg;
        var local_w2: f32 = 0.0;
        if (s < params.num_slots) {{
            let wbase = s * params.mlp_hidden;
            for (var h: u32 = tid; h < params.mlp_hidden; h = h + 32u) {{
                local_w2 = fma(hid_vals[h], w2[wbase + h], local_w2);
            }}
        }}
        {red_w2}
        if (s < params.num_slots && tid == 0u) {{
            var acc = full_w2 + norm_feat;
            if (params.has_bias != 0u) {{
                acc = acc + b2[s];
            }}
            if (params.has_softcap != 0u) {{
                let ratio = acc / params.logit_softcap;
                acc = select(
                    params.logit_softcap * tanh(clamp(ratio, -20.0, 20.0)),
                    ratio,
                    ratio != ratio,
                );
            }}
            logits[s] = acc;
            picked[s] = 0u;
        }}
    }}
    workgroupBarrier();

    // Phase 5: Softmax/Sigmoid + tie-broken top-K + output write.
    if (flat == 0u) {{
        var max_l: f32 = -3.402823466e38;
        var has_max: bool = false;
        for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
            if (!has_max || logits[s] > max_l) {{
                max_l = logits[s];
                has_max = true;
            }}
        }}
        if (params.score_kind == 0u) {{
            var sum_e: f32 = 0.0;
            for (var s: u32 = 0u; s < params.num_slots; s = s + 1u) {{
                let diff = logits[s] - max_l;
                let e = select(exp(clamp(diff, -88.0, 0.0)), 0.0, !has_max || (max_l - max_l != 0.0) || (diff != diff));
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
            var best_sc: f32 = -3.402823466e38;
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
}}
"
    )
}

fn router_mlp_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    expand_moh: bool,
    layout_kind: DynamicLayoutKind,
) -> wgpu::ComputePipeline {
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let marker = if expand_moh {
        TypeId::of::<MohRouterMlpWeightsKernel>()
    } else {
        TypeId::of::<SparseRouterMlpTopKKernel>()
    };
    let fixed_32_sg = device.has_fixed_32_subgroups();
    if device.supports_device_feature(DeviceFeature::Subgroups) {
        let mode = if fixed_32_sg { 2 } else { 1 };
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), mode),
            "hephaestus-sparse-router-mlp-sg",
            bgl,
            || router_mlp_wgsl::<T>(expand_moh, true, fixed_32_sg),
        ) {
            return p;
        }
    }
    cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), 0),
        "hephaestus-sparse-router-mlp",
        bgl,
        || router_mlp_wgsl::<T>(expand_moh, false, false),
    )
}

fn ensure_no_alias(outs: &[&wgpu::Buffer], inputs: &[&wgpu::Buffer], op: &str) -> Result<()> {
    for (i, &o) in outs.iter().enumerate() {
        for &inp in inputs {
            if o == inp {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!("{op} output must not alias an input buffer"),
                });
            }
        }
        for &other in &outs[i + 1..] {
            if o == other {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!("{op} output buffers must not alias each other"),
                });
            }
        }
    }
    Ok(())
}

fn check_mlp_grid_and_bindings(
    device: &WgpuDevice,
    rows: usize,
    sizes: &[u64],
    op: &str,
) -> Result<u32> {
    let wg_x = to_u32(rows, op)?;
    let limits = device.cached_limits();
    if wg_x > limits.max_compute_workgroups_per_dimension {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "{op} grid ({wg_x}, 1, 1) exceeds {}",
                limits.max_compute_workgroups_per_dimension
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
    Ok(wg_x)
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
                    let limit = device.cached_limits().max_storage_buffers_per_shader_stage;
                    if limit < 9 {
                        return Err(HephaestusError::Unsupported {
                            message: format!("sparse_router_mlp_topk needs 9 storage buffers, limit is {limit}"),
                        });
                    }
                    validate_sparse_router_mlp_config(
                        x.len(), pre_norm_weight.len(), w1.len(), b1.len(), w2.len(), b2.len(),
                        load_balance_bias.len(), out_indices.len(), out_weights.len(), cfg,
                    )?;
                    ensure_no_alias(
                        &[out_indices.raw(), out_weights.raw()],
                        &[
                            x.raw(),
                            pre_norm_weight.raw(),
                            w1.raw(),
                            b1.raw(),
                            w2.raw(),
                            b2.raw(),
                            load_balance_bias.raw(),
                        ],
                        "sparse_router_mlp_topk",
                    )?;
                    if cfg.base.rows == 0 || cfg.base.top_k == 0 {
                        return Ok(());
                    }
                    let meta = build_meta(cfg, None)?;
                    let wg_x = check_mlp_grid_and_bindings(
                        device,
                        cfg.base.rows,
                        &[
                            x.raw().size(),
                            pre_norm_weight.raw().size(),
                            w1.raw().size(),
                            b1.raw().size(),
                            w2.raw().size(),
                            b2.raw().size(),
                            load_balance_bias.raw().size(),
                            out_indices.raw().size(),
                            out_weights.raw().size(),
                        ],
                        "sparse_router_mlp_topk",
                    )?;
                    let pipeline = router_mlp_pipeline::<$ty>(
                        device,
                        false,
                        DynamicLayoutKind::SparseRouterMlpTopK,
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
                    let limit = device.cached_limits().max_storage_buffers_per_shader_stage;
                    if limit < 8 {
                        return Err(HephaestusError::Unsupported {
                            message: format!("moh_router_mlp_weights needs 8 storage buffers, limit is {limit}"),
                        });
                    }
                    validate_moh_router_mlp_config(
                        x.len(), pre_norm_weight.len(), w1.len(), b1.len(), w2.len(), b2.len(),
                        load_balance_bias.len(), out_head_weights.len(), cfg, moh_cfg,
                    )?;
                    ensure_no_alias(
                        &[out_head_weights.raw()],
                        &[
                            x.raw(),
                            pre_norm_weight.raw(),
                            w1.raw(),
                            b1.raw(),
                            w2.raw(),
                            b2.raw(),
                            load_balance_bias.raw(),
                        ],
                        "moh_router_mlp_weights",
                    )?;
                    if cfg.base.rows == 0 {
                        return Ok(());
                    }
                    let meta = build_meta(cfg, Some(moh_cfg))?;
                    let wg_x = check_mlp_grid_and_bindings(
                        device,
                        cfg.base.rows,
                        &[
                            x.raw().size(),
                            pre_norm_weight.raw().size(),
                            w1.raw().size(),
                            b1.raw().size(),
                            w2.raw().size(),
                            b2.raw().size(),
                            load_balance_bias.raw().size(),
                            out_head_weights.raw().size(),
                        ],
                        "moh_router_mlp_weights",
                    )?;
                    let pipeline = router_mlp_pipeline::<$ty>(
                        device,
                        true,
                        DynamicLayoutKind::MohRouterMlpWeights,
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

#[cfg(test)]
mod shader_compile_tests {
    use super::*;
    use hephaestus_core::DevicePreference;

    #[test]
    fn router_mlp_subgroup_shader_compiles_without_fallback() {
        let mut limits = WgpuDevice::default_device_limits();
        limits.max_storage_buffers_per_shader_stage = Some(10);
        limits.max_buffers_and_acceleration_structures_per_shader_stage = Some(11);
        let Ok(dev) =
            WgpuDevice::try_with_device_preference_and_optional_device_features_and_limits(
                "hephaestus-mlp-compile-test",
                DevicePreference::HighPerformance,
                &[DeviceFeature::Subgroups, DeviceFeature::ShaderF16],
                limits,
            )
        else {
            return;
        };
        let has_f16 = dev.supports_device_feature(DeviceFeature::ShaderF16);
        let fixed = dev.has_fixed_32_subgroups();
        let has_sg = dev.supports_device_feature(DeviceFeature::Subgroups);
        let bgl_t = dev.dynamic_bind_group_layout(DynamicLayoutKind::SparseRouterMlpTopK);
        let bgl_m = dev.dynamic_bind_group_layout(DynamicLayoutKind::MohRouterMlpWeights);
        let mut modes = vec![(0u32, false, false)];
        if has_sg {
            modes.push((1, true, false));
            if fixed {
                modes.push((2, true, true));
            }
        }
        for (mode, use_sg, fixed_sg) in modes {
            for (expand_moh, bgl, marker, name) in [
                (
                    false,
                    bgl_t,
                    TypeId::of::<SparseRouterMlpTopKKernel>(),
                    "topk",
                ),
                (
                    true,
                    bgl_m,
                    TypeId::of::<MohRouterMlpWeightsKernel>(),
                    "moh",
                ),
            ] {
                try_cached_pipeline_with_layout(
                    &dev,
                    (marker, TypeId::of::<f32>(), mode),
                    "test-mlp-f32",
                    bgl,
                    || router_mlp_wgsl::<f32>(expand_moh, use_sg, fixed_sg),
                )
                .unwrap_or_else(|e| {
                    panic!("f32 mlp {name} mode={mode} shader failed to compile: {e}")
                });
                if has_f16 {
                    try_cached_pipeline_with_layout(
                        &dev,
                        (marker, TypeId::of::<F16>(), mode),
                        "test-mlp-f16",
                        bgl,
                        || router_mlp_wgsl::<F16>(expand_moh, use_sg, fixed_sg),
                    )
                    .unwrap_or_else(|e| {
                        panic!("f16 mlp {name} mode={mode} shader failed to compile: {e}")
                    });
                }
            }
        }
    }
}

impl_wgpu_sparse_router_mlp!(f32, F16);
