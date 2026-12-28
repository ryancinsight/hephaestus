//! WGPU implementations of [`hephaestus_core::RmsNormOps`],
//! [`hephaestus_core::RotaryEmbeddingOps`], and [`hephaestus_core::SwiGluOps`]
//! for `f32` and `eunomia::F16` with `f32` internal math.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError,
    QkNormRopeKvWriteConfig, Result, RmsNormOps, RotaryEmbeddingOps, SwiGluOps, Wgsl,
    validate_qk_norm_rope_kv_write_config, validate_rms_norm_offset_shape,
    validate_rms_norm_residual_shape, validate_rms_norm_shape, validate_rope_shape,
    validate_swiglu_shape,
};

use crate::application::pipeline::{
    MAX_WORKGROUPS_PER_DIM, cached_pipeline_with_layout, try_cached_pipeline_with_layout,
    workgroups, workgroups_2d,
};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

const RMS_NORM_WG: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormMeta {
    rows: u32,
    hidden: u32,
    eps: f32,
    x_offset: u32,
}

const _: () = assert!(core::mem::size_of::<RmsNormMeta>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RopeMeta {
    heads: u32,
    seq_len: u32,
    half_dim: u32,
    pos_offset: u32,
    total_pairs: u32,
    _pad: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<RopeMeta>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SwiGluMeta {
    len: u32,
    _pad: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<SwiGluMeta>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkNormRopeKvWriteMeta {
    batch: u32,
    seq_len: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    pos_offset: u32,
    kv_stride: u32,
    kv_write_offset: u32,
    eps: f32,
    apply_qk_norm: u32,
    _pad0: u32,
    _pad1: u32,
}

const _: () = assert!(core::mem::size_of::<QkNormRopeKvWriteMeta>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QNormRopeMeta {
    batch: u32,
    n_q: u32,
    seq_len: u32,
    d_head: u32,
    pos_offset: u32,
    eps: f32,
    apply_q_norm: u32,
    _pad0: u32,
}

const _: () = assert!(core::mem::size_of::<QNormRopeMeta>() == 32);

struct RmsNormScalarKernel;
struct RmsNormVec4Kernel;
struct RmsNormInPlaceScalarKernel;
struct RmsNormInPlaceVec4Kernel;
struct RmsNormResidualScalarKernel;
struct RmsNormResidualVec4Kernel;
struct RmsNormResidualInPlaceScalarKernel;
struct RmsNormResidualInPlaceVec4Kernel;
struct RopeKernel;
struct RopeInPlaceKernel;
struct QkNormRopeKvWriteKernel;
struct QNormRopeKernel;
struct QNormRopeInPlaceKernel;
struct SwiGluScalarKernel;
struct SwiGluVec4Kernel;
struct SwiGluInPlaceGateScalarKernel;
struct SwiGluInPlaceGateVec4Kernel;
struct SwiGluInPlaceUpScalarKernel;
struct SwiGluInPlaceUpVec4Kernel;
struct SwiGluInPlaceBothScalarKernel;
struct SwiGluInPlaceBothVec4Kernel;

fn rms_norm_shader<T: DialectScalar<Wgsl>>(
    use_vec4: bool,
    use_subgroups: bool,
    in_place: bool,
) -> String {
    let elem_ty = if use_vec4 {
        format!("vec4<{}>", T::TYPE_TOKEN)
    } else {
        T::TYPE_TOKEN.to_string()
    };
    let (bindings, x_name, out_name) = if in_place {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: RmsNormMeta;\n\
                 @group(0) @binding(1) var<storage, read_write> data: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read> weight: array<{elem_ty}>;"
            ),
            "data",
            "data",
        )
    } else {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: RmsNormMeta;\n\
                 @group(0) @binding(1) var<storage, read> x: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read> weight: array<{elem_ty}>;\n\
                 @group(0) @binding(3) var<storage, read_write> out: array<{elem_ty}>;"
            ),
            "x",
            "out",
        )
    };
    let (sum_sq_body, write_body) = if use_vec4 {
        let x_base_expr = if in_place {
            "let x_base = base;"
        } else {
            "let x_base = (params.x_offset >> 2u) + base;"
        };
        (
            format!(
                r"    let h_vec = params.hidden >> 2u;
    let base = row * h_vec;
    {x_base_expr}
    for (var i: u32 = tid; i < h_vec; i = i + 256u) {{
        let v = vec4<f32>({x_name}[x_base + i]);
        sum_sq = sum_sq + dot(v, v);
    }}"
            ),
            format!(
                r"    for (var i: u32 = tid; i < h_vec; i = i + 256u) {{
        let v = vec4<f32>({x_name}[x_base + i]);
        let w = vec4<f32>(weight[i]);
        {out_name}[base + i] = vec4<{ty}>(v * scale * w);
    }}",
                ty = T::TYPE_TOKEN
            ),
        )
    } else {
        let x_base_expr = if in_place {
            "let x_base = base;"
        } else {
            "let x_base = params.x_offset + base;"
        };
        (
            format!(
                r"    let h = params.hidden;
    let base = row * h;
    {x_base_expr}
    for (var i: u32 = tid; i < h; i = i + 256u) {{
        let v = f32({x_name}[x_base + i]);
        sum_sq = sum_sq + v * v;
    }}"
            ),
            format!(
                r"    for (var i: u32 = tid; i < h; i = i + 256u) {{
        let v = f32({x_name}[x_base + i]);
        let w = f32(weight[i]);
        {out_name}[base + i] = {ty}(v * scale * w);
    }}",
                ty = T::TYPE_TOKEN
            ),
        )
    };
    let (sg_builtins, reduce_body) = if use_subgroups {
        // Note: naga 30.0 rejects `enable subgroups;` (gfx-rs/wgpu#5555) but
        // lowers `subgroupAdd` and `@builtin(subgroup_size)` natively whenever
        // `wgpu::Features::SUBGROUP` is enabled.
        (
            "\n    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,",
            r"    let sg_sum = subgroupAdd(sum_sq);
    var total_sq: f32 = 0.0;
    if (sg_size > 0u && sg_size <= 256u && (256u % sg_size) == 0u) {
        let num_sgs = 256u / sg_size;
        if (sg_id == 0u) {
            smem[tid / sg_size] = sg_sum;
        }
        workgroupBarrier();
        for (var s: u32 = 0u; s < num_sgs; s = s + 1u) {
            total_sq = total_sq + smem[s];
        }
    } else {
        smem[tid] = sum_sq;
        workgroupBarrier();
        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                smem[tid] = smem[tid] + smem[tid + stride];
            }
            workgroupBarrier();
        }
        total_sq = smem[0];
    }
    let scale = inverseSqrt(total_sq / f32(params.hidden) + params.eps);"
                .to_string(),
        )
    } else {
        (
            "",
            r"    smem[tid] = sum_sq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
    }
    let scale = inverseSqrt(smem[0] / f32(params.hidden) + params.eps);"
                .to_string(),
        )
    };
    format!(
        r#"{prelude}
struct RmsNormMeta {{
    rows: u32,
    hidden: u32,
    eps: f32,
    x_offset: u32,
}}

{bindings}

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let row = wid.y * nwg.x + wid.x;
    if (row >= params.rows) {{
        return;
    }}
    let tid = lid.x;
    var sum_sq: f32 = 0.0;
{sum_sq_body}
{reduce_body}
{write_body}
}}
"#,
        prelude = T::PRELUDE,
    )
}

fn rope_shader<T: DialectScalar<Wgsl>>(width: BlockWidth, in_place: bool) -> String {
    let (bindings, x_name, out_name) = if in_place {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: RopeMeta;\n\
                 @group(0) @binding(1) var<storage, read_write> data: array<{ty}>;\n\
                 @group(0) @binding(2) var<storage, read> cos_tbl: array<{ty}>;\n\
                 @group(0) @binding(3) var<storage, read> sin_tbl: array<{ty}>;",
                ty = T::TYPE_TOKEN
            ),
            "data",
            "data",
        )
    } else {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: RopeMeta;\n\
                 @group(0) @binding(1) var<storage, read> x: array<{ty}>;\n\
                 @group(0) @binding(2) var<storage, read> cos_tbl: array<{ty}>;\n\
                 @group(0) @binding(3) var<storage, read> sin_tbl: array<{ty}>;\n\
                 @group(0) @binding(4) var<storage, read_write> out: array<{ty}>;",
                ty = T::TYPE_TOKEN
            ),
            "x",
            "out",
        )
    };
    format!(
        r#"{prelude}
struct RopeMeta {{
    heads: u32,
    seq_len: u32,
    half_dim: u32,
    pos_offset: u32,
    total_pairs: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

{bindings}

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let max_g = params.total_pairs / {wg}u + select(0u, 1u, (params.total_pairs % {wg}u) != 0u);
    let g = wid.y * nwg.x + wid.x;
    if (g >= max_g) {{
        return;
    }}
    let pair = g * {wg}u + lid.x;
    if (pair >= params.total_pairs) {{
        return;
    }}
    let half_dim = params.half_dim;
    let d = pair % half_dim;
    let tmp = pair / half_dim;
    let s = tmp % params.seq_len;
    let bh = tmp / params.seq_len;

    let base = bh * (params.seq_len * half_dim * 2u) + s * (half_dim * 2u) + d;
    let tbl_idx = (params.pos_offset + s) * half_dim + d;
    let x0 = f32({x_name}[base]);
    let x1 = f32({x_name}[base + half_dim]);
    let c = f32(cos_tbl[tbl_idx]);
    let sn = f32(sin_tbl[tbl_idx]);
    {out_name}[base] = {ty}(x0 * c - x1 * sn);
    {out_name}[base + half_dim] = {ty}(x0 * sn + x1 * c);
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SwiGluAlias {
    None,
    Gate,
    Up,
    Both,
}

fn swiglu_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    use_vec4: bool,
    alias: SwiGluAlias,
) -> String {
    let elem_ty = if use_vec4 {
        format!("vec4<{}>", T::TYPE_TOKEN)
    } else {
        T::TYPE_TOKEN.to_string()
    };
    let (bindings, g_name, u_name, o_name) = match alias {
        SwiGluAlias::None => (
            format!(
                "@group(0) @binding(0) var<uniform> params: SwiGluMeta;\n\
                 @group(0) @binding(1) var<storage, read> gate: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read> up: array<{elem_ty}>;\n\
                 @group(0) @binding(3) var<storage, read_write> out: array<{elem_ty}>;"
            ),
            "gate",
            "up",
            "out",
        ),
        SwiGluAlias::Gate => (
            format!(
                "@group(0) @binding(0) var<uniform> params: SwiGluMeta;\n\
                 @group(0) @binding(1) var<storage, read_write> gate: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read> up: array<{elem_ty}>;"
            ),
            "gate",
            "up",
            "gate",
        ),
        SwiGluAlias::Up => (
            format!(
                "@group(0) @binding(0) var<uniform> params: SwiGluMeta;\n\
                 @group(0) @binding(1) var<storage, read> gate: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read_write> up: array<{elem_ty}>;"
            ),
            "gate",
            "up",
            "up",
        ),
        SwiGluAlias::Both => (
            format!(
                "@group(0) @binding(0) var<uniform> params: SwiGluMeta;\n\
                 @group(0) @binding(1) var<storage, read_write> data: array<{elem_ty}>;"
            ),
            "data",
            "data",
            "data",
        ),
    };
    let body = if use_vec4 {
        format!(
            r"    let g = vec4<f32>({g_name}[i]);
    let u = vec4<f32>({u_name}[i]);
    let e = exp(-abs(g));
    let sig = select(e / (vec4<f32>(1.0) + e), vec4<f32>(1.0) / (vec4<f32>(1.0) + e), g >= vec4<f32>(0.0));
    let silu = select(g * sig, vec4<f32>(-0.0), g < vec4<f32>(-3.402823466e+38));
    {o_name}[i] = vec4<{ty}>(silu * u);",
            ty = T::TYPE_TOKEN
        )
    } else {
        format!(
            r"    let g = f32({g_name}[i]);
    let u = f32({u_name}[i]);
    let e = exp(-abs(g));
    let sig = select(e / (1.0 + e), 1.0 / (1.0 + e), g >= 0.0);
    let silu = select(g * sig, -0.0, g < -3.402823466e+38);
    {o_name}[i] = {ty}(silu * u);",
            ty = T::TYPE_TOKEN
        )
    };
    format!(
        r#"{prelude}
struct SwiGluMeta {{
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}}

{bindings}

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let max_g = params.len / {wg}u + select(0u, 1u, (params.len % {wg}u) != 0u);
    let g_idx = wid.y * nwg.x + wid.x;
    if (g_idx >= max_g) {{
        return;
    }}
    let i = g_idx * {wg}u + lid.x;
    if (i >= params.len) {{
        return;
    }}
{body}
}}
"#,
        prelude = T::PRELUDE,
        wg = width.get(),
    )
}

fn rms_norm_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    use_vec4: bool,
    in_place: bool,
) -> wgpu::ComputePipeline {
    let marker = match (use_vec4, in_place) {
        (true, false) => TypeId::of::<RmsNormVec4Kernel>(),
        (false, false) => TypeId::of::<RmsNormScalarKernel>(),
        (true, true) => TypeId::of::<RmsNormInPlaceVec4Kernel>(),
        (false, true) => TypeId::of::<RmsNormInPlaceScalarKernel>(),
    };
    let layout_kind = if in_place {
        DynamicLayoutKind::RmsNormInPlace
    } else {
        DynamicLayoutKind::RmsNorm
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline_with_layout(
            device,
            (marker, TypeId::of::<T>(), RMS_NORM_WG * 2 + 1),
            "hephaestus-rms-norm-sg",
            bgl,
            || rms_norm_shader::<T>(use_vec4, true, in_place),
        )
    {
        return pipeline;
    }
    cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), RMS_NORM_WG * 2),
        "hephaestus-rms-norm",
        bgl,
        || rms_norm_shader::<T>(use_vec4, false, in_place),
    )
}

fn dispatch_rms_norm<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    weight: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    validate_rms_norm_shape(x.len(), weight.len(), out.len(), rows, hidden, eps)?;
    dispatch_rms_norm_offset_unchecked(device, x, 0, weight, out, rows, hidden, eps)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rms_norm_offset<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    x_offset: usize,
    weight: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    validate_rms_norm_offset_shape(
        x.len(),
        x_offset,
        weight.len(),
        out.len(),
        rows,
        hidden,
        eps,
    )?;
    if x_offset != 0 && x.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rms_norm_offset_into does not support in-place aliasing when x_offset > 0"
                .to_string(),
        });
    }
    dispatch_rms_norm_offset_unchecked(device, x, x_offset, weight, out, rows, hidden, eps)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rms_norm_offset_unchecked<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    x_offset: usize,
    weight: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if weight.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rms_norm output buffer must not alias weight buffer".to_string(),
        });
    }
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let in_place = x.aliases(out);
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let use_vec4 = hidden.is_multiple_of(4)
        && x_offset.is_multiple_of(4)
        && x.buffer.size().is_multiple_of(vec4_bytes)
        && weight.buffer.size().is_multiple_of(vec4_bytes)
        && out.buffer.size().is_multiple_of(vec4_bytes);
    let x_end = rows
        .checked_mul(hidden)
        .and_then(|n| x_offset.checked_add(n))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "rms_norm x_offset + rows * hidden overflows usize".to_string(),
        })?;
    let _ = to_u32(x_end, "rms_norm x end")?;
    let meta = RmsNormMeta {
        rows: to_u32(rows, "rms_norm rows")?,
        hidden: to_u32(hidden, "rms_norm hidden")?,
        eps,
        x_offset: to_u32(x_offset, "rms_norm x_offset")?,
    };
    let pipeline = rms_norm_pipeline::<T>(device, use_vec4, in_place);
    let (groups_x, groups_y) = workgroups_2d(meta.rows)?;
    let label = if use_vec4 {
        "hephaestus-rms-norm-vec4"
    } else {
        "hephaestus-rms-norm"
    };
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = if in_place {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::RmsNormInPlace,
            label,
            &[(u_buf, u_size), (&out.buffer, None), (&weight.buffer, None)],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::RmsNorm,
            label,
            &[
                (u_buf, u_size),
                (&x.buffer, None),
                (&weight.buffer, None),
                (&out.buffer, None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(label, meta_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[u_off]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rope<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    cos: &WgpuBuffer<T>,
    sin: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<()> {
    let total_pairs = validate_rope_shape(
        x.len(),
        cos.len(),
        sin.len(),
        out.len(),
        batch,
        heads,
        seq_len,
        head_dim,
        pos_offset,
    )?;
    if cos.aliases(out) || sin.aliases(out) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rope output buffer must not alias cos or sin table".to_string(),
        });
    }
    if total_pairs == 0 {
        return Ok(());
    }
    let _total_elems_u32 = to_u32(
        total_pairs
            .checked_mul(2)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rope element count overflows usize".to_string(),
            })?,
        "rope element count",
    )?;
    let width = BlockWidth::DEFAULT;
    let meta = RopeMeta {
        heads: to_u32(heads, "rope heads")?,
        seq_len: to_u32(seq_len, "rope seq_len")?,
        half_dim: to_u32(head_dim / 2, "rope half_dim")?,
        pos_offset: to_u32(pos_offset, "rope pos_offset")?,
        total_pairs: to_u32(total_pairs, "rope total_pairs")?,
        _pad: [0; 3],
    };
    let in_place = x.aliases(out);
    let marker = if in_place {
        TypeId::of::<RopeInPlaceKernel>()
    } else {
        TypeId::of::<RopeKernel>()
    };
    let layout_kind = if in_place {
        DynamicLayoutKind::RopeInPlace
    } else {
        DynamicLayoutKind::Rope
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let pipeline = cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), width.get()),
        "hephaestus-rope",
        bgl,
        || rope_shader::<T>(width, in_place),
    );
    let (groups_x, groups_y) = workgroups_2d(workgroups(total_pairs, width)?)?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = if in_place {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::RopeInPlace,
            "hephaestus-rope",
            &[
                (u_buf, u_size),
                (&out.buffer, None),
                (&cos.buffer, None),
                (&sin.buffer, None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            DynamicLayoutKind::Rope,
            "hephaestus-rope",
            &[
                (u_buf, u_size),
                (&x.buffer, None),
                (&cos.buffer, None),
                (&sin.buffer, None),
                (&out.buffer, None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained("hephaestus-rope", meta_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[u_off]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
}

fn dispatch_swiglu<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    gate: &WgpuBuffer<T>,
    up: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    len: usize,
) -> Result<()> {
    validate_swiglu_shape(gate.len(), up.len(), out.len(), len)?;
    if len == 0 {
        return Ok(());
    }
    let width = BlockWidth::DEFAULT;
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let use_vec4 = len.is_multiple_of(4)
        && gate.buffer.size().is_multiple_of(vec4_bytes)
        && up.buffer.size().is_multiple_of(vec4_bytes)
        && out.buffer.size().is_multiple_of(vec4_bytes);
    let item_count = if use_vec4 { len / 4 } else { len };
    let meta = SwiGluMeta {
        len: to_u32(item_count, "swiglu len")?,
        _pad: [0; 3],
    };
    let alias = match (gate.aliases(out), up.aliases(out)) {
        (false, false) => SwiGluAlias::None,
        (true, false) => SwiGluAlias::Gate,
        (false, true) => SwiGluAlias::Up,
        (true, true) => SwiGluAlias::Both,
    };
    let marker = match (use_vec4, alias) {
        (false, SwiGluAlias::None) => TypeId::of::<SwiGluScalarKernel>(),
        (true, SwiGluAlias::None) => TypeId::of::<SwiGluVec4Kernel>(),
        (false, SwiGluAlias::Gate) => TypeId::of::<SwiGluInPlaceGateScalarKernel>(),
        (true, SwiGluAlias::Gate) => TypeId::of::<SwiGluInPlaceGateVec4Kernel>(),
        (false, SwiGluAlias::Up) => TypeId::of::<SwiGluInPlaceUpScalarKernel>(),
        (true, SwiGluAlias::Up) => TypeId::of::<SwiGluInPlaceUpVec4Kernel>(),
        (false, SwiGluAlias::Both) => TypeId::of::<SwiGluInPlaceBothScalarKernel>(),
        (true, SwiGluAlias::Both) => TypeId::of::<SwiGluInPlaceBothVec4Kernel>(),
    };
    let label = if use_vec4 {
        "hephaestus-swiglu-vec4"
    } else {
        "hephaestus-swiglu"
    };
    let layout_kind = match alias {
        SwiGluAlias::None => DynamicLayoutKind::SwiGluNone,
        SwiGluAlias::Gate => DynamicLayoutKind::SwiGluGate,
        SwiGluAlias::Up => DynamicLayoutKind::SwiGluUp,
        SwiGluAlias::Both => DynamicLayoutKind::SwiGluBoth,
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let pipeline = cached_pipeline_with_layout(
        device,
        (marker, TypeId::of::<T>(), width.get()),
        label,
        bgl,
        || swiglu_shader::<T>(width, use_vec4, alias),
    );
    let (groups_x, groups_y) = workgroups_2d(workgroups(item_count, width)?)?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = match alias {
        SwiGluAlias::None => device.cached_dynamic_bind_group(
            layout_kind,
            label,
            &[
                (u_buf, u_size),
                (&gate.buffer, None),
                (&up.buffer, None),
                (&out.buffer, None),
            ],
            cacheable,
        ),
        SwiGluAlias::Gate => device.cached_dynamic_bind_group(
            layout_kind,
            label,
            &[(u_buf, u_size), (&out.buffer, None), (&up.buffer, None)],
            cacheable,
        ),
        SwiGluAlias::Up => device.cached_dynamic_bind_group(
            layout_kind,
            label,
            &[(u_buf, u_size), (&gate.buffer, None), (&out.buffer, None)],
            cacheable,
        ),
        SwiGluAlias::Both => device.cached_dynamic_bind_group(
            layout_kind,
            label,
            &[(u_buf, u_size), (&out.buffer, None)],
            cacheable,
        ),
    };
    device.submit_pass_or_batch_retained(label, meta_binding.into_retained(), |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[u_off]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
}

fn rms_norm_residual_shader<T: DialectScalar<Wgsl>>(
    use_vec4: bool,
    use_subgroups: bool,
    in_place_sum: bool,
) -> String {
    let elem_ty = if use_vec4 {
        format!("vec4<{}>", T::TYPE_TOKEN)
    } else {
        T::TYPE_TOKEN.to_string()
    };
    let (bindings, x_name, sum_name) = if in_place_sum {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: RmsNormMeta;\n\
                 @group(0) @binding(1) var<storage, read_write> data: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read> residual: array<{elem_ty}>;\n\
                 @group(0) @binding(3) var<storage, read> weight: array<{elem_ty}>;\n\
                 @group(0) @binding(4) var<storage, read_write> out_norm: array<{elem_ty}>;"
            ),
            "data",
            "data",
        )
    } else {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: RmsNormMeta;\n\
                 @group(0) @binding(1) var<storage, read> x: array<{elem_ty}>;\n\
                 @group(0) @binding(2) var<storage, read> residual: array<{elem_ty}>;\n\
                 @group(0) @binding(3) var<storage, read> weight: array<{elem_ty}>;\n\
                 @group(0) @binding(4) var<storage, read_write> out_sum: array<{elem_ty}>;\n\
                 @group(0) @binding(5) var<storage, read_write> out_norm: array<{elem_ty}>;"
            ),
            "x",
            "out_sum",
        )
    };
    let (sum_sq_body, write_body) = if use_vec4 {
        (
            format!(
                r"    let h_vec = params.hidden >> 2u;
    let base = row * h_vec;
    for (var i: u32 = tid; i < h_vec; i = i + 256u) {{
        let s = vec4<f32>({x_name}[base + i]) + vec4<f32>(residual[base + i]);
        let s_t = vec4<{ty}>(s);
        {sum_name}[base + i] = s_t;
        let s_q = vec4<f32>(s_t);
        sum_sq = sum_sq + dot(s_q, s_q);
    }}",
                ty = T::TYPE_TOKEN
            ),
            format!(
                r"    for (var i: u32 = tid; i < h_vec; i = i + 256u) {{
        let s_q = vec4<f32>({sum_name}[base + i]);
        let w = vec4<f32>(weight[i]);
        out_norm[base + i] = vec4<{ty}>(s_q * scale * w);
    }}",
                ty = T::TYPE_TOKEN
            ),
        )
    } else {
        (
            format!(
                r"    let h = params.hidden;
    let base = row * h;
    for (var i: u32 = tid; i < h; i = i + 256u) {{
        let s = f32({x_name}[base + i]) + f32(residual[base + i]);
        let s_t = {ty}(s);
        {sum_name}[base + i] = s_t;
        let s_q = f32(s_t);
        sum_sq = sum_sq + s_q * s_q;
    }}",
                ty = T::TYPE_TOKEN
            ),
            format!(
                r"    for (var i: u32 = tid; i < h; i = i + 256u) {{
        let s_q = f32({sum_name}[base + i]);
        let w = f32(weight[i]);
        out_norm[base + i] = {ty}(s_q * scale * w);
    }}",
                ty = T::TYPE_TOKEN
            ),
        )
    };
    let (sg_builtins, reduce_body) = if use_subgroups {
        (
            "\n    @builtin(subgroup_size) sg_size: u32,\n    @builtin(subgroup_invocation_id) sg_id: u32,",
            r"    let sg_sum = subgroupAdd(sum_sq);
    var total_sq: f32 = 0.0;
    if (sg_size > 0u && sg_size <= 256u && (256u % sg_size) == 0u) {
        let num_sgs = 256u / sg_size;
        if (sg_id == 0u) {
            smem[tid / sg_size] = sg_sum;
        }
        workgroupBarrier();
        for (var s: u32 = 0u; s < num_sgs; s = s + 1u) {
            total_sq = total_sq + smem[s];
        }
    } else {
        smem[tid] = sum_sq;
        workgroupBarrier();
        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                smem[tid] = smem[tid] + smem[tid + stride];
            }
            workgroupBarrier();
        }
        total_sq = smem[0];
    }
    let scale = inverseSqrt(total_sq / f32(params.hidden) + params.eps);"
                .to_string(),
        )
    } else {
        (
            "",
            r"    smem[tid] = sum_sq;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
    }
    let scale = inverseSqrt(smem[0] / f32(params.hidden) + params.eps);"
                .to_string(),
        )
    };
    format!(
        r#"{prelude}
struct RmsNormMeta {{
    rows: u32,
    hidden: u32,
    eps: f32,
    x_offset: u32,
}}

{bindings}

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let row = wid.y * nwg.x + wid.x;
    if (row >= params.rows) {{
        return;
    }}
    let tid = lid.x;
    var sum_sq: f32 = 0.0;
{sum_sq_body}
{reduce_body}
{write_body}
}}
"#,
        prelude = T::PRELUDE,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rms_norm_residual<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    x: &WgpuBuffer<T>,
    residual: &WgpuBuffer<T>,
    weight: &WgpuBuffer<T>,
    out_sum: &WgpuBuffer<T>,
    out_norm: &WgpuBuffer<T>,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "F16 rms_norm_residual requires DeviceFeature::ShaderF16".to_string(),
        });
    }
    validate_rms_norm_residual_shape(
        x.len(),
        residual.len(),
        weight.len(),
        out_sum.len(),
        out_norm.len(),
        rows,
        hidden,
        eps,
    )?;
    if out_norm.aliases(x)
        || out_norm.aliases(residual)
        || out_norm.aliases(weight)
        || out_norm.aliases(out_sum)
        || out_sum.aliases(weight)
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rms_norm_residual out_norm/weight must not alias other buffers".to_string(),
        });
    }
    let alias_x = out_sum.aliases(x);
    let alias_res = out_sum.aliases(residual);
    if alias_x && alias_res {
        return Err(HephaestusError::InvalidConfiguration {
            message: "rms_norm_residual out_sum cannot alias both x and residual simultaneously"
                .to_string(),
        });
    }
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let in_place_sum = alias_x || alias_res;
    let required_storage = if in_place_sum { 4 } else { 5 };
    let max_storage = device.limits().max_storage_buffers_per_shader_stage;
    if max_storage < required_storage {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "rms_norm_residual requires max_storage_buffers_per_shader_stage >= {required_storage}, device has {max_storage}"
            ),
        });
    }
    let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
    let use_vec4 = hidden.is_multiple_of(4)
        && x.raw().size().is_multiple_of(vec4_bytes)
        && residual.raw().size().is_multiple_of(vec4_bytes)
        && weight.raw().size().is_multiple_of(vec4_bytes)
        && out_sum.raw().size().is_multiple_of(vec4_bytes)
        && out_norm.raw().size().is_multiple_of(vec4_bytes);
    let type_marker = match (in_place_sum, use_vec4) {
        (false, false) => TypeId::of::<RmsNormResidualScalarKernel>(),
        (false, true) => TypeId::of::<RmsNormResidualVec4Kernel>(),
        (true, false) => TypeId::of::<RmsNormResidualInPlaceScalarKernel>(),
        (true, true) => TypeId::of::<RmsNormResidualInPlaceVec4Kernel>(),
    };
    let layout_kind = if in_place_sum {
        DynamicLayoutKind::RmsNormResidualInPlace
    } else {
        DynamicLayoutKind::RmsNormResidual
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_key = (type_marker, TypeId::of::<T>(), 1);
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            sg_key,
            "hephaestus-rms-norm-residual-sg",
            bgl,
            || rms_norm_residual_shader::<T>(use_vec4, true, in_place_sum),
        ) {
            p
        } else {
            let fb_key = (type_marker, TypeId::of::<T>(), 0);
            cached_pipeline_with_layout(device, fb_key, "hephaestus-rms-norm-residual", bgl, || {
                rms_norm_residual_shader::<T>(use_vec4, false, in_place_sum)
            })
        }
    } else {
        let fb_key = (type_marker, TypeId::of::<T>(), 0);
        cached_pipeline_with_layout(device, fb_key, "hephaestus-rms-norm-residual", bgl, || {
            rms_norm_residual_shader::<T>(use_vec4, false, in_place_sum)
        })
    };

    let meta = RmsNormMeta {
        rows: to_u32(rows, "rms_norm_residual rows")?,
        hidden: to_u32(hidden, "rms_norm_residual hidden")?,
        eps,
        x_offset: 0,
    };
    let (groups_x, groups_y) = workgroups_2d(to_u32(rows, "rms_norm_residual grid")?)?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = if in_place_sum {
        let other_ro = if alias_x { residual } else { x };
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-rms-norm-residual-ip",
            &[
                (u_buf, u_size),
                (&out_sum.buffer, None),
                (&other_ro.buffer, None),
                (&weight.buffer, None),
                (&out_norm.buffer, None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-rms-norm-residual",
            &[
                (u_buf, u_size),
                (&x.buffer, None),
                (&residual.buffer, None),
                (&weight.buffer, None),
                (&out_sum.buffer, None),
                (&out_norm.buffer, None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(
        "hephaestus-rms-norm-residual",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        },
    )
}

fn qk_norm_rope_kv_write_shader<T: DialectScalar<Wgsl>>(use_subgroups: bool) -> String {
    let (sg_builtins, reduce_body) = if use_subgroups {
        (
            "\n    @builtin(subgroup_size) sg_size: u32,",
            r"        let sg_sum = subgroupAdd(sum_sq);
        var total_sq: f32 = 0.0;
        if (sg_size == 32u) {
            total_sq = sg_sum;
        } else {
            red[tid] = sum_sq;
            workgroupBarrier();
            if (tid < 16u) { red[tid] = red[tid] + red[tid + 16u]; }
            workgroupBarrier();
            if (tid < 8u) { red[tid] = red[tid] + red[tid + 8u]; }
            workgroupBarrier();
            if (tid < 4u) { red[tid] = red[tid] + red[tid + 4u]; }
            workgroupBarrier();
            if (tid < 2u) { red[tid] = red[tid] + red[tid + 2u]; }
            workgroupBarrier();
            total_sq = red[0] + red[1];
        }
        let scale = inverseSqrt(total_sq / f32(d_head) + params.eps);",
        )
    } else {
        (
            "",
            r"        red[tid] = sum_sq;
        workgroupBarrier();
        if (tid < 16u) { red[tid] = red[tid] + red[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u) { red[tid] = red[tid] + red[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u) { red[tid] = red[tid] + red[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u) { red[tid] = red[tid] + red[tid + 2u]; }
        workgroupBarrier();
        let total_sq = red[0] + red[1];
        let scale = inverseSqrt(total_sq / f32(d_head) + params.eps);",
        )
    };

    format!(
        r#"{prelude}
struct QkNormRopeKvWriteMeta {{
    batch: u32,
    seq_len: u32,
    n_q: u32,
    n_kv: u32,
    d_head: u32,
    pos_offset: u32,
    kv_stride: u32,
    kv_write_offset: u32,
    eps: f32,
    apply_qk_norm: u32,
    _pad0: u32,
    _pad1: u32,
}}

@group(0) @binding(0) var<uniform> params: QkNormRopeKvWriteMeta;
@group(0) @binding(1) var<storage, read> qkv: array<{ty}>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<{ty}>;
@group(0) @binding(3) var<storage, read> k_norm_w: array<{ty}>;
@group(0) @binding(4) var<storage, read> cos_tbl: array<{ty}>;
@group(0) @binding(5) var<storage, read> sin_tbl: array<{ty}>;
@group(0) @binding(6) var<storage, read_write> q_out: array<{ty}>;
@group(0) @binding(7) var<storage, read_write> k_cache: array<{ty}>;
@group(0) @binding(8) var<storage, read_write> v_cache: array<{ty}>;

var<workgroup> head_buf: array<f32, 256>;
var<workgroup> red: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let head_idx = wid.x;
    let s = wid.y;
    let b = wid.z;
    let tid = lid.x;

    let n_q = params.n_q;
    let n_kv = params.n_kv;
    let total_heads = n_q + 2u * n_kv;
    if (head_idx >= total_heads || s >= params.seq_len || b >= params.batch) {{
        return;
    }}
    let d_head = params.d_head;
    let half_dim = d_head >> 1u;
    let src_base = ((b * params.seq_len + s) * total_heads + head_idx) * d_head;

    if (head_idx >= n_q + n_kv) {{
        // V head: direct copy into v_cache[b, kv_h, kv_write_offset + s, :]
        let kv_h = head_idx - (n_q + n_kv);
        let dst_base = ((b * n_kv + kv_h) * params.kv_stride + (params.kv_write_offset + s)) * d_head;
        for (var d: u32 = tid; d < d_head; d = d + 32u) {{
            v_cache[dst_base + d] = qkv[src_base + d];
        }}
        return;
    }}

    let is_q = head_idx < n_q;
    var sum_sq: f32 = 0.0;
    for (var d: u32 = tid; d < d_head; d = d + 32u) {{
        let v = f32(qkv[src_base + d]);
        head_buf[d] = v;
        sum_sq = sum_sq + v * v;
    }}
    if (params.apply_qk_norm != 0u) {{
{reduce_body}
        for (var d: u32 = tid; d < d_head; d = d + 32u) {{
            let w = select(f32(k_norm_w[d]), f32(q_norm_w[d]), is_q);
            head_buf[d] = head_buf[d] * scale * w;
        }}
    }}
    workgroupBarrier();

    let rope_row = (params.pos_offset + s) * half_dim;
    if (is_q) {{
        let dst_base = ((b * n_q + head_idx) * params.seq_len + s) * d_head;
        for (var d: u32 = tid; d < half_dim; d = d + 32u) {{
            let x0 = head_buf[d];
            let x1 = head_buf[d + half_dim];
            let c = f32(cos_tbl[rope_row + d]);
            let sn = f32(sin_tbl[rope_row + d]);
            q_out[dst_base + d] = {ty}(x0 * c - x1 * sn);
            q_out[dst_base + d + half_dim] = {ty}(x1 * c + x0 * sn);
        }}
    }} else {{
        let kv_h = head_idx - n_q;
        let dst_base = ((b * n_kv + kv_h) * params.kv_stride + (params.kv_write_offset + s)) * d_head;
        for (var d: u32 = tid; d < half_dim; d = d + 32u) {{
            let x0 = head_buf[d];
            let x1 = head_buf[d + half_dim];
            let c = f32(cos_tbl[rope_row + d]);
            let sn = f32(sin_tbl[rope_row + d]);
            k_cache[dst_base + d] = {ty}(x0 * c - x1 * sn);
            k_cache[dst_base + d + half_dim] = {ty}(x1 * c + x0 * sn);
        }}
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_qk_norm_rope_kv_write<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    qkv: &WgpuBuffer<T>,
    q_norm_weight: &WgpuBuffer<T>,
    k_norm_weight: &WgpuBuffer<T>,
    cos: &WgpuBuffer<T>,
    sin: &WgpuBuffer<T>,
    q_out: &WgpuBuffer<T>,
    k_cache: &WgpuBuffer<T>,
    v_cache: &WgpuBuffer<T>,
    cfg: QkNormRopeKvWriteConfig,
) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "F16 qk_norm_rope_kv_write requires DeviceFeature::ShaderF16".to_string(),
        });
    }
    validate_qk_norm_rope_kv_write_config(
        qkv.len(),
        q_norm_weight.len(),
        k_norm_weight.len(),
        cos.len(),
        sin.len(),
        q_out.len(),
        k_cache.len(),
        v_cache.len(),
        cfg,
    )?;
    let outputs = [q_out, k_cache, v_cache];
    let inputs = [qkv, q_norm_weight, k_norm_weight, cos, sin];
    let output_aliases_input = outputs
        .iter()
        .any(|o| inputs.iter().any(|inp| o.aliases(inp)));
    if q_out.aliases(k_cache)
        || q_out.aliases(v_cache)
        || k_cache.aliases(v_cache)
        || output_aliases_input
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "qk_norm_rope_kv_write outputs must not alias inputs or each other"
                .to_string(),
        });
    }
    if cfg.batch == 0 || cfg.seq_len == 0 || cfg.d_head == 0 || (cfg.n_q == 0 && cfg.n_kv == 0) {
        return Ok(());
    }
    let max_storage = device.limits().max_storage_buffers_per_shader_stage;
    if max_storage < 8 {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "qk_norm_rope_kv_write requires max_storage_buffers_per_shader_stage >= 8, device has {max_storage}"
            ),
        });
    }
    let total_heads = cfg.n_q + 2 * cfg.n_kv;
    let wg_x = to_u32(total_heads, "qk_norm_rope_kv_write workgroups_x")?;
    let wg_y = to_u32(cfg.seq_len, "qk_norm_rope_kv_write workgroups_y")?;
    let wg_z = to_u32(cfg.batch, "qk_norm_rope_kv_write workgroups_z")?;
    if wg_x > MAX_WORKGROUPS_PER_DIM
        || wg_y > MAX_WORKGROUPS_PER_DIM
        || wg_z > MAX_WORKGROUPS_PER_DIM
    {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "qk_norm_rope_kv_write grid ({wg_x}, {wg_y}, {wg_z}) exceeds per-dimension limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }

    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::QkNormRopeKvWrite);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_key = (
            TypeId::of::<QkNormRopeKvWriteKernel>(),
            TypeId::of::<T>(),
            1,
        );
        if let Ok(p) = try_cached_pipeline_with_layout(
            device,
            sg_key,
            "hephaestus-qk-norm-rope-kv-write-sg",
            bgl,
            || qk_norm_rope_kv_write_shader::<T>(true),
        ) {
            p
        } else {
            let fb_key = (
                TypeId::of::<QkNormRopeKvWriteKernel>(),
                TypeId::of::<T>(),
                0,
            );
            cached_pipeline_with_layout(
                device,
                fb_key,
                "hephaestus-qk-norm-rope-kv-write",
                bgl,
                || qk_norm_rope_kv_write_shader::<T>(false),
            )
        }
    } else {
        let fb_key = (
            TypeId::of::<QkNormRopeKvWriteKernel>(),
            TypeId::of::<T>(),
            0,
        );
        cached_pipeline_with_layout(
            device,
            fb_key,
            "hephaestus-qk-norm-rope-kv-write",
            bgl,
            || qk_norm_rope_kv_write_shader::<T>(false),
        )
    };

    let meta = QkNormRopeKvWriteMeta {
        batch: to_u32(cfg.batch, "qk_norm_rope_kv_write batch")?,
        seq_len: to_u32(cfg.seq_len, "qk_norm_rope_kv_write seq_len")?,
        n_q: to_u32(cfg.n_q, "qk_norm_rope_kv_write n_q")?,
        n_kv: to_u32(cfg.n_kv, "qk_norm_rope_kv_write n_kv")?,
        d_head: to_u32(cfg.d_head, "qk_norm_rope_kv_write d_head")?,
        pos_offset: to_u32(cfg.pos_offset, "qk_norm_rope_kv_write pos_offset")?,
        kv_stride: to_u32(cfg.kv_stride, "qk_norm_rope_kv_write kv_stride")?,
        kv_write_offset: to_u32(cfg.kv_write_offset, "qk_norm_rope_kv_write kv_write_offset")?,
        eps: cfg.eps,
        apply_qk_norm: u32::from(cfg.apply_qk_norm),
        _pad0: 0,
        _pad1: 0,
    };
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::QkNormRopeKvWrite,
        "hephaestus-qk-norm-rope-kv-write",
        &[
            (u_buf, u_size),
            (&qkv.buffer, None),
            (&q_norm_weight.buffer, None),
            (&k_norm_weight.buffer, None),
            (&cos.buffer, None),
            (&sin.buffer, None),
            (&q_out.buffer, None),
            (&k_cache.buffer, None),
            (&v_cache.buffer, None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-qk-norm-rope-kv-write",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        },
    )
}

fn q_norm_rope_shader<T: DialectScalar<Wgsl>>(use_subgroups: bool, in_place: bool) -> String {
    let (bindings, src_name, dst_name) = if in_place {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: QNormRopeMeta;\n\
                 @group(0) @binding(1) var<storage, read_write> data: array<{ty}>;\n\
                 @group(0) @binding(2) var<storage, read> q_norm_w: array<{ty}>;\n\
                 @group(0) @binding(3) var<storage, read> cos_tbl: array<{ty}>;\n\
                 @group(0) @binding(4) var<storage, read> sin_tbl: array<{ty}>;",
                ty = T::TYPE_TOKEN
            ),
            "data",
            "data",
        )
    } else {
        (
            format!(
                "@group(0) @binding(0) var<uniform> params: QNormRopeMeta;\n\
                 @group(0) @binding(1) var<storage, read> q_in: array<{ty}>;\n\
                 @group(0) @binding(2) var<storage, read> q_norm_w: array<{ty}>;\n\
                 @group(0) @binding(3) var<storage, read> cos_tbl: array<{ty}>;\n\
                 @group(0) @binding(4) var<storage, read> sin_tbl: array<{ty}>;\n\
                 @group(0) @binding(5) var<storage, read_write> q_out: array<{ty}>;",
                ty = T::TYPE_TOKEN
            ),
            "q_in",
            "q_out",
        )
    };
    let (sg_builtins, reduce_body) = if use_subgroups {
        (
            "\n    @builtin(subgroup_size) sg_size: u32,",
            r"        let sg_sum = subgroupAdd(sum_sq);
        var total_sq: f32 = 0.0;
        if (sg_size == 32u) {
            total_sq = sg_sum;
        } else {
            red[tid] = sum_sq;
            workgroupBarrier();
            if (tid < 16u) { red[tid] = red[tid] + red[tid + 16u]; }
            workgroupBarrier();
            if (tid < 8u) { red[tid] = red[tid] + red[tid + 8u]; }
            workgroupBarrier();
            if (tid < 4u) { red[tid] = red[tid] + red[tid + 4u]; }
            workgroupBarrier();
            if (tid < 2u) { red[tid] = red[tid] + red[tid + 2u]; }
            workgroupBarrier();
            total_sq = red[0] + red[1];
        }
        let scale = inverseSqrt(total_sq / f32(d_head) + params.eps);",
        )
    } else {
        (
            "",
            r"        red[tid] = sum_sq;
        workgroupBarrier();
        if (tid < 16u) { red[tid] = red[tid] + red[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u) { red[tid] = red[tid] + red[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u) { red[tid] = red[tid] + red[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u) { red[tid] = red[tid] + red[tid + 2u]; }
        workgroupBarrier();
        let total_sq = red[0] + red[1];
        let scale = inverseSqrt(total_sq / f32(d_head) + params.eps);",
        )
    };
    format!(
        r#"{prelude}
struct QNormRopeMeta {{
    batch: u32,
    n_q: u32,
    seq_len: u32,
    d_head: u32,
    pos_offset: u32,
    eps: f32,
    apply_q_norm: u32,
    _pad0: u32,
}}

{bindings}

var<workgroup> head_buf: array<f32, 256>;
var<workgroup> red: array<f32, 32>;

@compute @workgroup_size(32)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,{sg_builtins}
) {{
    let h = wid.x;
    let s = wid.y;
    let b = wid.z;
    let tid = lid.x;
    if (h >= params.n_q || s >= params.seq_len || b >= params.batch) {{
        return;
    }}
    let d_head = params.d_head;
    let half_dim = d_head >> 1u;
    let base = ((b * params.n_q + h) * params.seq_len + s) * d_head;
    var sum_sq: f32 = 0.0;
    for (var d: u32 = tid; d < d_head; d = d + 32u) {{
        let v = f32({src_name}[base + d]);
        head_buf[d] = v;
        sum_sq = sum_sq + v * v;
    }}
    if (params.apply_q_norm != 0u) {{
{reduce_body}
        for (var d: u32 = tid; d < d_head; d = d + 32u) {{
            head_buf[d] = head_buf[d] * scale * f32(q_norm_w[d]);
        }}
    }}
    workgroupBarrier();
    let rope_row = (params.pos_offset + s) * half_dim;
    for (var d: u32 = tid; d < half_dim; d = d + 32u) {{
        let x0 = head_buf[d];
        let x1 = head_buf[d + half_dim];
        let c = f32(cos_tbl[rope_row + d]);
        let sn = f32(sin_tbl[rope_row + d]);
        {dst_name}[base + d] = {ty}(x0 * c - x1 * sn);
        {dst_name}[base + d + half_dim] = {ty}(x1 * c + x0 * sn);
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q_norm_rope<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    q: &WgpuBuffer<T>,
    q_norm_weight: &WgpuBuffer<T>,
    cos: &WgpuBuffer<T>,
    sin: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    batch: usize,
    n_q: usize,
    seq_len: usize,
    d_head: usize,
    pos_offset: usize,
    eps: f32,
    apply_q_norm: bool,
) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "F16 q_norm_rope requires DeviceFeature::ShaderF16".to_string(),
        });
    }
    validate_rope_shape(
        q.len(),
        cos.len(),
        sin.len(),
        out.len(),
        batch,
        n_q,
        seq_len,
        d_head,
        pos_offset,
    )?;
    if !eps.is_finite() || eps < 0.0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("q_norm_rope eps must be finite and >= 0, got {eps}"),
        });
    }
    if apply_q_norm && q_norm_weight.len() != d_head {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "q_norm_rope q_norm_weight len ({}) != d_head ({d_head})",
                q_norm_weight.len()
            ),
        });
    }
    if d_head > 256 {
        return Err(HephaestusError::Unsupported {
            message: format!("q_norm_rope supports d_head <= 256, got {d_head}"),
        });
    }
    if out.aliases(q_norm_weight) || out.aliases(cos) || out.aliases(sin) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "q_norm_rope out must not alias q_norm_weight, cos, or sin".to_string(),
        });
    }
    if batch == 0 || n_q == 0 || seq_len == 0 || d_head == 0 {
        return Ok(());
    }
    let in_place = out.aliases(q);
    let required_storage = if in_place { 4 } else { 5 };
    let max_storage = device.limits().max_storage_buffers_per_shader_stage;
    if max_storage < required_storage {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "q_norm_rope requires max_storage_buffers_per_shader_stage >= {required_storage}, device has {max_storage}"
            ),
        });
    }
    let wg_x = to_u32(n_q, "q_norm_rope workgroups_x")?;
    let wg_y = to_u32(seq_len, "q_norm_rope workgroups_y")?;
    let wg_z = to_u32(batch, "q_norm_rope workgroups_z")?;
    if wg_x > MAX_WORKGROUPS_PER_DIM
        || wg_y > MAX_WORKGROUPS_PER_DIM
        || wg_z > MAX_WORKGROUPS_PER_DIM
    {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "q_norm_rope grid ({wg_x}, {wg_y}, {wg_z}) exceeds per-dimension limit ({MAX_WORKGROUPS_PER_DIM})"
            ),
        });
    }
    let layout_kind = if in_place {
        DynamicLayoutKind::QNormRopeInPlace
    } else {
        DynamicLayoutKind::MohRouterWeights
    };
    let marker = if in_place {
        TypeId::of::<QNormRopeInPlaceKernel>()
    } else {
        TypeId::of::<QNormRopeKernel>()
    };
    let bgl = device.dynamic_bind_group_layout(layout_kind);
    let pipeline = if device.supports_device_feature(DeviceFeature::Subgroups) {
        let sg_key = (marker, TypeId::of::<T>(), 1);
        if let Ok(p) =
            try_cached_pipeline_with_layout(device, sg_key, "hephaestus-q-norm-rope-sg", bgl, || {
                q_norm_rope_shader::<T>(true, in_place)
            })
        {
            p
        } else {
            let fb_key = (marker, TypeId::of::<T>(), 0);
            cached_pipeline_with_layout(device, fb_key, "hephaestus-q-norm-rope", bgl, || {
                q_norm_rope_shader::<T>(false, in_place)
            })
        }
    } else {
        let fb_key = (marker, TypeId::of::<T>(), 0);
        cached_pipeline_with_layout(device, fb_key, "hephaestus-q-norm-rope", bgl, || {
            q_norm_rope_shader::<T>(false, in_place)
        })
    };
    let meta = QNormRopeMeta {
        batch: wg_z,
        n_q: wg_x,
        seq_len: wg_y,
        d_head: to_u32(d_head, "q_norm_rope d_head")?,
        pos_offset: to_u32(pos_offset, "q_norm_rope pos_offset")?,
        eps,
        apply_q_norm: u32::from(apply_q_norm),
        _pad0: 0,
    };
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = if in_place {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q-norm-rope-ip-bg",
            &[
                (u_buf, u_size),
                (&out.buffer, None),
                (&q_norm_weight.buffer, None),
                (&cos.buffer, None),
                (&sin.buffer, None),
            ],
            cacheable,
        )
    } else {
        device.cached_dynamic_bind_group(
            layout_kind,
            "hephaestus-q-norm-rope-bg",
            &[
                (u_buf, u_size),
                (&q.buffer, None),
                (&q_norm_weight.buffer, None),
                (&cos.buffer, None),
                (&sin.buffer, None),
                (&out.buffer, None),
            ],
            cacheable,
        )
    };
    device.submit_pass_or_batch_retained(
        "hephaestus-q-norm-rope",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(wg_x, wg_y, wg_z);
        },
    )
}

/// WGPU device marker implementing [`hephaestus_core::RmsNormOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuRmsNormOps;

/// WGPU device marker implementing [`hephaestus_core::RotaryEmbeddingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuRotaryEmbeddingOps;

/// WGPU device marker implementing [`hephaestus_core::SwiGluOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuSwiGluOps;

macro_rules! impl_wgpu_llm_ops {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl RmsNormOps<WgpuDevice, $ty> for WgpuRmsNormOps {
                fn rms_norm_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    weight: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    dispatch_rms_norm(device, x, weight, out, rows, hidden, eps)
                }

                fn rms_norm_offset_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    x_offset: usize,
                    weight: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    dispatch_rms_norm_offset(device, x, x_offset, weight, out, rows, hidden, eps)
                }

                fn rms_norm_residual_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    residual: &WgpuBuffer<$ty>,
                    weight: &WgpuBuffer<$ty>,
                    out_sum: &WgpuBuffer<$ty>,
                    out_norm: &WgpuBuffer<$ty>,
                    rows: usize,
                    hidden: usize,
                    eps: f32,
                ) -> Result<()> {
                    dispatch_rms_norm_residual(
                        device, x, residual, weight, out_sum, out_norm, rows, hidden, eps,
                    )
                }
            }

            impl RotaryEmbeddingOps<WgpuDevice, $ty> for WgpuRotaryEmbeddingOps {
                fn rope_into(
                    &self,
                    device: &WgpuDevice,
                    x: &WgpuBuffer<$ty>,
                    cos: &WgpuBuffer<$ty>,
                    sin: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    batch: usize,
                    heads: usize,
                    seq_len: usize,
                    head_dim: usize,
                    pos_offset: usize,
                ) -> Result<()> {
                    dispatch_rope(device, x, cos, sin, out, batch, heads, seq_len, head_dim, pos_offset)
                }

                fn qk_norm_rope_kv_write_into(
                    &self,
                    device: &WgpuDevice,
                    qkv: &WgpuBuffer<$ty>,
                    q_norm_weight: &WgpuBuffer<$ty>,
                    k_norm_weight: &WgpuBuffer<$ty>,
                    cos: &WgpuBuffer<$ty>,
                    sin: &WgpuBuffer<$ty>,
                    q_out: &WgpuBuffer<$ty>,
                    k_cache: &WgpuBuffer<$ty>,
                    v_cache: &WgpuBuffer<$ty>,
                    cfg: QkNormRopeKvWriteConfig,
                ) -> Result<()> {
                    dispatch_qk_norm_rope_kv_write(
                        device,
                        qkv,
                        q_norm_weight,
                        k_norm_weight,
                        cos,
                        sin,
                        q_out,
                        k_cache,
                        v_cache,
                        cfg,
                    )
                }

                fn q_norm_rope_into(
                    &self,
                    device: &WgpuDevice,
                    q: &WgpuBuffer<$ty>,
                    q_norm_weight: &WgpuBuffer<$ty>,
                    cos: &WgpuBuffer<$ty>,
                    sin: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    batch: usize,
                    n_q: usize,
                    seq_len: usize,
                    d_head: usize,
                    pos_offset: usize,
                    eps: f32,
                    apply_q_norm: bool,
                ) -> Result<()> {
                    dispatch_q_norm_rope(
                        device,
                        q,
                        q_norm_weight,
                        cos,
                        sin,
                        out,
                        batch,
                        n_q,
                        seq_len,
                        d_head,
                        pos_offset,
                        eps,
                        apply_q_norm,
                    )
                }
            }

            impl SwiGluOps<WgpuDevice, $ty> for WgpuSwiGluOps {
                fn swiglu_into(
                    &self,
                    device: &WgpuDevice,
                    gate: &WgpuBuffer<$ty>,
                    up: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    len: usize,
                ) -> Result<()> {
                    dispatch_swiglu(device, gate, up, out, len)
                }
            }
        )+
    };
}

impl_wgpu_llm_ops!(f32, F16);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_llm_shaders_emit_prelude_and_f32_math() {
        let rms = rms_norm_shader::<F16>(true, false, false);
        assert!(rms.starts_with("enable f16;"), "{rms}");
        assert!(rms.contains("vec4<f32>"), "{rms}");
        assert!(rms.contains("inverseSqrt"), "{rms}");

        let rms_sg = rms_norm_shader::<F16>(true, true, true);
        assert!(rms_sg.starts_with("enable f16;"), "{rms_sg}");
        assert!(!rms_sg.contains("enable subgroups;"), "{rms_sg}");
        assert!(rms_sg.contains("subgroupAdd"), "{rms_sg}");

        let rope = rope_shader::<F16>(BlockWidth::DEFAULT, false);
        assert!(rope.starts_with("enable f16;"), "{rope}");
        assert!(rope.contains("f32(x[base])"), "{rope}");

        let rope_ip = rope_shader::<F16>(BlockWidth::DEFAULT, true);
        assert!(rope_ip.contains("f32(data[base])"), "{rope_ip}");

        let swiglu = swiglu_shader::<F16>(BlockWidth::DEFAULT, true, SwiGluAlias::None);
        assert!(swiglu.starts_with("enable f16;"), "{swiglu}");
        assert!(swiglu.contains("exp(-abs(g))"), "{swiglu}");

        for in_place in [false, true] {
            for use_sg in [false, true] {
                let src = q_norm_rope_shader::<F16>(use_sg, in_place);
                let module = wgpu::naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("q_norm_rope parse failed: {e}\n{src}"));
                let mut caps = wgpu::naga::valid::Capabilities::SHADER_FLOAT16;
                if use_sg {
                    caps |= wgpu::naga::valid::Capabilities::SUBGROUP;
                }
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    caps,
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("q_norm_rope validate failed: {e:?}\n{src}"));
            }
        }
    }
}
