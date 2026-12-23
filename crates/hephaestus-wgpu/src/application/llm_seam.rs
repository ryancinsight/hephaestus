//! WGPU implementations of [`hephaestus_core::RmsNormOps`],
//! [`hephaestus_core::RotaryEmbeddingOps`], and [`hephaestus_core::SwiGluOps`]
//! for `f32` and `eunomia::F16` with `f32` internal math.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, Result, RmsNormOps,
    RotaryEmbeddingOps, SwiGluOps, Wgsl, validate_rms_norm_offset_shape, validate_rms_norm_shape,
    validate_rope_shape, validate_swiglu_shape,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{
    cached_pipeline, try_cached_pipeline, workgroups, workgroups_2d,
};
use crate::application::strided::to_u32;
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

struct RmsNormScalarKernel;
struct RmsNormVec4Kernel;
struct RmsNormInPlaceScalarKernel;
struct RmsNormInPlaceVec4Kernel;
struct RopeKernel;
struct RopeInPlaceKernel;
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
    if device.supports_device_feature(DeviceFeature::Subgroups)
        && let Ok(pipeline) = try_cached_pipeline(
            device,
            (marker, TypeId::of::<T>(), RMS_NORM_WG * 2 + 1),
            "hephaestus-rms-norm-sg",
            || rms_norm_shader::<T>(use_vec4, true, in_place),
        )
    {
        return pipeline;
    }
    cached_pipeline(
        device,
        (marker, TypeId::of::<T>(), RMS_NORM_WG * 2),
        "hephaestus-rms-norm",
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
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<RmsNormMeta>(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
    let pipeline = rms_norm_pipeline::<T>(device, use_vec4, in_place);
    let (groups_x, groups_y) = workgroups_2d(meta.rows)?;
    let label = if use_vec4 {
        "hephaestus-rms-norm-vec4"
    } else {
        "hephaestus-rms-norm"
    };
    let mut entries = BindGroupEntries::with_capacity(if in_place { 3 } else { 4 });
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: meta_buffer.as_entire_binding(),
    });
    if in_place {
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: out.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: weight.buffer.as_entire_binding(),
        });
    } else {
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: x.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: weight.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: out.buffer.as_entire_binding(),
        });
    }
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
    drop(entries);
    device.submit_pass_or_batch(label, [meta_buffer], |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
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
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<RopeMeta>(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
    let in_place = x.aliases(out);
    let marker = if in_place {
        TypeId::of::<RopeInPlaceKernel>()
    } else {
        TypeId::of::<RopeKernel>()
    };
    let pipeline = cached_pipeline(
        device,
        (marker, TypeId::of::<T>(), width.get()),
        "hephaestus-rope",
        || rope_shader::<T>(width, in_place),
    );
    let (groups_x, groups_y) = workgroups_2d(workgroups(total_pairs, width)?)?;
    let mut entries = BindGroupEntries::with_capacity(if in_place { 4 } else { 5 });
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: meta_buffer.as_entire_binding(),
    });
    if in_place {
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: out.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: cos.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: sin.buffer.as_entire_binding(),
        });
    } else {
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: x.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: cos.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: sin.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: out.buffer.as_entire_binding(),
        });
    }
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-rope"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
    drop(entries);
    device.submit_pass_or_batch("hephaestus-rope", [meta_buffer], |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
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
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<SwiGluMeta>(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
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
    let pipeline = cached_pipeline(
        device,
        (marker, TypeId::of::<T>(), width.get()),
        label,
        || swiglu_shader::<T>(width, use_vec4, alias),
    );
    let (groups_x, groups_y) = workgroups_2d(workgroups(item_count, width)?)?;
    let mut entries = BindGroupEntries::with_capacity(4);
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: meta_buffer.as_entire_binding(),
    });
    match alias {
        SwiGluAlias::None => {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: gate.buffer.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: up.buffer.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: out.buffer.as_entire_binding(),
            });
        }
        SwiGluAlias::Gate => {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: out.buffer.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: up.buffer.as_entire_binding(),
            });
        }
        SwiGluAlias::Up => {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: gate.buffer.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: out.buffer.as_entire_binding(),
            });
        }
        SwiGluAlias::Both => {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: out.buffer.as_entire_binding(),
            });
        }
    }
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
    drop(entries);
    device.submit_pass_or_batch(label, [meta_buffer], |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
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
    }
}
