//! Volume ray integrals: trilinearly-sampled line integrals of a 3-D scalar
//! field along a batch of rays.
//!
//! The computed-tomography / dose ray-trace primitive: for each ray, clip to the
//! field's node-centre bounding box, march `n = ceil(L/step)` midpoint samples of
//! the trilinearly-interpolated field, and return `Σ field(mid_s) · (L/n)` — the
//! discrete `∫ field dl` in world units. One GPU thread per ray, so a full
//! sinogram/beamlet batch dispatches in a single kernel with the field resident
//! on the device (upload the volume once, download one scalar per ray).
//!
//! Semantics match a midpoint ray-marcher exactly: rays that miss the box (or
//! graze with `L <= 0`), rays pointing away from the box, and zero directions
//! integrate to `0`; the parameter chord is clamped to the forward half-line
//! `t >= 0` and scaled by the direction length into world units, so non-unit
//! directions integrate the same world chord. The box is closed: a ray along a
//! face, edge or corner integrates like the ray just inside it, and a midpoint
//! that rounds just outside the node range is clamped to it.

use aequitas::systems::si::quantities::Length;

use crate::application::pipeline::{cached_pipeline, workgroups};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::{BlockWidth, ComputeDevice, Result, validate_ray_line_integrals};

pub use hephaestus_core::{FieldGeometry, RAY_STRIDE, Ray};

fn shader_source(width: BlockWidth) -> String {
    format!(
        r#"@group(0) @binding(0) var<storage, read> field: array<f32>;
@group(0) @binding(1) var<storage, read> rays: array<f32>;
// [nx, ny, nz, n_rays, origin xyz, spacing xyz, step, far corner xyz] — counts
// are exact f32s (validated < 2^24 host-side), keeping the kernel within the
// 4-storage-buffer per-stage device limit. The far corner is computed once on
// the host: contracting it here could move a face inward.
@group(0) @binding(2) var<storage, read> pf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

// Narrow the chord (enter, exit) to the part of the ray inside the closed slab
// [low, high] of one axis; a chord with exit < enter is a miss. A ray parallel
// to the slab is decided by its coordinate alone: WGSL defines neither the
// infinity of dividing by its zero direction nor min and max of a NaN.
fn clip_slab(chord: vec2<f32>, o: f32, d: f32, low: f32, high: f32) -> vec2<f32> {{
    if (d == 0.0) {{
        if (low <= o && o <= high) {{
            return chord;
        }}
        return vec2<f32>(1.0, 0.0);
    }}
    let a = (low - o) / d;
    let b = (high - o) / d;
    return vec2<f32>(max(chord.x, min(a, b)), min(chord.y, max(a, b)));
}}

// Trilinear sample at node coordinates. The march is clipped to the box, so a
// coordinate can leave the node range only by rounding; it is clamped back.
fn sample_trilinear(node: vec3<f32>, dims: vec3<u32>) -> f32 {{
    let p = clamp(node, vec3<f32>(0.0), vec3<f32>(dims - vec3<u32>(1u)));
    let f = floor(p);
    let lo = vec3<u32>(f);
    let hi = min(lo + vec3<u32>(1u), dims - vec3<u32>(1u));
    let t = p - f;
    let ny = dims.y;
    let nz = dims.z;
    let v000 = field[(lo.x * ny + lo.y) * nz + lo.z];
    let v100 = field[(hi.x * ny + lo.y) * nz + lo.z];
    let v010 = field[(lo.x * ny + hi.y) * nz + lo.z];
    let v110 = field[(hi.x * ny + hi.y) * nz + lo.z];
    let v001 = field[(lo.x * ny + lo.y) * nz + hi.z];
    let v101 = field[(hi.x * ny + lo.y) * nz + hi.z];
    let v011 = field[(lo.x * ny + hi.y) * nz + hi.z];
    let v111 = field[(hi.x * ny + hi.y) * nz + hi.z];
    let c00 = mix(v000, v100, t.x);
    let c10 = mix(v010, v110, t.x);
    let c01 = mix(v001, v101, t.x);
    let c11 = mix(v011, v111, t.x);
    let c0 = mix(c00, c10, t.y);
    let c1 = mix(c01, c11, t.y);
    return mix(c0, c1, t.z);
}}

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    let n_rays = u32(pf[3]);
    if (i >= n_rays) {{
        return;
    }}
    let o = vec3<f32>(rays[i * 6u], rays[i * 6u + 1u], rays[i * 6u + 2u]);
    let d = vec3<f32>(rays[i * 6u + 3u], rays[i * 6u + 4u], rays[i * 6u + 5u]);
    let dims = vec3<u32>(u32(pf[0]), u32(pf[1]), u32(pf[2]));
    let origin = vec3<f32>(pf[4], pf[5], pf[6]);
    let spacing = vec3<f32>(pf[7], pf[8], pf[9]);
    let step = pf[10];
    let bmin = origin;
    let bmax = vec3<f32>(pf[11], pf[12], pf[13]);

    // A zero direction carries no world direction.
    if (d.x == 0.0 && d.y == 0.0 && d.z == 0.0) {{
        out[i] = 0.0;
        return;
    }}

    // The domain is the ray from its origin, so the chord starts at t = 0 for
    // an inside origin and a backward ray misses. At least one axis has a
    // nonzero direction and bounds the far end.
    var chord = vec2<f32>(0.0, 3.402823466e+38);
    chord = clip_slab(chord, o.x, d.x, bmin.x, bmax.x);
    chord = clip_slab(chord, o.y, d.y, bmin.y, bmax.y);
    chord = clip_slab(chord, o.z, d.z, bmin.z, bmax.z);
    let t_enter = chord.x;
    let t_exit = chord.y;
    if (t_exit < t_enter) {{
        out[i] = 0.0;
        return;
    }}
    // The march length is in world units: scale the parameter chord by the
    // direction length so non-unit directions integrate field dl.
    let param_len = t_exit - t_enter;
    let len = param_len * length(d);
    if (!(len > 0.0)) {{
        out[i] = 0.0;
        return;
    }}
    let n = max(u32(ceil(len / step)), 1u);
    let actual = len / f32(n);
    // March in parameter space but weight in world units: the midpoint
    // parameter advances by the parameter segment while each sample weighs
    // the world segment, so the march covers exactly the clamped chord.
    let t_step = param_len / f32(n);
    var acc = 0.0;
    for (var s = 0u; s < n; s = s + 1u) {{
        let tmid = t_enter + (f32(s) + 0.5) * t_step;
        let p = (o + d * tmid - origin) / spacing;
        acc = acc + sample_trilinear(p, dims);
    }}
    out[i] = acc * actual;
}}
"#,
        wg = width.get(),
    )
}

/// Integrate `field` along each packed ray, writing one integral per ray to `out`.
///
/// `rays` holds [`RAY_STRIDE`] `f32`s per ray (`origin.xyz`, then a direction
/// of any non-zero length: the parameter chord is scaled by `|d|` so `step`
/// and the result are in world units. `out.len` selects the ray count; misses,
/// backward rays, and zero directions integrate to `0`.
///
/// # Errors
/// [`hephaestus_core::HephaestusError`] if `rays` is not
/// `out.len × RAY_STRIDE` long, the field length does not match
/// `geometry.dims()`, or dispatch fails.
pub fn ray_line_integrals_into(
    device: &WgpuDevice,
    field: &WgpuBuffer<f32>,
    geometry: FieldGeometry,
    rays: &WgpuBuffer<f32>,
    step: Length<f32>,
    out: &WgpuBuffer<f32>,
    width: BlockWidth,
) -> Result<()> {
    let n_rays = validate_ray_line_integrals(field.len, geometry, rays.len, out.len, step)?;
    if n_rays == 0 {
        return Ok(());
    }
    let mut lanes = [0.0; 14];
    let (values, far_corner) = lanes.split_at_mut(11);
    values.copy_from_slice(&geometry.parameter_lanes(n_rays, step));
    far_corner.copy_from_slice(&geometry.far_corner().map(Length::into_base));
    let pf = device.upload(&lanes)?;

    let groups = workgroups(n_rays, width)?;
    let key = (
        std::any::TypeId::of::<RayIntegralKernel>(),
        std::any::TypeId::of::<f32>(),
        width.get(),
    );
    let pipeline = cached_pipeline(device, key, "hephaestus-volume-ray-integral", || {
        shader_source(width)
    });

    encode_ray_integral(
        device,
        &pipeline,
        &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: field.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: rays.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: pf.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out.buffer.as_entire_binding(),
            },
        ],
        groups,
    )
}

/// Pipeline-cache key marker for the ray-integral kernel.
#[derive(Clone, Copy, Debug)]
struct RayIntegralKernel;

fn encode_ray_integral(
    device: &WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    entries: &[wgpu::BindGroupEntry<'_>],
    groups: u32,
) -> Result<()> {
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-volume-ray-integral"),
            layout: &pipeline.get_bind_group_layout(0),
            entries,
        });
    let mut encoder = device
        .inner()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hephaestus-volume-ray-integral"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hephaestus-volume-ray-integral"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    device.flush_batch()?;
    device.queue().submit(Some(encoder.finish()));
    Ok(())
}

/// Convenience wrapper allocating the output buffer.
///
/// # Errors
/// As [`ray_line_integrals_into`].
pub fn ray_line_integrals(
    device: &WgpuDevice,
    field: &WgpuBuffer<f32>,
    geometry: FieldGeometry,
    rays: &WgpuBuffer<f32>,
    n_rays: usize,
    step: Length<f32>,
    width: BlockWidth,
) -> Result<WgpuBuffer<f32>> {
    validate_ray_line_integrals(field.len, geometry, rays.len, n_rays, step)?;
    let out = device.alloc_uninitialized::<f32>(n_rays)?;
    ray_line_integrals_into(device, field, geometry, rays, step, &out, width)?;
    Ok(out)
}

/// Provider-owned implementation of [`hephaestus_core::RayIntegralOps`] for WGPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuRayIntegralOps;

impl hephaestus_core::RayIntegralOps<WgpuDevice> for WgpuRayIntegralOps {
    fn ray_line_integrals_into(
        &self,
        device: &WgpuDevice,
        field: &WgpuBuffer<f32>,
        geometry: hephaestus_core::FieldGeometry,
        rays: &WgpuBuffer<f32>,
        step: Length<f32>,
        out: &WgpuBuffer<f32>,
    ) -> hephaestus_core::Result<()> {
        ray_line_integrals_into(
            device,
            field,
            geometry,
            rays,
            step,
            out,
            BlockWidth::DEFAULT,
        )
    }
}
