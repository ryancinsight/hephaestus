//! Kernel source of the volume ray line integral for C-family devices.
//!
//! CUDA and ROCm compile this one text; only the launch differs between them.

/// The `ray_line_integrals` kernel: `field`, `rays` and `out` pointers, then the
/// eleven `f32` lanes of
/// [`FieldGeometry::parameter_lanes`](crate::FieldGeometry::parameter_lanes) and
/// the three of [`FieldGeometry::far_corner`](crate::FieldGeometry::far_corner),
/// in metres, by value.
pub const C_FAMILY_RAY_INTEGRAL_SOURCE: &str = r#"
struct VolumeParams {
    float values[11];
    float far_corner[3];
};

// Narrow [*enter, *exit] to the part of the ray inside the closed slab
// [low, high] of one axis; false when none is. A ray parallel to the slab is
// decided by its coordinate alone: dividing by its zero direction would form
// 0 * inf on a face. NaN bounds, which only a NaN ray or an infinite one can
// give, fail both comparisons and miss.
__device__ bool clip_slab(
    float o,
    float d,
    float low,
    float high,
    float* enter,
    float* exit
) {
    if (d == 0.0f) {
        return low <= o && o <= high;
    }
    float a = (low - o) / d;
    float b = (high - o) / d;
    if (!(a <= b || b <= a)) {
        return false;
    }
    *enter = fmaxf(*enter, fminf(a, b));
    *exit = fminf(*exit, fmaxf(a, b));
    return true;
}

// Trilinear sample at node coordinates p. The march is clipped to the box, so
// a coordinate can leave the node range only by rounding; it is clamped back.
__device__ float sample_trilinear(
    const float* field,
    float3 p,
    unsigned int nx,
    unsigned int ny,
    unsigned int nz
) {
    p.x = fminf(fmaxf(p.x, 0.0f), (float)(nx - 1u));
    p.y = fminf(fmaxf(p.y, 0.0f), (float)(ny - 1u));
    p.z = fminf(fmaxf(p.z, 0.0f), (float)(nz - 1u));
    float3 f = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    unsigned int lx = (unsigned int)f.x;
    unsigned int ly = (unsigned int)f.y;
    unsigned int lz = (unsigned int)f.z;
    unsigned int hx = min(lx + 1u, nx - 1u);
    unsigned int hy = min(ly + 1u, ny - 1u);
    unsigned int hz = min(lz + 1u, nz - 1u);
    float3 t = make_float3(p.x - f.x, p.y - f.y, p.z - f.z);
    unsigned int i000 = (lx * ny + ly) * nz + lz;
    unsigned int i100 = (hx * ny + ly) * nz + lz;
    unsigned int i010 = (lx * ny + hy) * nz + lz;
    unsigned int i110 = (hx * ny + hy) * nz + lz;
    unsigned int i001 = (lx * ny + ly) * nz + hz;
    unsigned int i101 = (hx * ny + ly) * nz + hz;
    unsigned int i011 = (lx * ny + hy) * nz + hz;
    unsigned int i111 = (hx * ny + hy) * nz + hz;
    float c00 = field[i000] + (field[i100] - field[i000]) * t.x;
    float c10 = field[i010] + (field[i110] - field[i010]) * t.x;
    float c01 = field[i001] + (field[i101] - field[i001]) * t.x;
    float c11 = field[i011] + (field[i111] - field[i011]) * t.x;
    float c0 = c00 + (c10 - c00) * t.y;
    float c1 = c01 + (c11 - c01) * t.y;
    return c0 + (c1 - c0) * t.z;
}

extern "C" __global__ void ray_line_integrals(
    const float* field,
    const float* rays,
    float* out,
    VolumeParams params
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n_rays = (unsigned int)params.values[3];
    if (i >= n_rays) {
        return;
    }
    unsigned int nx = (unsigned int)params.values[0];
    unsigned int ny = (unsigned int)params.values[1];
    unsigned int nz = (unsigned int)params.values[2];
    float3 origin = make_float3(params.values[4], params.values[5], params.values[6]);
    float3 spacing = make_float3(params.values[7], params.values[8], params.values[9]);
    float step = params.values[10];
    float3 o = make_float3(rays[i * 6u], rays[i * 6u + 1u], rays[i * 6u + 2u]);
    float3 d = make_float3(rays[i * 6u + 3u], rays[i * 6u + 4u], rays[i * 6u + 5u]);
    // A zero direction carries no world direction.
    if (d.x == 0.0f && d.y == 0.0f && d.z == 0.0f) {
        out[i] = 0.0f;
        return;
    }
    // Computed once on the host: contracting it here could move a face inward.
    float3 far_corner =
        make_float3(params.far_corner[0], params.far_corner[1], params.far_corner[2]);
    // The domain is the ray from its origin, so the chord starts at t = 0 for
    // an inside origin and a backward ray misses. At least one axis has a
    // nonzero direction and bounds the far end.
    float t_enter = 0.0f;
    float t_exit = 3.402823466e+38f;
    if (!clip_slab(o.x, d.x, origin.x, far_corner.x, &t_enter, &t_exit) ||
        !clip_slab(o.y, d.y, origin.y, far_corner.y, &t_enter, &t_exit) ||
        !clip_slab(o.z, d.z, origin.z, far_corner.z, &t_enter, &t_exit) ||
        t_exit < t_enter) {
        out[i] = 0.0f;
        return;
    }
    // The march length is in world units: scale the parameter chord by the
    // direction length so non-unit directions integrate field dl.
    float dir_len = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z);
    float param_len = t_exit - t_enter;
    float len = param_len * dir_len;
    if (!(len > 0.0f)) {
        out[i] = 0.0f;
        return;
    }
    unsigned int n = max((unsigned int)ceilf(len / step), 1u);
    float actual = len / (float)n;
    // March in parameter space but weight in world units: the midpoint
    // parameter advances by the parameter segment while each sample weighs
    // the world segment, so the march covers exactly the clamped chord.
    float t_step = param_len / (float)n;
    float acc = 0.0f;
    for (unsigned int s = 0u; s < n; ++s) {
        float tmid = t_enter + ((float)s + 0.5f) * t_step;
        float3 p = make_float3(
            (o.x + d.x * tmid - origin.x) / spacing.x,
            (o.y + d.y * tmid - origin.y) / spacing.y,
            (o.z + d.z * tmid - origin.z) / spacing.z
        );
        acc += sample_trilinear(field, p, nx, ny, nz);
    }
    out[i] = acc * actual;
}
"#;
