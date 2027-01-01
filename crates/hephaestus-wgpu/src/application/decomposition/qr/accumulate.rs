//! Explicit Q accumulation from reflectors.

/// Packed metadata for the **Q** accumulation kernel.
#[repr(C)]
#[derive(Clone, Copy, eunomia::Pod, eunomia::Zeroable)]
pub(crate) struct QMeta {
    /// Row count *m* of the factored matrix, and the order of **Q**.
    pub(crate) m: u32,
    /// Column count *n*, the row stride of the packed factor.
    pub(crate) n: u32,
    /// Number of stored reflectors, `min(m, n)`.
    pub(crate) reflector_count: u32,
}

/// Per-reflector scalars the packed factor does not carry.
///
/// The head `v_k[k]` is displaced from the packed diagonal (which holds
/// `R[k][k]`), so it travels alongside β rather than being read from `packed`.
#[repr(C)]
#[derive(Clone, Copy, eunomia::Pod, eunomia::Zeroable)]
pub(crate) struct QReflector {
    /// Householder vector head component `v_k[k]`.
    pub(crate) head: f32,
    /// Householder scale factor `β_k = 2 / (v_kᵀ v_k)`.
    pub(crate) beta: f32,
}

// ---------------------------------------------------------------------------
// Q accumulation kernel:  Q ← H₁ (H₂ (⋯ (H_k · I)))
// ---------------------------------------------------------------------------

/// Each strategy supplies its shader and launch geometry together. Its
/// concrete TypeId is the pipeline cache identity; callers cannot choose
/// a different source or column count for an existing marker.
pub(super) trait QKernel: 'static {
    const COLUMNS_PER_GROUP: u32;
    fn shader_source() -> String;
}

/// Generate the tiled accumulation shader, retaining the original 256-way
/// per-column reduction tree.
fn q_accumulate_shader_source() -> String {
    r#"struct QMeta {
    m: u32,
    n: u32,
    reflector_count: u32,
}

struct QReflector {
    head: f32,
    beta: f32,
}

@group(0) @binding(0) var<storage, read>       packed: array<f32>;
@group(0) @binding(1) var<storage, read_write> q: array<f32>;
@group(0) @binding(2) var<storage, read>       reflectors: array<QReflector>;
@group(0) @binding(3) var<uniform>             params: QMeta;

var<workgroup> sdata: array<f32, 256>;

fn partial_dot(k: u32, col: u32, span: u32, lane: u32, head: f32) -> f32 {
    var partial = f32(0.0);
    var row = lane;
    while (row < span) {
        let r = k + row;
        var v = packed[r * params.n + k];
        if (row == 0u) { v = head; }
        partial = partial + v * q[r * params.m + col];
        row = row + 256u;
    }
    return partial;
}

@compute @workgroup_size(256)

fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_lane = tid / 4u;
    let col_lane = tid % 4u;
    let col = wid.x * 4u + col_lane;
    let active_col = col < params.m;
    let m = params.m;
    let n = params.n;

    // Reverse order: Q = H_1 (H_2 (... (H_k I))), so the last reflector
    // reaches the identity first.
    for (var idx = 0u; idx < params.reflector_count; idx = idx + 1u) {
        let k = params.reflector_count - 1u - idx;
        let head = reflectors[k].head;
        let beta = reflectors[k].beta;
        let span = m - k;

        // Each physical lane computes four original logical lane streams.
        // Preserve the r, r+256, ... accumulation and the old first two
        // tree levels (128, then 64) before the shared 64-way tree.
        var p0 = f32(0.0);
        var p1 = f32(0.0);
        var p2 = f32(0.0);
        var p3 = f32(0.0);
        if (active_col) {
            p0 = partial_dot(k, col, span, row_lane, head);
            p1 = partial_dot(k, col, span, row_lane + 64u, head);
            p2 = partial_dot(k, col, span, row_lane + 128u, head);
            p3 = partial_dot(k, col, span, row_lane + 192u, head);
        }
        sdata[tid] = (p0 + p2) + (p1 + p3);
        workgroupBarrier();
        for (var s = 32u; s > 0u; s = s >> 1u) {
            if (row_lane < s) { sdata[tid] = sdata[tid] + sdata[tid + s * 4u]; }
            workgroupBarrier();
        }
        let scaled = beta * sdata[col_lane];
        workgroupBarrier();

        // Distinct columns and row residues own disjoint Q cells. Inactive
        // tail columns still participate in every barrier; never skip β=0.
        if (active_col) {
            var row = row_lane;
            while (row < span) {
                let r = k + row;
                var v = packed[r * n + k];
                if (row == 0u) { v = head; }
                q[r * m + col] = q[r * m + col] - scaled * v;
                row = row + 64u;
            }
        }
        storageBarrier();
        workgroupBarrier();
    }
}
"#
    .to_string()
}

pub(super) struct QAccumulateKernel;

impl QKernel for QAccumulateKernel {
    const COLUMNS_PER_GROUP: u32 = 4;

    fn shader_source() -> String {
        q_accumulate_shader_source()
    }
}

// ---------------------------------------------------------------------------
// Inline panel Householder QR
// ---------------------------------------------------------------------------

// panel_qr_packed is re-exported from hephaestus_core::decomposition.

// ---------------------------------------------------------------------------
// Entry point 1 — host delegation
// ---------------------------------------------------------------------------
