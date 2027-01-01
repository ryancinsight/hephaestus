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

/// One original workgroup spans every reflector row at this limit. Keep
/// the original short reduction path when a lane never needs a second load.
const SINGLE_COLUMN_MAX_ROWS: usize = 256;

#[inline]
pub(super) const fn use_single_column_q(rows: usize) -> bool {
    rows <= SINGLE_COLUMN_MAX_ROWS
}

pub(super) struct SingleColumnQKernel;

impl QKernel for SingleColumnQKernel {
    const COLUMNS_PER_GROUP: u32 = 1;

    fn shader_source() -> String {
        // Keep the qualified original arithmetic and reduction order intact.
        include_str!("q_accumulate_single.wgsl").to_owned()
    }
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

        // Materialize both original reduction levels across invocations.
        // A private four-term fold permits reassociation under Metal fast
        // math. Process 32 logical row lanes at a time: the lower/upper
        // physical halves supply the two operands to each shared pair.
        let slot = row_lane % 32u;
        let upper = row_lane / 32u;
        let next_slot = (slot + 1u) % 32u;
        let prev_slot = (slot + 31u) % 32u;
        let prev_index = 4u * prev_slot + col_lane;
        let next_index = 4u * next_slot + col_lane;
        var combined = f32(0.0);
        for (var row_half = 0u; row_half < 2u; row_half = row_half + 1u) {
            var pair = f32(0.0);
            // pair_index 0: p0+p2; pair_index 1: p1+p3.
            for (var pair_index = 0u; pair_index < 2u; pair_index = pair_index + 1u) {
                let lane = 32u * row_half + next_slot + 64u * pair_index + 128u * upper;
                var partial = f32(0.0);
                if (active_col) {
                    partial = partial_dot(k, col, span, lane, head);
                }
                sdata[tid] = partial;
                workgroupBarrier();
                if (upper == pair_index) {
                    // Both operands come from distinct other invocations.
                    pair = sdata[prev_index] + sdata[prev_index + 128u];
                }
                workgroupBarrier();
            }
            sdata[tid] = pair;
            workgroupBarrier();
            if (upper == row_half) {
                // Read the rounded first-level pair sums across invocations,
                // preserving the original width-64 fold before scratch reuse.
                combined = sdata[next_index] + sdata[next_index + 128u];
            }
            workgroupBarrier();
        }
        // The rotated ownership is a bijection onto the 64 remaining rows.
        sdata[4u * (32u * upper + next_slot) + col_lane] = combined;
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
