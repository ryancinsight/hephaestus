//! WGPU implementation of [`hephaestus_core::ArgReduceOps`].
//!
//! One thread per output lane scans the full reduced axis in a plain loop —
//! parallelism is across lanes, not within one lane's scan. This is the
//! correctness-first cut (mirrors the host reference's tie-break rule
//! exactly); a lane-internal tree reduction is a follow-up performance item
//! if a workload needs it (`axis_len` large relative to lane count).
//!
//! `axis` and the comparison direction (argmax vs argmin) are baked into the
//! generated WGSL at pipeline-cache-key granularity, so each of the four
//! combinations (2 axes x {max, min}) monomorphizes to its own kernel with no
//! per-invocation branch.

use std::any::TypeId;

use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    ArgReduceOps, BlockWidth, DialectScalar, HephaestusError, Result, StridedView, Wgsl,
    validate_arg_reduce_shape,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{cached_pipeline, workgroups, workgroups_2d};
use crate::application::strided::{map_layout_err, to_i32, to_u32};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::ComputeDevice;

/// WGSL `ArgReduceMeta` uniform. Every field is a full `vec4` even though
/// only the first two lanes carry real shape/stride data: WGSL's uniform
/// address space requires each member aligned to its own size, and `vec4`
/// needs 16-byte alignment — a tighter `vec2` packing here would leave
/// `offsets` at a 24-byte offset, which the WGSL compiler would silently pad
/// to 32, desynchronizing this struct's byte layout from the Rust side's
/// (the bug this shape avoids: every cumulative offset is already a multiple
/// of 16, so no compiler-inserted padding can appear).
///
/// `in_shape`/`in_strides`/`out_strides` use lanes `[0]`/`[1]`; lanes
/// `[2]`/`[3]` are unused padding. `offsets` is
/// `[in_offset, out_offset, lane_count, _pad]`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArgReduceMeta {
    in_shape: [u32; 4],
    in_strides: [i32; 4],
    out_strides: [i32; 4],
    offsets: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<ArgReduceMeta>() == 64);

const WGSL_ARG_REDUCE_META: &str = r"struct ArgReduceMeta {
    in_shape: vec4<u32>,
    in_strides: vec4<i32>,
    out_strides: vec4<i32>,
    offsets: vec4<u32>,
}
";

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ArgReduceDirection {
    Max,
    Min,
}

const PARALLEL_THRESHOLD: usize = 256;
const TWO_STAGE_MAX_LANES: usize = 8;
const TWO_STAGE_MIN_AXIS_LEN: usize = 4096;
const TWO_STAGE_MAX_TILES: usize = 128;

struct ArgReduceKernel;
struct ArgReduceParallelKernel;
struct ArgReduceStage1Kernel;
struct ArgReduceStage2Kernel;

fn two_stage_tile_count(axis_len: usize) -> usize {
    let max_full_tiles = (axis_len / 256).max(2);
    axis_len
        .div_ceil(1024)
        .clamp(2, TWO_STAGE_MAX_TILES)
        .min(max_full_tiles)
}

fn arg_reduce_stage1_shader<T: DialectScalar<Wgsl>>(
    axis: usize,
    direction: ArgReduceDirection,
) -> String {
    let other = 1 - axis;
    let (better_strided, better_merge) = match direction {
        ArgReduceDirection::Max => (
            "cand > best_val || (cand == best_val && a < best_idx)",
            "cand > best_val || (cand == best_val && cand_idx < best_idx)",
        ),
        ArgReduceDirection::Min => (
            "cand < best_val || (cand == best_val && a < best_idx)",
            "cand < best_val || (cand == best_val && cand_idx < best_idx)",
        ),
    };
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> ameta: ArgReduceMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> partial_vals: array<{ty}>;
@group(0) @binding(3) var<storage, read_write> partial_idxs: array<u32>;

var<workgroup> shared_val: array<{ty}, 256>;
var<workgroup> shared_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let tile_id = wid.x;
    let lane = wid.y;
    let num_tiles = ameta.offsets.w;
    if (tile_id >= num_tiles || lane >= ameta.offsets.z) {{
        return;
    }}
    let tid = lid.x;
    let axis_len = ameta.in_shape[{axis}];
    let axis_stride = ameta.in_strides[{axis}];
    let lane_base = i32(ameta.offsets.x) + i32(lane) * ameta.in_strides[{other}];
    let step = num_tiles * 256u;

    // Invariant: `two_stage_tile_count` guarantees `num_tiles * 256 <= axis_len`,
    // so every thread's initial `start` index is strictly in bounds.
    let start = tile_id * 256u + tid;
    var best_val: {ty} = input[u32(lane_base + i32(start) * axis_stride)];
    var best_idx: u32 = start;
    for (var a: u32 = start + step; a < axis_len; a = a + step) {{
        let cand = input[u32(lane_base + i32(a) * axis_stride)];
        if ({better_strided}) {{
            best_val = cand;
            best_idx = a;
        }}
    }}

    shared_val[tid] = best_val;
    shared_idx[tid] = best_idx;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {{
        if (tid < stride) {{
            let cand = shared_val[tid + stride];
            let cand_idx = shared_idx[tid + stride];
            if ({better_merge}) {{
                best_val = cand;
                best_idx = cand_idx;
                shared_val[tid] = best_val;
                shared_idx[tid] = best_idx;
            }}
        }}
        workgroupBarrier();
    }}

    if (tid == 0u) {{
        let out_slot = lane * num_tiles + tile_id;
        partial_vals[out_slot] = best_val;
        partial_idxs[out_slot] = best_idx;
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_ARG_REDUCE_META,
        ty = T::TYPE_TOKEN,
        axis = axis,
        other = other,
        better_strided = better_strided,
        better_merge = better_merge,
    )
}

fn arg_reduce_stage2_shader<T: DialectScalar<Wgsl>>(
    axis: usize,
    direction: ArgReduceDirection,
) -> String {
    let other = 1 - axis;
    let better_merge = match direction {
        ArgReduceDirection::Max => "cand > best_val || (cand == best_val && cand_idx < best_idx)",
        ArgReduceDirection::Min => "cand < best_val || (cand == best_val && cand_idx < best_idx)",
    };
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> ameta: ArgReduceMeta;
@group(0) @binding(1) var<storage, read> partial_vals: array<{ty}>;
@group(0) @binding(2) var<storage, read> partial_idxs: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;

var<workgroup> shared_val: array<{ty}, 128>;
var<workgroup> shared_idx: array<u32, 128>;
var<workgroup> shared_valid: array<u32, 128>;

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let lane = wid.x;
    let num_tiles = ameta.offsets.w;
    if (lane >= ameta.offsets.z) {{
        return;
    }}
    let tid = lid.x;
    let base = lane * num_tiles;
    if (tid < num_tiles) {{
        shared_val[tid] = partial_vals[base + tid];
        shared_idx[tid] = partial_idxs[base + tid];
        shared_valid[tid] = 1u;
    }} else {{
        shared_valid[tid] = 0u;
    }}
    workgroupBarrier();

    for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {{
        if (tid < stride && shared_valid[tid + stride] != 0u) {{
            let cand = shared_val[tid + stride];
            let cand_idx = shared_idx[tid + stride];
            if (shared_valid[tid] == 0u) {{
                shared_val[tid] = cand;
                shared_idx[tid] = cand_idx;
                shared_valid[tid] = 1u;
            }} else {{
                let best_val = shared_val[tid];
                let best_idx = shared_idx[tid];
                if ({better_merge}) {{
                    shared_val[tid] = cand;
                    shared_idx[tid] = cand_idx;
                }}
            }}
        }}
        workgroupBarrier();
    }}

    if (tid == 0u) {{
        let out_off = i32(ameta.offsets.y) + i32(lane) * ameta.out_strides[{other}];
        out[u32(out_off)] = shared_idx[0u];
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_ARG_REDUCE_META,
        ty = T::TYPE_TOKEN,
        other = other,
        better_merge = better_merge,
    )
}

fn arg_reduce_shader<T: DialectScalar<Wgsl>>(
    width: BlockWidth,
    axis: usize,
    direction: ArgReduceDirection,
) -> String {
    let other = 1 - axis;
    let better = match direction {
        ArgReduceDirection::Max => "candidate > best_val",
        ArgReduceDirection::Min => "candidate < best_val",
    };
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> ameta: ArgReduceMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let lane = gid.x;
    if (lane >= ameta.offsets.z) {{
        return;
    }}
    let axis_len = ameta.in_shape[{axis}];
    let lane_base = i32(ameta.offsets.x) + i32(lane) * ameta.in_strides[{other}];
    var best_val: {ty} = input[u32(lane_base)];
    var best_idx: u32 = 0u;
    for (var a: u32 = 1u; a < axis_len; a = a + 1u) {{
        let candidate = input[u32(lane_base + i32(a) * ameta.in_strides[{axis}])];
        if ({better}) {{
            best_val = candidate;
            best_idx = a;
        }}
    }}
    let out_off = i32(ameta.offsets.y) + i32(lane) * ameta.out_strides[{other}];
    out[u32(out_off)] = best_idx;
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_ARG_REDUCE_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        axis = axis,
        other = other,
        better = better,
    )
}

fn arg_reduce_parallel_shader<T: DialectScalar<Wgsl>>(
    axis: usize,
    direction: ArgReduceDirection,
) -> String {
    let other = 1 - axis;
    let (better_strided, better_merge) = match direction {
        ArgReduceDirection::Max => (
            "cand > best_val || (cand == best_val && a < best_idx)",
            "cand > best_val || (cand == best_val && cand_idx < best_idx)",
        ),
        ArgReduceDirection::Min => (
            "cand < best_val || (cand == best_val && a < best_idx)",
            "cand < best_val || (cand == best_val && cand_idx < best_idx)",
        ),
    };
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> ameta: ArgReduceMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

var<workgroup> shared_val: array<{ty}, 256>;
var<workgroup> shared_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let lane = wid.y * nwg.x + wid.x;
    if (lane >= ameta.offsets.z) {{
        return;
    }}
    let tid = lid.x;
    let axis_len = ameta.in_shape[{axis}];
    let axis_stride = ameta.in_strides[{axis}];
    let lane_base = i32(ameta.offsets.x) + i32(lane) * ameta.in_strides[{other}];

    var best_val: {ty} = input[u32(lane_base + i32(tid) * axis_stride)];
    var best_idx: u32 = tid;
    for (var a: u32 = tid + 256u; a < axis_len; a = a + 256u) {{
        let cand = input[u32(lane_base + i32(a) * axis_stride)];
        if ({better_strided}) {{
            best_val = cand;
            best_idx = a;
        }}
    }}

    shared_val[tid] = best_val;
    shared_idx[tid] = best_idx;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {{
        if (tid < stride) {{
            let cand = shared_val[tid + stride];
            let cand_idx = shared_idx[tid + stride];
            if ({better_merge}) {{
                best_val = cand;
                best_idx = cand_idx;
                shared_val[tid] = best_val;
                shared_idx[tid] = best_idx;
            }}
        }}
        workgroupBarrier();
    }}

    if (tid == 0u) {{
        let out_off = i32(ameta.offsets.y) + i32(lane) * ameta.out_strides[{other}];
        out[u32(out_off)] = best_idx;
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_ARG_REDUCE_META,
        ty = T::TYPE_TOKEN,
        axis = axis,
        other = other,
        better_strided = better_strided,
        better_merge = better_merge,
    )
}

/// WGPU device marker implementing [`ArgReduceOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuArgReduceOps;

impl<T> ArgReduceOps<WgpuDevice, T> for WgpuArgReduceOps
where
    T: DialectScalar<Wgsl> + Pod + PartialOrd,
{
    fn argmax_axis_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<u32>, 2>,
    ) -> Result<()> {
        arg_reduce_into::<T>(
            device,
            input,
            axis,
            output,
            ArgReduceDirection::Max,
            BlockWidth::DEFAULT,
        )
    }

    fn argmin_axis_into(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, 2>,
        axis: usize,
        output: StridedView<'_, WgpuBuffer<u32>, 2>,
    ) -> Result<()> {
        arg_reduce_into::<T>(
            device,
            input,
            axis,
            output,
            ArgReduceDirection::Min,
            BlockWidth::DEFAULT,
        )
    }
}

fn arg_reduce_into<T>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, 2>,
    axis: usize,
    output: StridedView<'_, WgpuBuffer<u32>, 2>,
    direction: ArgReduceDirection,
    block_width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod,
{
    let in_layout = input.layout;
    let out_layout = output.layout;
    let (lanes, axis_len) = validate_arg_reduce_shape(axis, in_layout.shape(), out_layout.shape())?;

    in_layout
        .validate_storage_len(input.buffer.len)
        .map_err(map_layout_err)?;
    out_layout
        .validate_storage_len(output.buffer.len)
        .map_err(map_layout_err)?;
    if !out_layout.is_injective().map_err(map_layout_err)? {
        return Err(HephaestusError::DispatchFailed {
            message: "arg-reduce output layout must be non-overlapping".to_string(),
        });
    }
    if lanes == 0 {
        return Ok(());
    }

    let in_shape = in_layout.shape();
    let in_strides = in_layout.strides();
    let out_strides = out_layout.strides();
    if lanes <= TWO_STAGE_MAX_LANES && axis_len >= TWO_STAGE_MIN_AXIS_LEN {
        let num_tiles = two_stage_tile_count(axis_len);
        let num_tiles_u32 = to_u32(num_tiles, "arg-reduce num_tiles")?;
        let partial_len =
            lanes
                .checked_mul(num_tiles)
                .ok_or_else(|| HephaestusError::DispatchFailed {
                    message: "arg-reduce partial buffer length overflows usize".to_string(),
                })?;
        let meta = ArgReduceMeta {
            in_shape: [
                to_u32(in_shape[0], "input dimension")?,
                to_u32(in_shape[1], "input dimension")?,
                0,
                0,
            ],
            in_strides: [
                to_i32(in_strides[0], "input stride")?,
                to_i32(in_strides[1], "input stride")?,
                0,
                0,
            ],
            out_strides: [
                to_i32(out_strides[0], "output stride")?,
                to_i32(out_strides[1], "output stride")?,
                0,
                0,
            ],
            offsets: [
                to_u32(in_layout.offset(), "input offset")?,
                to_u32(out_layout.offset(), "output offset")?,
                to_u32(lanes, "dispatch size")?,
                num_tiles_u32,
            ],
        };
        let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<ArgReduceMeta>(1)?)?;
        device
            .queue()
            .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
        let partial_vals = device.alloc_uninitialized::<T>(partial_len)?;
        let partial_idxs = device.alloc_uninitialized::<u32>(partial_len)?;
        let dir_bit = u32::from(matches!(direction, ArgReduceDirection::Min));
        let key_suffix = (axis as u32) * 2 + dir_bit;
        let stage1_pipeline = cached_pipeline(
            device,
            (
                TypeId::of::<ArgReduceStage1Kernel>(),
                TypeId::of::<T>(),
                key_suffix,
            ),
            "hephaestus-arg-reduce-stage1",
            || arg_reduce_stage1_shader::<T>(axis, direction),
        );
        let stage2_pipeline = cached_pipeline(
            device,
            (
                TypeId::of::<ArgReduceStage2Kernel>(),
                TypeId::of::<T>(),
                key_suffix,
            ),
            "hephaestus-arg-reduce-stage2",
            || arg_reduce_stage2_shader::<T>(axis, direction),
        );
        let bg1 = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-arg-reduce-stage1"),
                layout: &stage1_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: input.buffer.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: partial_vals.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: partial_idxs.buffer.as_entire_binding(),
                    },
                ],
            });
        let bg2 = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-arg-reduce-stage2"),
                layout: &stage2_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: partial_vals.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: partial_idxs.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.buffer.buffer.as_entire_binding(),
                    },
                ],
            });
        let lanes_u32 = meta.offsets[2];
        return device.submit_pass_or_batch(
            "hephaestus-arg-reduce-2stage",
            [meta_buffer],
            |pass| {
                pass.set_pipeline(&stage1_pipeline);
                pass.set_bind_group(0, &bg1, &[]);
                pass.dispatch_workgroups(num_tiles_u32, lanes_u32, 1);
                pass.set_pipeline(&stage2_pipeline);
                pass.set_bind_group(0, &bg2, &[]);
                pass.dispatch_workgroups(lanes_u32, 1, 1);
            },
        );
    }

    let meta = ArgReduceMeta {
        in_shape: [
            to_u32(in_shape[0], "input dimension")?,
            to_u32(in_shape[1], "input dimension")?,
            0,
            0,
        ],
        in_strides: [
            to_i32(in_strides[0], "input stride")?,
            to_i32(in_strides[1], "input stride")?,
            0,
            0,
        ],
        out_strides: [
            to_i32(out_strides[0], "output stride")?,
            to_i32(out_strides[1], "output stride")?,
            0,
            0,
        ],
        offsets: [
            to_u32(in_layout.offset(), "input offset")?,
            to_u32(out_layout.offset(), "output offset")?,
            to_u32(lanes, "dispatch size")?,
            0,
        ],
    };

    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<ArgReduceMeta>(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));

    let use_parallel = axis_len >= PARALLEL_THRESHOLD;
    let pipeline = if use_parallel {
        cached_pipeline(
            device,
            (
                TypeId::of::<ArgReduceParallelKernel>(),
                TypeId::of::<T>(),
                (axis as u32) * 2 + u32::from(matches!(direction, ArgReduceDirection::Min)),
            ),
            "hephaestus-arg-reduce-parallel",
            || arg_reduce_parallel_shader::<T>(axis, direction),
        )
    } else {
        cached_pipeline(
            device,
            (
                TypeId::of::<ArgReduceKernel>(),
                TypeId::of::<T>(),
                // `axis` and `direction` fold into the block-width slot of the
                // shared `(TypeId, TypeId, u32)` cache key: distinct axes/
                // directions must never collide on one cached pipeline.
                block_width.get() * 4
                    + (axis as u32) * 2
                    + u32::from(matches!(direction, ArgReduceDirection::Min)),
            ),
            "hephaestus-arg-reduce",
            || arg_reduce_shader::<T>(block_width, axis, direction),
        )
    };

    let mut entries = BindGroupEntries::with_capacity(3);
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: meta_buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 1,
        resource: input.buffer.buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 2,
        resource: output.buffer.buffer.as_entire_binding(),
    });
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-arg-reduce"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
    drop(entries);

    if use_parallel {
        let total_groups = u32::try_from(lanes).map_err(|_| HephaestusError::DispatchFailed {
            message: format!("arg-reduce lane count {lanes} exceeds u32 workgroup range"),
        })?;
        let (groups_x, groups_y) = workgroups_2d(total_groups)?;
        device.submit_pass_or_batch("hephaestus-arg-reduce-parallel", [meta_buffer], |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        })
    } else {
        let groups = workgroups(lanes, block_width)?;
        device.submit_pass_or_batch("hephaestus-arg-reduce", [meta_buffer], |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arg_reduce_shaders_emit_f16_prelude_and_tie_break() {
        let scalar =
            arg_reduce_shader::<eunomia::F16>(BlockWidth::DEFAULT, 1, ArgReduceDirection::Max);
        assert!(scalar.starts_with("enable f16;"), "{scalar}");

        let parallel_max = arg_reduce_parallel_shader::<eunomia::F16>(1, ArgReduceDirection::Max);
        assert!(parallel_max.starts_with("enable f16;"), "{parallel_max}");
        assert!(
            parallel_max.contains("@workgroup_size(256)"),
            "{parallel_max}"
        );
        assert!(
            parallel_max.contains("cand > best_val || (cand == best_val && cand_idx < best_idx)"),
            "{parallel_max}"
        );

        let parallel_min = arg_reduce_parallel_shader::<f32>(0, ArgReduceDirection::Min);
        assert!(
            parallel_min.starts_with("struct ArgReduceMeta"),
            "{parallel_min}"
        );
        assert!(
            parallel_min.contains("cand < best_val || (cand == best_val && cand_idx < best_idx)"),
            "{parallel_min}"
        );
    }
}
