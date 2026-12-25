//! WGPU implementation of [`hephaestus_core::EmbeddingOps`].
//!
//! One thread per output row. `indices` is itself device-resident data, so
//! an out-of-range index cannot be caught before dispatch the way a
//! host-known shape mismatch can — the kernel detects it and reports it
//! through a one-`u32` atomic error flag, downloaded after the dispatch
//! completes, rather than clamping or wrapping the index (error-handling
//! restraint: a data-dependent fault is surfaced, never silently masked).
//! The gather itself is skipped for any lane that trips the flag; its output
//! row is left at whatever `output` held on entry, which is irrelevant once
//! the call returns an error.
//!
//! The scatter-add backward runs two passes sharing one error flag: a
//! range-check pass (one thread per index) then the accumulate pass (one
//! thread per table row, sweeping all `n` positions in ascending order).
//! The split exists for the empty-table edge — with zero table rows no
//! accumulate thread runs, so only the dedicated check can observe a fault —
//! and keeps the accumulate inner loop free of range branches. WGSL has no
//! floating-point atomics, so the output-parallel scan (rather than an
//! input-parallel scatter, which would race on repeated indices) is what
//! makes the ascending-order contract executable at all.

use std::any::TypeId;

use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, ComputeDevice, DeviceBuffer, DeviceFeature, DialectScalar, EmbeddingOps,
    HephaestusError, Result, Wgsl, validate_embedding_gather_shape, validate_embedding_padding_idx,
    validate_embedding_scatter_add_shape,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{
    cached_pipeline, encode_compute_pass, try_cached_pipeline_with_layout, workgroups,
    workgroups_2d,
};
use crate::application::prepared::validate_buffer_owner;
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// WGSL `EmbeddingMeta` uniform: `[embedding_dim, num_embeddings, rows, padding_idx]`.
/// `padding_idx` is `u32::MAX` when no padding row is configured.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbeddingMeta {
    offsets: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<EmbeddingMeta>() == 16);

const WGSL_EMBEDDING_META: &str = r"struct EmbeddingMeta {
    offsets: vec4<u32>,
}
";

struct EmbeddingGatherKernel;
struct EmbeddingGatherUncheckedKernel;
struct EmbeddingGatherUncheckedVec4Kernel;

fn gather_unchecked_shader<T: DialectScalar<Wgsl>>(width: BlockWidth, use_vec4: bool) -> String {
    let (decl_ty, dim_expr, idx_guard) = if use_vec4 {
        (
            format!("vec4<{}>", T::TYPE_TOKEN),
            "gmeta.offsets.x >> 2u",
            "idx >= num_embeddings",
        )
    } else {
        (
            T::TYPE_TOKEN.to_string(),
            "gmeta.offsets.x",
            "idx >= num_embeddings",
        )
    };
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> gmeta: EmbeddingMeta;
@group(0) @binding(1) var<storage, read> emb_table: array<{decl_ty}>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<{decl_ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let dim_items = {dim_expr};
    let rows = gmeta.offsets.z;
    let total = rows * dim_items;
    let max_g = total / {wg}u + select(0u, 1u, (total % {wg}u) != 0u);
    let g = wid.y * nwg.x + wid.x;
    if (g >= max_g) {{
        return;
    }}
    let linear = g * {wg}u + lid.x;
    if (linear >= total) {{
        return;
    }}
    let row = linear / dim_items;
    let d = linear % dim_items;
    let num_embeddings = gmeta.offsets.y;
    let idx = indices[row];
    if ({idx_guard}) {{
        return;
    }}
    out[linear] = emb_table[idx * dim_items + d];
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_EMBEDDING_META,
        wg = width.get(),
    )
}

fn gather_shader<T: DialectScalar<Wgsl>>(width: BlockWidth) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> gmeta: EmbeddingMeta;
@group(0) @binding(1) var<storage, read> emb_table: array<{ty}>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> error_flag: atomic<u32>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= gmeta.offsets.z) {{
        return;
    }}
    let dim = gmeta.offsets.x;
    let num_embeddings = gmeta.offsets.y;
    let idx = indices[i];
    if (idx >= num_embeddings) {{
        atomicStore(&error_flag, 1u);
        return;
    }}
    let table_base = idx * dim;
    let out_base = i * dim;
    for (var d: u32 = 0u; d < dim; d = d + 1u) {{
        out[out_base + d] = emb_table[table_base + d];
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_EMBEDDING_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
    )
}

struct EmbeddingScatterCheckKernel;

fn scatter_check_shader(width: BlockWidth) -> String {
    format!(
        r#"{meta}
@group(0) @binding(0) var<uniform> gmeta: EmbeddingMeta;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> error_flag: atomic<u32>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= gmeta.offsets.z) {{
        return;
    }}
    if (indices[i] >= gmeta.offsets.y) {{
        atomicStore(&error_flag, 1u);
    }}
}}
"#,
        meta = WGSL_EMBEDDING_META,
        wg = width.get(),
    )
}

struct EmbeddingScatterAccumulateKernel;
struct EmbeddingScatterUncheckedKernel;

fn scatter_accumulate_shader<T: DialectScalar<Wgsl>>(width: BlockWidth) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> gmeta: EmbeddingMeta;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> grad_output: array<{ty}>;
@group(0) @binding(3) var<storage, read_write> grad_table: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let e = gid.x;
    if (e >= gmeta.offsets.y || e == gmeta.offsets.w) {{
        return;
    }}
    let dim = gmeta.offsets.x;
    let n = gmeta.offsets.z;
    let table_base = e * dim;
    for (var d: u32 = 0u; d < dim; d = d + 1u) {{
        var acc = grad_table[table_base + d];
        for (var i: u32 = 0u; i < n; i = i + 1u) {{
            if (indices[i] == e) {{
                acc = acc + grad_output[i * dim + d];
            }}
        }}
        grad_table[table_base + d] = acc;
    }}
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_EMBEDDING_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
    )
}

fn scatter_accumulate_unchecked_shader<T: DialectScalar<Wgsl>>(width: BlockWidth) -> String {
    format!(
        r#"{prelude}{meta}
@group(0) @binding(0) var<uniform> gmeta: EmbeddingMeta;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> grad_output: array<{ty}>;
@group(0) @binding(3) var<storage, read_write> grad_table: array<{ty}>;

@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let dim = gmeta.offsets.x;
    let num_embeddings = gmeta.offsets.y;
    let n = gmeta.offsets.z;
    let padding_idx = gmeta.offsets.w;
    let total = num_embeddings * dim;
    let max_g = total / {wg}u + select(0u, 1u, (total % {wg}u) != 0u);
    let g = wid.y * nwg.x + wid.x;
    if (g >= max_g) {{
        return;
    }}
    let linear = g * {wg}u + lid.x;
    if (linear >= total) {{
        return;
    }}
    let e = linear / dim;
    if (e >= num_embeddings || e == padding_idx) {{
        return;
    }}
    let d = linear % dim;
    var acc = grad_table[linear];
    for (var i: u32 = 0u; i < n; i = i + 1u) {{
        if (indices[i] == e) {{
            acc = acc + grad_output[i * dim + d];
        }}
    }}
    grad_table[linear] = acc;
}}
"#,
        prelude = T::PRELUDE,
        meta = WGSL_EMBEDDING_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
    )
}

/// WGPU device marker implementing [`EmbeddingOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuEmbeddingOps;

impl<T> EmbeddingOps<WgpuDevice, T> for WgpuEmbeddingOps
where
    T: DialectScalar<Wgsl> + Pod,
{
    fn gather_into(
        &self,
        device: &WgpuDevice,
        table: &WgpuBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &WgpuBuffer<u32>,
        output: &WgpuBuffer<T>,
    ) -> Result<()> {
        let rows = validate_embedding_gather_shape(
            table.len(),
            num_embeddings,
            embedding_dim,
            indices.len(),
            output.len(),
        )?;
        if rows == 0 {
            return Ok(());
        }
        let block_width = BlockWidth::DEFAULT;

        let meta = EmbeddingMeta {
            offsets: [
                to_u32(embedding_dim, "embedding dimension")?,
                to_u32(num_embeddings, "embedding count")?,
                to_u32(rows, "dispatch size")?,
                u32::MAX,
            ],
        };
        let error_flag = device.alloc_zeroed::<u32>(1)?;

        let pipeline = cached_pipeline(
            device,
            (
                TypeId::of::<EmbeddingGatherKernel>(),
                TypeId::of::<T>(),
                block_width.get(),
            ),
            "hephaestus-embedding-gather",
            || gather_shader::<T>(block_width),
        );

        let groups = workgroups(rows, block_width)?;
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let mut entries = BindGroupEntries::with_capacity(5);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: meta_binding.as_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: table.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: indices.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: output.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: error_flag.buffer.as_entire_binding(),
        });
        let bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-embedding-gather"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        drop(entries);

        device.submit_pass_or_batch_retained(
            "hephaestus-embedding-gather",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            },
        )?;

        let mut flag_host = [0u32; 1];
        device.download(&error_flag, &mut flag_host)?;
        if flag_host[0] != 0 {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "embedding gather encountered an index out of range for \
                     {num_embeddings} embeddings"
                ),
            });
        }
        Ok(())
    }

    fn gather_into_unchecked(
        &self,
        device: &WgpuDevice,
        table: &WgpuBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &WgpuBuffer<u32>,
        output: &WgpuBuffer<T>,
    ) -> Result<()> {
        let rows = validate_embedding_gather_shape(
            table.len(),
            num_embeddings,
            embedding_dim,
            indices.len(),
            output.len(),
        )?;
        if rows == 0 || embedding_dim == 0 {
            return Ok(());
        }
        let block_width = BlockWidth::DEFAULT;
        let vec4_bytes = 4 * core::mem::size_of::<T>() as u64;
        let use_vec4 = embedding_dim.is_multiple_of(4)
            && table.buffer.size().is_multiple_of(vec4_bytes)
            && output.buffer.size().is_multiple_of(vec4_bytes);
        let dim_items = if use_vec4 {
            embedding_dim / 4
        } else {
            embedding_dim
        };
        let total = rows
            .checked_mul(dim_items)
            .ok_or_else(|| HephaestusError::DispatchFailed {
                message: "embedding gather total item count overflows usize".to_string(),
            })?;
        let _total_u32 = to_u32(total, "embedding gather total items")?;
        let meta = EmbeddingMeta {
            offsets: [
                to_u32(embedding_dim, "embedding dimension")?,
                to_u32(num_embeddings, "embedding count")?,
                to_u32(rows, "dispatch size")?,
                u32::MAX,
            ],
        };
        let marker = if use_vec4 {
            TypeId::of::<EmbeddingGatherUncheckedVec4Kernel>()
        } else {
            TypeId::of::<EmbeddingGatherUncheckedKernel>()
        };
        let label = if use_vec4 {
            "hephaestus-embedding-gather-unchecked-vec4"
        } else {
            "hephaestus-embedding-gather-unchecked"
        };
        let pipeline = cached_pipeline(
            device,
            (marker, TypeId::of::<T>(), block_width.get()),
            label,
            || gather_unchecked_shader::<T>(block_width, use_vec4),
        );
        let (groups_x, groups_y) = workgroups_2d(workgroups(total, block_width)?)?;
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let mut entries = BindGroupEntries::with_capacity(4);
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: meta_binding.as_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: table.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: indices.buffer.as_entire_binding(),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: output.buffer.as_entire_binding(),
        });
        let bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        drop(entries);
        device.submit_pass_or_batch_retained(label, meta_binding.into_retained(), |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        })
    }

    fn scatter_add_into(
        &self,
        device: &WgpuDevice,
        grad_table: &WgpuBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &WgpuBuffer<u32>,
        grad_output: &WgpuBuffer<T>,
    ) -> Result<()> {
        self.scatter_add_into_with_padding(
            device,
            grad_table,
            num_embeddings,
            embedding_dim,
            indices,
            grad_output,
            None,
        )
    }

    fn scatter_add_into_with_padding(
        &self,
        device: &WgpuDevice,
        grad_table: &WgpuBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &WgpuBuffer<u32>,
        grad_output: &WgpuBuffer<T>,
        padding_idx: Option<usize>,
    ) -> Result<()> {
        let updates = validate_embedding_scatter_add_shape(
            grad_table.len(),
            num_embeddings,
            embedding_dim,
            indices.len(),
            grad_output.len(),
        )?;
        let padding_idx = validate_embedding_padding_idx(padding_idx, num_embeddings)?;
        if updates == 0 {
            return Ok(());
        }
        let block_width = BlockWidth::DEFAULT;
        let padding_u32 = padding_idx
            .map(|idx| to_u32(idx, "embedding padding index"))
            .transpose()?
            .unwrap_or(u32::MAX);

        let meta = EmbeddingMeta {
            offsets: [
                to_u32(embedding_dim, "embedding dimension")?,
                to_u32(num_embeddings, "embedding count")?,
                to_u32(updates, "dispatch size")?,
                padding_u32,
            ],
        };
        let error_flag = device.alloc_zeroed::<u32>(1)?;

        // Pass 1: range-check every index. This also covers the empty-table
        // edge, where no accumulate thread runs to observe a fault.
        let check_pipeline = cached_pipeline(
            device,
            (
                TypeId::of::<EmbeddingScatterCheckKernel>(),
                TypeId::of::<()>(),
                block_width.get(),
            ),
            "hephaestus-embedding-scatter-check",
            || scatter_check_shader(block_width),
        );
        let check_groups = workgroups(updates, block_width)?;
        let accumulate_setup = if num_embeddings > 0 {
            let accumulate_pipeline = cached_pipeline(
                device,
                (
                    TypeId::of::<EmbeddingScatterAccumulateKernel>(),
                    TypeId::of::<T>(),
                    block_width.get(),
                ),
                "hephaestus-embedding-scatter-accumulate",
                || scatter_accumulate_shader::<T>(block_width),
            );
            let accumulate_groups = workgroups(num_embeddings, block_width)?;
            Some((accumulate_pipeline, accumulate_groups))
        } else {
            None
        };

        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let mut check_entries = BindGroupEntries::with_capacity(3);
        check_entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: meta_binding.as_binding(),
        });
        check_entries.push(wgpu::BindGroupEntry {
            binding: 1,
            resource: indices.buffer.as_entire_binding(),
        });
        check_entries.push(wgpu::BindGroupEntry {
            binding: 2,
            resource: error_flag.buffer.as_entire_binding(),
        });
        let check_bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-embedding-scatter-check"),
                layout: &check_pipeline.get_bind_group_layout(0),
                entries: &check_entries,
            });
        drop(check_entries);

        // Prepare Pass 2 before submitting Pass 1 so `meta_binding` always moves
        // into the single `submit_or_batch_retained` call (including when
        // `num_embeddings == 0`) and cannot return to the pool while Pass 1 is
        // still unsubmitted.
        let pass2 = accumulate_setup.map(|(accumulate_pipeline, accumulate_groups)| {
            let mut accumulate_entries = BindGroupEntries::with_capacity(4);
            accumulate_entries.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: meta_binding.as_binding(),
            });
            accumulate_entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: indices.buffer.as_entire_binding(),
            });
            accumulate_entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: grad_output.buffer.as_entire_binding(),
            });
            accumulate_entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: grad_table.buffer.as_entire_binding(),
            });
            let accumulate_bind_group =
                device
                    .inner()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hephaestus-embedding-scatter-accumulate"),
                        layout: &accumulate_pipeline.get_bind_group_layout(0),
                        entries: &accumulate_entries,
                    });
            drop(accumulate_entries);
            (
                accumulate_pipeline,
                accumulate_bind_group,
                accumulate_groups,
            )
        });

        device.submit_or_batch_retained(
            "hephaestus-embedding-scatter",
            meta_binding.into_retained(),
            |encoder| {
                encode_compute_pass(
                    encoder,
                    &check_pipeline,
                    &check_bind_group,
                    check_groups,
                    "hephaestus-embedding-scatter-check",
                );
                if let Some((accumulate_pipeline, accumulate_bind_group, accumulate_groups)) =
                    &pass2
                {
                    encode_compute_pass(
                        encoder,
                        accumulate_pipeline,
                        accumulate_bind_group,
                        *accumulate_groups,
                        "hephaestus-embedding-scatter-accumulate",
                    );
                }
            },
        )?;

        let mut flag_host = [0u32; 1];
        device.download(&error_flag, &mut flag_host)?;
        if flag_host[0] != 0 {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "embedding scatter-add encountered an index out of range for \
                     {num_embeddings} embeddings"
                ),
            });
        }
        Ok(())
    }

    fn scatter_add_into_unchecked(
        &self,
        device: &WgpuDevice,
        grad_table: &WgpuBuffer<T>,
        num_embeddings: usize,
        embedding_dim: usize,
        indices: &WgpuBuffer<u32>,
        grad_output: &WgpuBuffer<T>,
        padding_idx: Option<usize>,
    ) -> Result<()> {
        if TypeId::of::<T>() == TypeId::of::<eunomia::F16>()
            && !device.supports_device_feature(DeviceFeature::ShaderF16)
        {
            return Err(HephaestusError::Unsupported {
                message:
                    "embedding scatter_add_into_unchecked F16 requires DeviceFeature::ShaderF16"
                        .to_string(),
            });
        }
        validate_buffer_owner(grad_table, device, "embedding scatter_add grad_table")?;
        validate_buffer_owner(indices, device, "embedding scatter_add indices")?;
        validate_buffer_owner(grad_output, device, "embedding scatter_add grad_output")?;
        if grad_table.aliases(grad_output) || grad_table.aliases(indices) {
            return Err(HephaestusError::DispatchFailed {
                message: "embedding scatter_add grad_table must not alias indices or grad_output"
                    .to_string(),
            });
        }
        let updates = validate_embedding_scatter_add_shape(
            grad_table.len(),
            num_embeddings,
            embedding_dim,
            indices.len(),
            grad_output.len(),
        )?;
        let padding_idx = validate_embedding_padding_idx(padding_idx, num_embeddings)?;
        if updates == 0 || num_embeddings == 0 || embedding_dim == 0 {
            return Ok(());
        }

        let total = num_embeddings.checked_mul(embedding_dim).ok_or_else(|| {
            HephaestusError::DispatchFailed {
                message: "embedding scatter_add total element count overflows usize".to_string(),
            }
        })?;
        let _total_u32 = to_u32(total, "embedding scatter_add total elements")?;
        let block_width = BlockWidth::DEFAULT;
        let padding_u32 = padding_idx
            .map(|idx| to_u32(idx, "embedding padding index"))
            .transpose()?
            .unwrap_or(u32::MAX);

        let meta = EmbeddingMeta {
            offsets: [
                to_u32(embedding_dim, "embedding dimension")?,
                to_u32(num_embeddings, "embedding count")?,
                to_u32(updates, "dispatch size")?,
                padding_u32,
            ],
        };
        let (groups_x, groups_y) = workgroups_2d(workgroups(total, block_width)?)?;
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemBinary);
        let pipeline = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<EmbeddingScatterUncheckedKernel>(),
                TypeId::of::<T>(),
                block_width.get(),
            ),
            "hephaestus-embedding-scatter-unchecked",
            bgl,
            || scatter_accumulate_unchecked_shader::<T>(block_width),
        )?;
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
        let bind_group = device.cached_dynamic_bind_group(
            DynamicLayoutKind::ElemBinary,
            "hephaestus-embedding-scatter-unchecked",
            &[
                (u_buf, u_size),
                (&indices.buffer, None),
                (&grad_output.buffer, None),
                (&grad_table.buffer, None),
            ],
            cacheable,
        );
        device.submit_pass_or_batch_retained(
            "hephaestus-embedding-scatter-unchecked",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[u_off]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_embedding_shaders_emit_enable_f16_prelude_and_padding_guard() {
        let gather = gather_shader::<eunomia::F16>(BlockWidth::DEFAULT);
        assert!(
            gather.starts_with("enable f16;"),
            "gather shader missing enable f16 prelude: {gather}"
        );
        let scatter = scatter_accumulate_shader::<eunomia::F16>(BlockWidth::DEFAULT);
        assert!(
            scatter.starts_with("enable f16;"),
            "scatter shader missing enable f16 prelude: {scatter}"
        );
        assert!(
            scatter.contains("e == gmeta.offsets.w"),
            "scatter shader missing padding_idx guard: {scatter}"
        );
        let scatter_unchecked =
            scatter_accumulate_unchecked_shader::<eunomia::F16>(BlockWidth::DEFAULT);
        assert!(
            scatter_unchecked.starts_with("enable f16;"),
            "unchecked scatter shader missing enable f16 prelude: {scatter_unchecked}"
        );
        assert!(
            scatter_unchecked.contains("e >= num_embeddings || e == padding_idx"),
            "unchecked scatter shader missing bounds/padding guard: {scatter_unchecked}"
        );
    }
}
