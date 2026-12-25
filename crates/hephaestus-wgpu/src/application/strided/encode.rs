use std::num::NonZeroU64;

use hephaestus_core::{BlockWidth, Result, StridedMeta};

use crate::application::pipeline::{workgroups, workgroups_2d};
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::device::WgpuDevice;

/// Stage the `StridedMeta` uniform via `BatchUniformArena`, look up a cached
/// dynamic-offset bind group, and dispatch `len` invocations across a 2D
/// workgroup grid.
#[expect(
    clippy::too_many_arguments,
    reason = "shared strided encode helper threads dynamic layout kind, storage buffers, and dispatch shape"
)]
pub(crate) fn encode_strided_meta(
    device: &WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    layout_kind: DynamicLayoutKind,
    meta: &StridedMeta,
    storage_buffers: &[&wgpu::Buffer],
    len: usize,
    width: BlockWidth,
    label: &'static str,
) -> Result<()> {
    let (groups_x, groups_y) = workgroups_2d(workgroups(len, width)?)?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let mut bindings: [(&wgpu::Buffer, Option<NonZeroU64>); 4] = [(u_buf, u_size); 4];
    for (idx, &buf) in storage_buffers.iter().enumerate() {
        bindings[idx + 1] = (buf, None);
    }
    let count = storage_buffers.len() + 1;
    let bind_group =
        device.cached_dynamic_bind_group(layout_kind, label, &bindings[..count], cacheable);

    device.submit_pass_or_batch_retained(label, meta_binding.into_retained(), |pass| {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[u_off]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
}

/// Stage `(StridedMeta, scalar)` as a uniform pair via `BatchUniformArena`,
/// look up a cached `ElemScalar` bind group, and dispatch `len` invocations
/// across a 2D workgroup grid.
#[expect(
    clippy::too_many_arguments,
    reason = "shared strided scalar encode helper threads metadata, scalar bytes, and operand buffers"
)]
pub(crate) fn encode_strided_scalar(
    device: &WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    meta: &StridedMeta,
    input: &wgpu::Buffer,
    scalar_bytes: &[u8],
    out: &wgpu::Buffer,
    len: usize,
    width: BlockWidth,
    label: &'static str,
) -> Result<()> {
    let (groups_x, groups_y) = workgroups_2d(workgroups(len, width)?)?;
    let (meta_binding, scalar_binding) =
        device.stage_uniform_pair(eunomia::layout::bytes_of(meta), scalar_bytes)?;
    let (m_buf, m_size, m_off, m_cache) = meta_binding.dynamic_binding();
    let (s_buf, s_size, s_off, s_cache) = scalar_binding.dynamic_binding();
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::ElemScalar,
        label,
        &[(m_buf, m_size), (input, None), (s_buf, s_size), (out, None)],
        m_cache && s_cache,
    );

    device.submit_pass_or_batch_retained(
        label,
        [meta_binding.into_retained(), scalar_binding.into_retained()]
            .into_iter()
            .flatten(),
        |pass| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[m_off, s_off]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        },
    )
}
