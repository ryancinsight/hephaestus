//! Rank-2 prefix/suffix scan kernels over strided matrix operands.

use std::any::TypeId;
use std::marker::PhantomData;

use eunomia::Pod;
use hephaestus_core::{
    AxisScanMeta, BlockWidth, CombineExpr, ComputeDevice, DialectScalar, IdentityToken, OpIdentity,
    Result, Wgsl, ceiling_quotient_source, plan_axis_scan,
};
use leto::Layout;

use crate::application::canary;
use crate::application::pipeline::cached_pipeline;
use crate::application::strided::{StridedOperand, map_layout_err};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

pub use hephaestus_core::{CumProdOp, CumSumOp, ScanDirection};

struct AxisScanKernel<Op>(PhantomData<Op>);

pub(crate) fn scan_shader_source<Op, T>(width: BlockWidth) -> String
where
    Op: CombineExpr<Wgsl>,
    T: IdentityToken<Op, Wgsl>,
{
    format!(
        r#"{prelude}
struct AxisScanMeta {{
    input_shape: vec2<u32>,
    input_strides: vec2<i32>,
    output_strides: vec2<i32>,
    offsets: vec4<u32>,
}}

@group(0) @binding(0) var<uniform> scan_meta: AxisScanMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> output: array<{ty}>;

fn source_offset(row: u32, col: u32) -> u32 {{
    let off = i32(scan_meta.offsets.x)
        + i32(row) * scan_meta.input_strides.x
        + i32(col) * scan_meta.input_strides.y;
    return u32(off);
}}

fn dest_offset(row: u32, col: u32) -> u32 {{
    let off = i32(scan_meta.offsets.y)
        + i32(row) * scan_meta.output_strides.x
        + i32(col) * scan_meta.output_strides.y;
    return u32(off);
}}

var<workgroup> partial: array<{ty}, {wg}>;

// One workgroup owns one scan line. Each lane folds a contiguous chunk in
// logical order, then lane zero folds chunk totals in order. The second pass
// applies the prefix of preceding chunks to each local prefix. This is the
// tiled scan theorem: every element receives the same mathematical fold as a
// sequential scan for associative `expr`; floating-point reassociation is
// explicit and is covered by the provider's derived error bound.
@compute @workgroup_size({wg})
fn main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {{
    let line = workgroup.x;
    let lane = local.x;

    let rows = scan_meta.input_shape.x;
    let cols = scan_meta.input_shape.y;
    let axis = scan_meta.offsets.z & 1u;
    let reverse = (scan_meta.offsets.z & 2u) != 0u;
    let len = select(cols, rows, axis == 0u);
    let chunk_len = {chunk_len};
    // `lane * chunk_len` is at most `len` when `chunk_len >= {wg}u - 1u` and
    // below `{wg}u * {wg}u` otherwise, so it cannot wrap for widths up to
    // 65536. Bounding by the remaining length keeps `end <= len` where
    // `start + chunk_len` wraps.
    let start = lane * chunk_len;
    let end = start + min(chunk_len, len - min(start, len));
    var local_acc: {ty} = {identity};

    // `axis` and `reverse` are uniform across the dispatch, so these selects
    // never diverge within a subgroup. Empty lanes retain the identity.
    for (var s = start; s < end; s = s + 1u) {{
        let idx = select(s, len - 1u - s, reverse);
        let row = select(line, idx, axis == 0u);
        let col = select(idx, line, axis == 0u);
        let lhs = local_acc;
        let rhs = input[source_offset(row, col)];
        local_acc = {expr};
        output[dest_offset(row, col)] = local_acc;
    }}
    partial[lane] = local_acc;
    workgroupBarrier();

    if (lane == 0u) {{
        var prefix: {ty} = {identity};
        for (var chunk = 0u; chunk < {wg}u; chunk = chunk + 1u) {{
            let total = partial[chunk];
            partial[chunk] = prefix;
            let lhs = prefix;
            let rhs = total;
            prefix = {expr};
        }}
    }}
    workgroupBarrier();

    let prefix = partial[lane];
    for (var s = start; s < end; s = s + 1u) {{
        let idx = select(s, len - 1u - s, reverse);
        let row = select(line, idx, axis == 0u);
        let col = select(idx, line, axis == 0u);
        let lhs = prefix;
        let rhs = output[dest_offset(row, col)];
        output[dest_offset(row, col)] = {expr};
    }}
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        chunk_len = ceiling_quotient_source("len", &format!("{}u", width.get())),
        identity = <T as IdentityToken<Op, Wgsl>>::TOKEN,
        expr = <Op as CombineExpr<Wgsl>>::EXPR,
    )
}

/// Scan a rank-2 strided matrix along `axis`, preserving the input shape.
pub fn scan_axis_into<Op, T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    direction: ScanDirection,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<()>
where
    Op: CombineExpr<Wgsl>,
    T: DialectScalar<Wgsl> + Pod + OpIdentity<Op> + IdentityToken<Op, Wgsl>,
{
    let Some(dispatch) = plan_axis_scan(
        input.layout,
        input.buffer.len,
        output.layout,
        output.buffer.len,
        axis,
        direction,
        width,
        input.buffer.aliases(output.buffer),
    )?
    else {
        return Ok(());
    };
    canary::require_template_safe::<T>(device, <Op as CombineExpr<Wgsl>>::EXPR, "axis scan")?;
    let pipeline = cached_pipeline(
        device,
        (
            TypeId::of::<AxisScanKernel<Op>>(),
            TypeId::of::<T>(),
            width.get(),
        ),
        "hephaestus-axis-scan",
        || scan_shader_source::<Op, T>(width),
    );

    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<AxisScanMeta>(1)?)?;

    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&dispatch.meta));
    let groups = crate::application::pipeline::validate_workgroups_1d(
        device,
        dispatch.groups,
        "hephaestus-axis-scan",
    )?;
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-axis-scan"),
            layout: &pipeline.get_bind_group_layout(0),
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
                    resource: output.buffer.buffer.as_entire_binding(),
                },
            ],
        });
    let mut encoder = device
        .inner()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hephaestus-axis-scan"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hephaestus-axis-scan"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    device.flush_batch()?;
    device.queue().submit(Some(encoder.finish()));
    Ok(())
}

/// Scan a rank-2 strided matrix along `axis`, allocating a C-contiguous output buffer.
pub fn scan_axis<Op, T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    direction: ScanDirection,
    width: BlockWidth,
) -> Result<WgpuBuffer<T>>
where
    Op: CombineExpr<Wgsl>,
    T: DialectScalar<Wgsl> + Pod + OpIdentity<Op> + IdentityToken<Op, Wgsl>,
{
    let len = input.layout.checked_size().map_err(map_layout_err)?;
    // Guard before device allocation: an empty layout has no elements to scan.
    // scan_axis_into would return Ok(()) immediately for len==0, but we avoid
    // the unnecessary device-pool call by returning an empty buffer here.
    if len == 0 {
        return device.alloc_zeroed::<T>(0);
    }
    let output_layout = Layout::c_contiguous(input.layout.shape()).map_err(map_layout_err)?;
    let output = device.alloc_uninitialized::<T>(len)?;
    scan_axis_into::<Op, T>(
        device,
        input,
        axis,
        direction,
        StridedOperand {
            buffer: &output,
            layout: &output_layout,
        },
        width,
    )?;
    Ok(output)
}

/// Forward cumulative sum over a rank-2 strided matrix along `axis`.
#[inline]
pub fn cumsum_into<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumSumOp> + IdentityToken<CumSumOp, Wgsl>,
{
    scan_axis_into::<CumSumOp, T>(device, input, axis, ScanDirection::Forward, output, width)
}

/// Forward cumulative sum over a rank-2 strided matrix, allocating a C-contiguous output buffer.
#[inline]
pub fn cumsum<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    width: BlockWidth,
) -> Result<WgpuBuffer<T>>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumSumOp> + IdentityToken<CumSumOp, Wgsl>,
{
    scan_axis::<CumSumOp, T>(device, input, axis, ScanDirection::Forward, width)
}

/// Reverse cumulative sum over a rank-2 strided matrix along `axis`.
#[inline]
pub fn suffix_sum_into<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumSumOp> + IdentityToken<CumSumOp, Wgsl>,
{
    scan_axis_into::<CumSumOp, T>(device, input, axis, ScanDirection::Reverse, output, width)
}

/// Reverse cumulative sum over a rank-2 strided matrix, allocating a
/// C-contiguous output buffer.
#[inline]
pub fn suffix_sum<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    width: BlockWidth,
) -> Result<WgpuBuffer<T>>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumSumOp> + IdentityToken<CumSumOp, Wgsl>,
{
    scan_axis::<CumSumOp, T>(device, input, axis, ScanDirection::Reverse, width)
}

/// Forward cumulative product over a rank-2 strided matrix along `axis`.
#[inline]
pub fn cumprod_into<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumProdOp> + IdentityToken<CumProdOp, Wgsl>,
{
    scan_axis_into::<CumProdOp, T>(device, input, axis, ScanDirection::Forward, output, width)
}

/// Forward cumulative product over a rank-2 strided matrix, allocating a
/// C-contiguous output buffer.
#[inline]
pub fn cumprod<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    width: BlockWidth,
) -> Result<WgpuBuffer<T>>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumProdOp> + IdentityToken<CumProdOp, Wgsl>,
{
    scan_axis::<CumProdOp, T>(device, input, axis, ScanDirection::Forward, width)
}

/// Reverse cumulative product over a rank-2 strided matrix along `axis`.
#[inline]
pub fn suffix_prod_into<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumProdOp> + IdentityToken<CumProdOp, Wgsl>,
{
    scan_axis_into::<CumProdOp, T>(device, input, axis, ScanDirection::Reverse, output, width)
}

/// Reverse cumulative product over a rank-2 strided matrix, allocating a
/// C-contiguous output buffer.
#[inline]
pub fn suffix_prod<T>(
    device: &WgpuDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    width: BlockWidth,
) -> Result<WgpuBuffer<T>>
where
    T: DialectScalar<Wgsl> + Pod + OpIdentity<CumProdOp> + IdentityToken<CumProdOp, Wgsl>,
{
    scan_axis::<CumProdOp, T>(device, input, axis, ScanDirection::Reverse, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_declares_tiled_workgroup_contract() {
        let width = BlockWidth::new(8).expect("non-zero test width");
        let source = scan_shader_source::<CumSumOp, f32>(width);
        assert!(source.contains("var<workgroup> partial: array<f32, 8>;"));
        assert!(source.contains("@builtin(workgroup_id)"));
        assert!(source.contains("workgroupBarrier();"));
        assert!(!source.contains("global_invocation_id"));
    }

    #[test]
    fn f16_scan_shader_carries_the_enable_prelude() {
        let width = BlockWidth::DEFAULT;
        assert!(
            scan_shader_source::<CumSumOp, eunomia::F16>(width).starts_with("enable f16;"),
            "F16 scan shader must open with the enable directive"
        );
        assert!(
            !scan_shader_source::<CumSumOp, f32>(width).starts_with("enable"),
            "f32 scan shader must not gain a prelude"
        );
    }
}
