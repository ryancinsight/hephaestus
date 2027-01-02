use std::any::TypeId;
use std::marker::PhantomData;

use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, BlockWidth, DeviceFeature, DialectScalar, ElementwiseOps, HephaestusError,
    IdentityOp, Result, StridedView, TypedBinaryExpr, UnaryExpr, Wgsl,
};

use crate::application::canary;
use crate::application::elementwise::reject_unsupported_unary;
use crate::application::pipeline::{try_cached_pipeline_with_layout, workgroups, workgroups_2d};
use crate::application::prepared::validate_buffer_owner;
use crate::application::strided::{map_layout_err, pad_shape, pad_strides, to_u32, validate_out};
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

use super::binary::prepare_binary_inner;
use super::dispatch::dispatch_prepared;
use super::scalar::{prepare_scalar_inner, scalar_shader};
use super::shaders::{
    ContigMeta, binary_inplace_shader, binary_shader, contig_binary_inplace_shader,
    contig_binary_shader, contig_scalar_shader, contig_unary_shader, unary_shader,
};
use super::typed::SeamTypedExpr;
use super::types::PreparedElementwise;
use super::types::WgpuElementwiseOps;
use super::unary::prepare_unary_inner;
use super::validate::validate_rank;

struct ContigUnaryKernel<Op>(PhantomData<Op>);
struct ContigBinaryKernel<Op>(PhantomData<Op>);
struct ContigBinaryInPlaceKernel<Op>(PhantomData<Op>);
struct ContigScalarKernel<Op>(PhantomData<Op>);
// Dedicated markers so direct dynamic-layout strided pipelines never collide
// in `pipeline_cache` with `PreparedElementwise`'s auto-derived static layouts.
struct DirectStridedUnaryKernel<Op>(PhantomData<Op>);
struct DirectStridedBinaryKernel<Op>(PhantomData<Op>);
struct DirectStridedBinaryInPlaceKernel<Op>(PhantomData<Op>);
struct DirectStridedScalarKernel<Op>(PhantomData<Op>);

#[inline]
fn require_f16_feature<T: 'static>(device: &WgpuDevice, operation: &str) -> Result<()> {
    if TypeId::of::<T>() == TypeId::of::<eunomia::F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: format!("{operation} F16 requires DeviceFeature::ShaderF16"),
        });
    }
    Ok(())
}

#[inline]
fn is_contig_zero_offset<const N: usize>(layout: &leto::Layout<N>) -> bool {
    layout.is_c_contiguous() && layout.offset() == 0
}

fn direct_unary_into<Op, T, const N: usize>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, N>,
    output: StridedView<'_, WgpuBuffer<T>, N>,
) -> Result<()>
where
    Op: UnaryExpr<Wgsl> + 'static,
    T: DialectScalar<Wgsl> + Pod + 'static,
{
    reject_unsupported_unary::<Op, T>()?;
    canary::require_template_safe::<T>(device, Op::EXPR, "unary elementwise")?;
    validate_rank::<N>()?;
    validate_buffer_owner(input.buffer, device, "unary elementwise input")?;
    validate_buffer_owner(output.buffer, device, "unary elementwise output")?;

    let out_layout = output.layout;
    if output.buffer.aliases(input.buffer) {
        return Err(HephaestusError::DispatchFailed {
            message: "output buffer must not alias input buffer".to_string(),
        });
    }
    let len = validate_out(output.buffer, out_layout)?;
    let fast_contig = is_contig_zero_offset(input.layout)
        && is_contig_zero_offset(out_layout)
        && input.layout.shape() == out_layout.shape();

    if fast_contig {
        input
            .layout
            .validate_storage_len(input.buffer.len)
            .map_err(map_layout_err)?;
        if len == 0 {
            return Ok(());
        }
        let meta = ContigMeta {
            len: to_u32(len, "dispatch size")?,
            _pad: [0; 3],
        };
        let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemUnary);
        let pipeline = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<ContigUnaryKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-unary-contig",
            bgl,
            || contig_unary_shader::<T, Op>(BlockWidth::DEFAULT),
        )?;
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
        let bind_group = device.cached_dynamic_bind_group(
            DynamicLayoutKind::ElemUnary,
            "hephaestus-seam-unary-contig",
            &[
                (u_buf, u_size),
                (&input.buffer.buffer, None),
                (&output.buffer.buffer, None),
            ],
            cacheable,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-seam-unary-contig",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[u_off]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            },
        );
    }

    let a_layout = input
        .layout
        .broadcast(out_layout.shape())
        .map_err(map_layout_err)?;
    a_layout
        .validate_storage_len(input.buffer.len)
        .map_err(map_layout_err)?;
    if len == 0 {
        return Ok(());
    }
    let meta = crate::application::strided::StridedMeta {
        shape: pad_shape(out_layout.shape())?,
        a_strides: pad_strides(a_layout.strides())?,
        b_strides: [0; 8],
        out_strides: pad_strides(out_layout.strides())?,
        offsets: [
            to_u32(a_layout.offset(), "input offset")?,
            0,
            to_u32(out_layout.offset(), "output offset")?,
            to_u32(len, "dispatch size")?,
        ],
    };
    let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemUnary);
    let pipeline = try_cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<DirectStridedUnaryKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-unary",
        bgl,
        || unary_shader::<T, Op>(BlockWidth::DEFAULT),
    )?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::ElemUnary,
        "hephaestus-seam-unary",
        &[
            (u_buf, u_size),
            (&input.buffer.buffer, None),
            (&output.buffer.buffer, None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-seam-unary",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        },
    )
}

fn direct_binary_into<Op, T, const N: usize>(
    device: &WgpuDevice,
    lhs: StridedView<'_, WgpuBuffer<T>, N>,
    rhs: StridedView<'_, WgpuBuffer<T>, N>,
    output: StridedView<'_, WgpuBuffer<T>, N>,
    expr: &'static str,
) -> Result<()>
where
    Op: 'static,
    T: DialectScalar<Wgsl> + Pod + 'static,
{
    canary::require_template_safe::<T>(device, expr, "binary elementwise")?;
    validate_rank::<N>()?;
    validate_buffer_owner(lhs.buffer, device, "binary elementwise lhs")?;
    validate_buffer_owner(rhs.buffer, device, "binary elementwise rhs")?;
    validate_buffer_owner(output.buffer, device, "binary elementwise output")?;

    let out_layout = output.layout;
    if output.buffer.aliases(lhs.buffer) || output.buffer.aliases(rhs.buffer) {
        return Err(HephaestusError::DispatchFailed {
            message: "output buffer must not alias any input buffer".to_string(),
        });
    }
    let len = validate_out(output.buffer, out_layout)?;
    let fast_contig = is_contig_zero_offset(lhs.layout)
        && is_contig_zero_offset(rhs.layout)
        && is_contig_zero_offset(out_layout)
        && lhs.layout.shape() == out_layout.shape()
        && rhs.layout.shape() == out_layout.shape();

    if fast_contig {
        lhs.layout
            .validate_storage_len(lhs.buffer.len)
            .map_err(map_layout_err)?;
        rhs.layout
            .validate_storage_len(rhs.buffer.len)
            .map_err(map_layout_err)?;
        if len == 0 {
            return Ok(());
        }
        let meta = ContigMeta {
            len: to_u32(len, "dispatch size")?,
            _pad: [0; 3],
        };
        let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemBinary);
        let pipeline = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<ContigBinaryKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-binary-contig",
            bgl,
            || contig_binary_shader::<T>(BlockWidth::DEFAULT, expr),
        )?;
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
        let bind_group = device.cached_dynamic_bind_group(
            DynamicLayoutKind::ElemBinary,
            "hephaestus-seam-binary-contig",
            &[
                (u_buf, u_size),
                (&lhs.buffer.buffer, None),
                (&rhs.buffer.buffer, None),
                (&output.buffer.buffer, None),
            ],
            cacheable,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-seam-binary-contig",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[u_off]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            },
        );
    }

    let a_layout = lhs
        .layout
        .broadcast(out_layout.shape())
        .map_err(map_layout_err)?;
    let b_layout = rhs
        .layout
        .broadcast(out_layout.shape())
        .map_err(map_layout_err)?;
    a_layout
        .validate_storage_len(lhs.buffer.len)
        .map_err(map_layout_err)?;
    b_layout
        .validate_storage_len(rhs.buffer.len)
        .map_err(map_layout_err)?;
    if len == 0 {
        return Ok(());
    }
    let meta = crate::application::strided::StridedMeta {
        shape: pad_shape(out_layout.shape())?,
        a_strides: pad_strides(a_layout.strides())?,
        b_strides: pad_strides(b_layout.strides())?,
        out_strides: pad_strides(out_layout.strides())?,
        offsets: [
            to_u32(a_layout.offset(), "input offset")?,
            to_u32(b_layout.offset(), "input offset")?,
            to_u32(out_layout.offset(), "output offset")?,
            to_u32(len, "dispatch size")?,
        ],
    };
    let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemBinary);
    let pipeline = try_cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<DirectStridedBinaryKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-binary",
        bgl,
        || binary_shader::<T>(BlockWidth::DEFAULT, expr),
    )?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::ElemBinary,
        "hephaestus-seam-binary",
        &[
            (u_buf, u_size),
            (&lhs.buffer.buffer, None),
            (&rhs.buffer.buffer, None),
            (&output.buffer.buffer, None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-seam-binary",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        },
    )
}

fn direct_scalar_into<Op, T, const N: usize>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, N>,
    scalar: T,
    output: StridedView<'_, WgpuBuffer<T>, N>,
) -> Result<()>
where
    Op: BinaryExpr<Wgsl> + 'static,
    T: DialectScalar<Wgsl> + Pod + 'static,
{
    canary::require_template_safe::<T>(device, Op::EXPR, "scalar elementwise")?;
    validate_rank::<N>()?;
    validate_buffer_owner(input.buffer, device, "scalar elementwise input")?;
    validate_buffer_owner(output.buffer, device, "scalar elementwise output")?;

    let out_layout = output.layout;
    if output.buffer.aliases(input.buffer) {
        return Err(HephaestusError::DispatchFailed {
            message: "output buffer must not alias input buffer".to_string(),
        });
    }
    let len = validate_out(output.buffer, out_layout)?;
    let fast_contig = is_contig_zero_offset(input.layout)
        && is_contig_zero_offset(out_layout)
        && input.layout.shape() == out_layout.shape();

    if fast_contig {
        input
            .layout
            .validate_storage_len(input.buffer.len)
            .map_err(map_layout_err)?;
        if len == 0 {
            return Ok(());
        }
        let meta = ContigMeta {
            len: to_u32(len, "dispatch size")?,
            _pad: [0; 3],
        };
        let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemScalar);
        let pipeline = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<ContigScalarKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-scalar-contig",
            bgl,
            || contig_scalar_shader::<T, Op>(BlockWidth::DEFAULT),
        )?;
        let (meta_binding, scalar_binding) =
            WgpuDevice::with_padded_host_bytes(core::slice::from_ref(&scalar), |scalar_bytes| {
                device.stage_uniform_pair(eunomia::layout::bytes_of(&meta), scalar_bytes)
            })?;
        let (m_buf, m_size, m_off, m_cache) = meta_binding.dynamic_binding();
        let (s_buf, s_size, s_off, s_cache) = scalar_binding.dynamic_binding();
        let bind_group = device.cached_dynamic_bind_group(
            DynamicLayoutKind::ElemScalar,
            "hephaestus-seam-scalar-contig",
            &[
                (m_buf, m_size),
                (&input.buffer.buffer, None),
                (s_buf, s_size),
                (&output.buffer.buffer, None),
            ],
            m_cache && s_cache,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-seam-scalar-contig",
            [meta_binding.into_retained(), scalar_binding.into_retained()]
                .into_iter()
                .flatten(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[m_off, s_off]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            },
        );
    }

    let a_layout = input
        .layout
        .broadcast(out_layout.shape())
        .map_err(map_layout_err)?;
    a_layout
        .validate_storage_len(input.buffer.len)
        .map_err(map_layout_err)?;
    if len == 0 {
        return Ok(());
    }
    let meta = crate::application::strided::StridedMeta {
        shape: pad_shape(out_layout.shape())?,
        a_strides: pad_strides(a_layout.strides())?,
        b_strides: [0; 8],
        out_strides: pad_strides(out_layout.strides())?,
        offsets: [
            to_u32(a_layout.offset(), "input offset")?,
            0,
            to_u32(out_layout.offset(), "output offset")?,
            to_u32(len, "dispatch size")?,
        ],
    };
    let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemScalar);
    let pipeline = try_cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<DirectStridedScalarKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-scalar",
        bgl,
        || scalar_shader::<T, Op>(BlockWidth::DEFAULT),
    )?;
    let (meta_binding, scalar_binding) =
        WgpuDevice::with_padded_host_bytes(core::slice::from_ref(&scalar), |scalar_bytes| {
            device.stage_uniform_pair(eunomia::layout::bytes_of(&meta), scalar_bytes)
        })?;
    let (m_buf, m_size, m_off, m_cache) = meta_binding.dynamic_binding();
    let (s_buf, s_size, s_off, s_cache) = scalar_binding.dynamic_binding();
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::ElemScalar,
        "hephaestus-seam-scalar",
        &[
            (m_buf, m_size),
            (&input.buffer.buffer, None),
            (s_buf, s_size),
            (&output.buffer.buffer, None),
        ],
        m_cache && s_cache,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-seam-scalar",
        [meta_binding.into_retained(), scalar_binding.into_retained()]
            .into_iter()
            .flatten(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[m_off, s_off]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        },
    )
}

fn direct_binary_update_inplace_into<Op, T, const N: usize>(
    device: &WgpuDevice,
    dst: StridedView<'_, WgpuBuffer<T>, N>,
    rhs: StridedView<'_, WgpuBuffer<T>, N>,
) -> Result<()>
where
    Op: BinaryExpr<Wgsl> + 'static,
    T: DialectScalar<Wgsl> + Pod + 'static,
{
    let expr = <Op as BinaryExpr<Wgsl>>::EXPR;
    canary::require_template_safe::<T>(device, expr, "in-place binary elementwise")?;
    require_f16_feature::<T>(device, "binary_update_inplace_into")?;
    validate_rank::<N>()?;
    validate_buffer_owner(dst.buffer, device, "in-place binary elementwise dst")?;
    validate_buffer_owner(rhs.buffer, device, "in-place binary elementwise rhs")?;

    let dst_layout = dst.layout;
    if dst.buffer.aliases(rhs.buffer) {
        return Err(HephaestusError::DispatchFailed {
            message: "destination buffer must not alias rhs buffer".to_string(),
        });
    }
    let len = validate_out(dst.buffer, dst_layout)?;
    let fast_contig = is_contig_zero_offset(dst_layout)
        && is_contig_zero_offset(rhs.layout)
        && rhs.layout.shape() == dst_layout.shape();

    if fast_contig {
        rhs.layout
            .validate_storage_len(rhs.buffer.len)
            .map_err(map_layout_err)?;
        if len == 0 {
            return Ok(());
        }
        let meta = ContigMeta {
            len: to_u32(len, "dispatch size")?,
            _pad: [0; 3],
        };
        let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
        let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemUnary);
        let pipeline = try_cached_pipeline_with_layout(
            device,
            (
                TypeId::of::<ContigBinaryInPlaceKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-binary-inplace-contig",
            bgl,
            || contig_binary_inplace_shader::<T>(BlockWidth::DEFAULT, expr),
        )?;
        let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
        let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
        let bind_group = device.cached_dynamic_bind_group(
            DynamicLayoutKind::ElemUnary,
            "hephaestus-seam-binary-inplace-contig",
            &[
                (u_buf, u_size),
                (&rhs.buffer.buffer, None),
                (&dst.buffer.buffer, None),
            ],
            cacheable,
        );
        return device.submit_pass_or_batch_retained(
            "hephaestus-seam-binary-inplace-contig",
            meta_binding.into_retained(),
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[u_off]);
                pass.dispatch_workgroups(groups_x, groups_y, 1);
            },
        );
    }

    let rhs_layout = rhs
        .layout
        .broadcast(dst_layout.shape())
        .map_err(map_layout_err)?;
    rhs_layout
        .validate_storage_len(rhs.buffer.len)
        .map_err(map_layout_err)?;
    if len == 0 {
        return Ok(());
    }
    let meta = crate::application::strided::StridedMeta {
        shape: pad_shape(dst_layout.shape())?,
        a_strides: pad_strides(rhs_layout.strides())?,
        b_strides: [0; 8],
        out_strides: pad_strides(dst_layout.strides())?,
        offsets: [
            to_u32(rhs_layout.offset(), "rhs offset")?,
            0,
            to_u32(dst_layout.offset(), "dst offset")?,
            to_u32(len, "dispatch size")?,
        ],
    };
    let (groups_x, groups_y) = workgroups_2d(workgroups(len, BlockWidth::DEFAULT)?)?;
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemUnary);
    let pipeline = try_cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<DirectStridedBinaryInPlaceKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-binary-inplace",
        bgl,
        || binary_inplace_shader::<T>(BlockWidth::DEFAULT, expr),
    )?;
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bind_group = device.cached_dynamic_bind_group(
        DynamicLayoutKind::ElemUnary,
        "hephaestus-seam-binary-inplace",
        &[
            (u_buf, u_size),
            (&rhs.buffer.buffer, None),
            (&dst.buffer.buffer, None),
        ],
        cacheable,
    );
    device.submit_pass_or_batch_retained(
        "hephaestus-seam-binary-inplace",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[u_off]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        },
    )
}

impl<T> ElementwiseOps<WgpuDevice, T> for WgpuElementwiseOps
where
    T: DialectScalar<Wgsl> + Pod + Send + Sync + 'static,
{
    type Dialect = Wgsl;
    type PreparedUnary<'op, const N: usize>
        = PreparedElementwise
    where
        T: 'op;
    type PreparedBinary<'op, const N: usize>
        = PreparedElementwise
    where
        T: 'op;
    type PreparedScalar<'op, const N: usize>
        = PreparedElementwise
    where
        T: 'op;
    type PreparedTypedBinary<'op, const N: usize>
        = PreparedElementwise
    where
        T: 'op;

    fn prepare_unary_into<'op, Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'op, WgpuBuffer<T>, N>,
        output: StridedView<'op, WgpuBuffer<T>, N>,
    ) -> Result<Self::PreparedUnary<'op, N>>
    where
        Op: UnaryExpr<Self::Dialect>,
    {
        prepare_unary_inner::<Op, T, N>(device, input, output)
    }

    fn dispatch_unary<const N: usize>(
        &self,
        device: &WgpuDevice,
        prepared: &Self::PreparedUnary<'_, N>,
    ) -> Result<()> {
        dispatch_prepared(device, prepared, "hephaestus-seam-unary")
    }

    fn prepare_binary_into<'op, Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        lhs: StridedView<'op, WgpuBuffer<T>, N>,
        rhs: StridedView<'op, WgpuBuffer<T>, N>,
        output: StridedView<'op, WgpuBuffer<T>, N>,
    ) -> Result<Self::PreparedBinary<'op, N>>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        prepare_binary_inner::<Op, T, N>(device, lhs, rhs, output, <Op as BinaryExpr<Wgsl>>::EXPR)
    }

    fn dispatch_binary<const N: usize>(
        &self,
        device: &WgpuDevice,
        prepared: &Self::PreparedBinary<'_, N>,
    ) -> Result<()> {
        dispatch_prepared(device, prepared, "hephaestus-seam-binary")
    }

    fn prepare_scalar_into<'op, Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'op, WgpuBuffer<T>, N>,
        scalar: T,
        output: StridedView<'op, WgpuBuffer<T>, N>,
    ) -> Result<Self::PreparedScalar<'op, N>>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        prepare_scalar_inner::<Op, T, N>(device, input, scalar, output)
    }

    fn dispatch_scalar<const N: usize>(
        &self,
        device: &WgpuDevice,
        prepared: &Self::PreparedScalar<'_, N>,
    ) -> Result<()> {
        dispatch_prepared(device, prepared, "hephaestus-seam-scalar")
    }

    fn prepare_typed_binary_into<'op, Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        lhs: StridedView<'op, WgpuBuffer<T>, N>,
        rhs: StridedView<'op, WgpuBuffer<T>, N>,
        output: StridedView<'op, WgpuBuffer<T>, N>,
    ) -> Result<Self::PreparedTypedBinary<'op, N>>
    where
        Op: TypedBinaryExpr<Self::Dialect, T>,
        T: DialectScalar<Self::Dialect>,
    {
        prepare_binary_inner::<SeamTypedExpr<Op, T>, T, N>(
            device,
            lhs,
            rhs,
            output,
            <Op as TypedBinaryExpr<Wgsl, T>>::EXPR,
        )
    }

    fn dispatch_typed_binary<const N: usize>(
        &self,
        device: &WgpuDevice,
        prepared: &Self::PreparedTypedBinary<'_, N>,
    ) -> Result<()> {
        dispatch_prepared(device, prepared, "hephaestus-seam-typed-binary")
    }

    fn unary_into<Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, N>,
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()>
    where
        Op: UnaryExpr<Self::Dialect>,
    {
        direct_unary_into::<Op, T, N>(device, input, output)
    }

    fn binary_into<Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        lhs: StridedView<'_, WgpuBuffer<T>, N>,
        rhs: StridedView<'_, WgpuBuffer<T>, N>,
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        direct_binary_into::<Op, T, N>(device, lhs, rhs, output, <Op as BinaryExpr<Wgsl>>::EXPR)
    }

    fn scalar_into<Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, N>,
        scalar: T,
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        direct_scalar_into::<Op, T, N>(device, input, scalar, output)
    }

    fn typed_binary_into<Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        lhs: StridedView<'_, WgpuBuffer<T>, N>,
        rhs: StridedView<'_, WgpuBuffer<T>, N>,
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()>
    where
        Op: TypedBinaryExpr<Self::Dialect, T>,
        T: DialectScalar<Self::Dialect>,
    {
        direct_binary_into::<SeamTypedExpr<Op, T>, T, N>(
            device,
            lhs,
            rhs,
            output,
            <Op as TypedBinaryExpr<Wgsl, T>>::EXPR,
        )
    }

    fn copy_strided_into<const N: usize>(
        &self,
        device: &WgpuDevice,
        src: StridedView<'_, WgpuBuffer<T>, N>,
        dst: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()> {
        require_f16_feature::<T>(device, "copy_strided_into")?;
        direct_unary_into::<IdentityOp, T, N>(device, src, dst)
    }

    fn binary_update_inplace_into<Op, const N: usize>(
        &self,
        device: &WgpuDevice,
        dst: StridedView<'_, WgpuBuffer<T>, N>,
        rhs: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()>
    where
        Op: BinaryExpr<Self::Dialect>,
    {
        direct_binary_update_inplace_into::<Op, T, N>(device, dst, rhs)
    }
}
