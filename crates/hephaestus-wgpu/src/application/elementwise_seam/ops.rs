use std::any::TypeId;
use std::marker::PhantomData;

use eunomia::Pod;
use hephaestus_core::{
    BinaryExpr, BlockWidth, DialectScalar, ElementwiseOps, HephaestusError, Result, StridedView,
    TypedBinaryExpr, UnaryExpr, Wgsl,
};

use crate::application::canary;
use crate::application::elementwise::reject_unsupported_unary;
use crate::application::pipeline::{try_cached_pipeline, workgroups, workgroups_2d};
use crate::application::prepared::validate_buffer_owner;
use crate::application::strided::{map_layout_err, pad_shape, pad_strides, to_u32, validate_out};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

use super::binary::prepare_binary_inner;
use super::dispatch::dispatch_prepared;
use super::scalar::{prepare_scalar_inner, scalar_shader};
use super::shaders::{
    ContigMeta, binary_shader, contig_binary_shader, contig_scalar_shader, contig_unary_shader,
    unary_shader,
};
use super::typed::SeamTypedExpr;
use super::types::WgpuElementwiseOps;
use super::types::{PreparedElementwise, SeamBinaryKernel, SeamScalarKernel, SeamUnaryKernel};
use super::unary::prepare_unary_inner;
use super::validate::validate_rank;

struct ContigUnaryKernel<Op>(PhantomData<Op>);
struct ContigBinaryKernel<Op>(PhantomData<Op>);
struct ContigScalarKernel<Op>(PhantomData<Op>);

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
        let pipeline = try_cached_pipeline(
            device,
            (
                TypeId::of::<ContigUnaryKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-unary-contig",
            || contig_unary_shader::<T, Op>(BlockWidth::DEFAULT),
        )?;
        let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<ContigMeta>(1)?)?;
        device
            .queue()
            .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
        let bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-seam-unary-contig"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: input.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output.buffer.as_entire_binding(),
                    },
                ],
            });
        return device.submit_pass_or_batch(
            "hephaestus-seam-unary-contig",
            [meta_buffer],
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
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
    let pipeline = try_cached_pipeline(
        device,
        (
            TypeId::of::<SeamUnaryKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-unary",
        || unary_shader::<T, Op>(BlockWidth::DEFAULT),
    )?;
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<
        crate::application::strided::StridedMeta,
    >(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-seam-unary"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output.buffer.as_entire_binding(),
                },
            ],
        });
    device.submit_pass_or_batch("hephaestus-seam-unary", [meta_buffer], |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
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
        let pipeline = try_cached_pipeline(
            device,
            (
                TypeId::of::<ContigBinaryKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-binary-contig",
            || contig_binary_shader::<T>(BlockWidth::DEFAULT, expr),
        )?;
        let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<ContigMeta>(1)?)?;
        device
            .queue()
            .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
        let bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-seam-binary-contig"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lhs.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: rhs.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.buffer.as_entire_binding(),
                    },
                ],
            });
        return device.submit_pass_or_batch(
            "hephaestus-seam-binary-contig",
            [meta_buffer],
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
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
    let pipeline = try_cached_pipeline(
        device,
        (
            TypeId::of::<SeamBinaryKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-binary",
        || binary_shader::<T>(BlockWidth::DEFAULT, expr),
    )?;
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<
        crate::application::strided::StridedMeta,
    >(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-seam-binary"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lhs.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rhs.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.buffer.as_entire_binding(),
                },
            ],
        });
    device.submit_pass_or_batch("hephaestus-seam-binary", [meta_buffer], |pass| {
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups_x, groups_y, 1);
    })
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
        let pipeline = try_cached_pipeline(
            device,
            (
                TypeId::of::<ContigScalarKernel<Op>>(),
                TypeId::of::<T>(),
                BlockWidth::DEFAULT.get(),
            ),
            "hephaestus-seam-scalar-contig",
            || contig_scalar_shader::<T, Op>(BlockWidth::DEFAULT),
        )?;
        let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<ContigMeta>(1)?)?;
        device
            .queue()
            .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
        let scalar_bytes = WgpuDevice::padded_host_bytes(core::slice::from_ref(&scalar))?;
        let scalar_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<T>(1)?.max(4))?;
        device
            .queue()
            .write_buffer(&scalar_buffer, 0, &scalar_bytes);
        let bind_group = device
            .inner()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hephaestus-seam-scalar-contig"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: input.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: scalar_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: output.buffer.as_entire_binding(),
                    },
                ],
            });
        return device.submit_pass_or_batch(
            "hephaestus-seam-scalar-contig",
            [meta_buffer, scalar_buffer],
            |pass| {
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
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
    let pipeline = try_cached_pipeline(
        device,
        (
            TypeId::of::<SeamScalarKernel<Op>>(),
            TypeId::of::<T>(),
            BlockWidth::DEFAULT.get(),
        ),
        "hephaestus-seam-scalar",
        || scalar_shader::<T, Op>(BlockWidth::DEFAULT),
    )?;
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<
        crate::application::strided::StridedMeta,
    >(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
    let scalar_bytes = WgpuDevice::padded_host_bytes(core::slice::from_ref(&scalar))?;
    let scalar_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<T>(1)?.max(4))?;
    device
        .queue()
        .write_buffer(&scalar_buffer, 0, &scalar_bytes);
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-seam-scalar"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: input.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scalar_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.buffer.as_entire_binding(),
                },
            ],
        });
    device.submit_pass_or_batch(
        "hephaestus-seam-scalar",
        [meta_buffer, scalar_buffer],
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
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
}
