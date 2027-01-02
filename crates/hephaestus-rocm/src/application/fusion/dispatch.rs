//! Validation and dispatch for the ROCm runtime-rank fusion seam.

use std::any::TypeId;
use std::sync::Arc;

use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, ComputeDevice, DeviceBuffer, DynamicStridedView, FusedElementwiseOps,
    FusedExpression, FusedReduction, FusedReductionOps, FusionLayoutInfo, FusionPipelineKey,
    FusionScalar, HephaestusError, HipC, MAX_FUSION_RANK, Result, elementwise_source,
    fusion_expression_shape, reduction_source, validate_c_expression_source,
};
use smallvec::SmallVec;

use crate::application::pipeline::{LaunchConfig, cached_fusion_kernel, grid_size, launch_kernel};
use crate::infrastructure::DevicePtr;
use crate::{RocmBuffer, RocmDevice};

struct FusedElementwiseKernel;
struct FusedReductionKernel;

struct FusionKernelSpec {
    family: TypeId,
    reduction: Option<FusedReduction>,
    expression: Arc<str>,
    entry: &'static str,
}

fn validate_common<T: Pod>(
    device: &RocmDevice,
    inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
    output: DynamicStridedView<'_, RocmBuffer<T>>,
) -> Result<usize> {
    if inputs.is_empty() {
        return Err(HephaestusError::InvalidConfiguration {
            message: "ROCm fusion expression must contain at least one tensor input".to_string(),
        });
    }
    crate::application::validate_buffer_owner(output.buffer, device, "fusion output")?;
    if output.layout.shape.len() != output.layout.strides.len() {
        return Err(HephaestusError::DispatchFailed {
            message: "ROCm fusion output layout shape and stride ranks differ".to_string(),
        });
    }
    for input in inputs {
        crate::application::validate_buffer_owner(input.buffer, device, "fusion input")?;
        if input.layout.shape.len() != input.layout.strides.len() {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm fusion input layout shape and stride ranks differ".to_string(),
            });
        }
        if output.buffer.aliases(input.buffer) {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm fusion output buffer must not alias an input buffer".to_string(),
            });
        }
        input
            .layout
            .validate_storage_len(input.buffer.len())
            .map_err(|error| HephaestusError::DispatchFailed {
                message: format!("ROCm fusion input layout rejected: {error}"),
            })?;
    }
    output
        .layout
        .validate_storage_len(output.buffer.len())
        .map_err(|error| HephaestusError::DispatchFailed {
            message: format!("ROCm fusion output layout rejected: {error}"),
        })?;
    if !output
        .layout
        .is_injective()
        .map_err(|error| HephaestusError::DispatchFailed {
            message: format!("ROCm fusion output injectivity proof failed: {error}"),
        })?
    {
        return Err(HephaestusError::DispatchFailed {
            message: "ROCm fusion output layout must be injective".to_string(),
        });
    }
    if output.layout.ndim() > MAX_FUSION_RANK {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "ROCm fusion supports rank <= {MAX_FUSION_RANK}, got {}",
                output.layout.ndim()
            ),
        });
    }
    output
        .layout
        .checked_size()
        .map_err(|error| HephaestusError::DispatchFailed {
            message: format!("ROCm fusion output layout rejected: {error}"),
        })
}

fn metadata_for_elementwise<T: Pod>(
    inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
    output: DynamicStridedView<'_, RocmBuffer<T>>,
) -> Result<SmallVec<[FusionLayoutInfo; 8]>> {
    let mut metadata = SmallVec::with_capacity(inputs.len() + 1);
    for input in inputs {
        let broadcasted = input
            .layout
            .broadcast(&output.layout.shape)
            .map_err(|error| HephaestusError::DispatchFailed {
                message: format!("ROCm fusion input is not broadcastable: {error}"),
            })?;
        broadcasted
            .validate_storage_len(input.buffer.len())
            .map_err(|error| HephaestusError::DispatchFailed {
                message: format!("ROCm broadcast fusion input layout rejected: {error}"),
            })?;
        metadata.push(FusionLayoutInfo::from_layout(&broadcasted, None)?);
    }
    metadata.push(FusionLayoutInfo::from_layout(output.layout, None)?);
    Ok(metadata)
}

fn reduction_metadata<T: Pod>(
    inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
    output: DynamicStridedView<'_, RocmBuffer<T>>,
    axis: usize,
) -> Result<(SmallVec<[FusionLayoutInfo; 8]>, usize)> {
    let shape = fusion_expression_shape(inputs)?;
    if axis >= shape.len() {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "ROCm fusion reduction axis {axis} is out of range for rank {}",
                shape.len()
            ),
        });
    }
    if output.layout.ndim() != shape.len() {
        return Err(HephaestusError::DispatchFailed {
            message: format!(
                "ROCm fusion reduction output rank {} does not match expression rank {}",
                output.layout.ndim(),
                shape.len()
            ),
        });
    }
    for (output_axis, (&actual, &expected)) in
        output.layout.shape.iter().zip(shape.iter()).enumerate()
    {
        let expected = if output_axis == axis { 1 } else { expected };
        if actual != expected {
            return Err(HephaestusError::DispatchFailed {
                message: format!(
                    "ROCm fusion reduction output shape {:?} does not match expected {:?}",
                    output.layout.shape,
                    shape
                        .iter()
                        .enumerate()
                        .map(|(index, &extent)| if index == axis { 1 } else { extent })
                        .collect::<Vec<_>>()
                ),
            });
        }
    }
    let axis_length = shape[axis];
    let mut metadata = SmallVec::with_capacity(inputs.len() + 1);
    for input in inputs {
        let broadcasted =
            input
                .layout
                .broadcast(&shape)
                .map_err(|error| HephaestusError::DispatchFailed {
                    message: format!("ROCm fusion input is not broadcastable: {error}"),
                })?;
        broadcasted
            .validate_storage_len(input.buffer.len())
            .map_err(|error| HephaestusError::DispatchFailed {
                message: format!("ROCm broadcast fusion input layout rejected: {error}"),
            })?;
        metadata.push(FusionLayoutInfo::from_layout(
            &broadcasted,
            Some((axis, axis_length)),
        )?);
    }
    metadata.push(FusionLayoutInfo::from_layout(
        output.layout,
        Some((axis, axis_length)),
    )?);
    Ok((metadata, axis_length))
}

fn submit<T>(
    device: &RocmDevice,
    input_buffers: &[&RocmBuffer<T>],
    output: DynamicStridedView<'_, RocmBuffer<T>>,
    metadata: &[FusionLayoutInfo],
    spec: FusionKernelSpec,
    source: impl FnOnce() -> Result<String>,
) -> Result<()>
where
    T: FusionScalar<HipC>,
{
    let output_len =
        output
            .layout
            .checked_size()
            .map_err(|error| HephaestusError::DispatchFailed {
                message: format!("ROCm fusion output layout rejected: {error}"),
            })?;
    if output_len == 0 {
        return Ok(());
    }
    let rank =
        u32::try_from(output.layout.ndim()).map_err(|_| HephaestusError::InvalidConfiguration {
            message: "ROCm fusion rank exceeds u32 range".to_string(),
        })?;
    let input_count =
        u32::try_from(input_buffers.len()).map_err(|_| HephaestusError::InvalidConfiguration {
            message: "ROCm fusion input count exceeds u32 range".to_string(),
        })?;
    let key = FusionPipelineKey {
        family: spec.family,
        scalar: TypeId::of::<T>(),
        rank,
        input_count,
        reduction: spec.reduction,
        expression: spec.expression,
    };
    let kernel = cached_fusion_kernel(device, key, spec.entry, move || {
        source().expect("ROCm fusion source validated before cache lookup")
    })?;
    let metadata_buffer = device.upload(metadata)?;
    let grid = grid_size(output_len, BlockWidth::DEFAULT)?;
    let mut device_ptrs: SmallVec<[DevicePtr; 8]> =
        input_buffers.iter().map(|buffer| buffer.raw()).collect();
    let mut output_value: DevicePtr = output.buffer.raw();
    let mut metadata_value: DevicePtr = metadata_buffer.raw();
    let mut args: SmallVec<[*mut core::ffi::c_void; 10]> = device_ptrs
        .iter_mut()
        .map(|ptr| ptr as *mut DevicePtr as *mut core::ffi::c_void)
        .collect();
    args.push(&mut output_value as *mut DevicePtr as *mut core::ffi::c_void);
    args.push(&mut metadata_value as *mut DevicePtr as *mut core::ffi::c_void);
    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid, BlockWidth::DEFAULT),
        &mut args,
    )
}

pub(crate) fn fused_elementwise_into<T, E>(
    device: &RocmDevice,
    expression: &E,
    inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
    output: DynamicStridedView<'_, RocmBuffer<T>>,
) -> Result<()>
where
    T: FusionScalar<HipC>,
    E: FusedExpression<HipC>,
{
    let expression_source = expression.source();
    validate_c_expression_source(&expression_source)?;
    validate_common(device, inputs, output)?;
    let metadata = metadata_for_elementwise(inputs, output)?;
    let input_count = inputs.len();
    let expression_arc: Arc<str> = Arc::from(expression_source.as_ref());
    let expression_key = Arc::clone(&expression_arc);
    let input_buffers: SmallVec<[&RocmBuffer<T>; 8]> =
        inputs.iter().map(|input| input.buffer).collect();
    submit(
        device,
        &input_buffers,
        output,
        &metadata,
        FusionKernelSpec {
            family: TypeId::of::<FusedElementwiseKernel>(),
            reduction: None,
            expression: expression_key,
            entry: "fused_elementwise_kernel",
        },
        move || Ok(elementwise_source::<HipC, T>(input_count, &expression_arc)),
    )
}

pub(crate) fn fused_reduce_into<T, E>(
    device: &RocmDevice,
    expression: &E,
    inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
    reduction: FusedReduction,
    axis: usize,
    output: DynamicStridedView<'_, RocmBuffer<T>>,
) -> Result<()>
where
    T: FusionScalar<HipC>,
    E: FusedExpression<HipC>,
{
    let expression_source = expression.source();
    validate_c_expression_source(&expression_source)?;
    validate_common(device, inputs, output)?;
    let (metadata, axis_length) = reduction_metadata(inputs, output, axis)?;
    if matches!(
        reduction,
        FusedReduction::Mean | FusedReduction::Maximum | FusedReduction::Minimum
    ) && axis_length == 0
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("ROCm fused {reduction:?} reduction does not define an empty axis"),
        });
    }
    let input_count = inputs.len();
    let expression_arc: Arc<str> = Arc::from(expression_source.as_ref());
    let expression_key = Arc::clone(&expression_arc);
    let mut empty_input_buffers: SmallVec<[Option<RocmBuffer<T>>; 8]> =
        SmallVec::with_capacity(input_count);
    for input in inputs {
        empty_input_buffers.push(
            (input.buffer.len() == 0)
                .then(|| device.alloc_zeroed::<T>(1))
                .transpose()?,
        );
    }
    let input_buffers: SmallVec<[&RocmBuffer<T>; 8]> = inputs
        .iter()
        .zip(&empty_input_buffers)
        .map(|(input, replacement)| replacement.as_ref().map_or(input.buffer, |buffer| buffer))
        .collect();
    submit(
        device,
        &input_buffers,
        output,
        &metadata,
        FusionKernelSpec {
            family: TypeId::of::<FusedReductionKernel>(),
            reduction: Some(reduction),
            expression: expression_key,
            entry: "fused_reduction_kernel",
        },
        move || {
            Ok(reduction_source::<HipC, T>(
                input_count,
                &expression_arc,
                reduction,
            ))
        },
    )
}

/// Static provider value implementing both runtime fusion roles.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmFusionOps;

impl<T> FusedElementwiseOps<RocmDevice, T> for RocmFusionOps
where
    T: FusionScalar<HipC>,
{
    type Dialect = HipC;

    fn fused_elementwise_into<E>(
        &self,
        device: &RocmDevice,
        expression: &E,
        inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
        output: DynamicStridedView<'_, RocmBuffer<T>>,
    ) -> Result<()>
    where
        E: FusedExpression<Self::Dialect>,
    {
        fused_elementwise_into(device, expression, inputs, output)
    }
}

impl<T> FusedReductionOps<RocmDevice, T> for RocmFusionOps
where
    T: FusionScalar<HipC>,
{
    type Dialect = HipC;

    fn fused_reduce_into<E>(
        &self,
        device: &RocmDevice,
        expression: &E,
        inputs: &[DynamicStridedView<'_, RocmBuffer<T>>],
        reduction: FusedReduction,
        axis: usize,
        output: DynamicStridedView<'_, RocmBuffer<T>>,
    ) -> Result<()>
    where
        E: FusedExpression<Self::Dialect>,
    {
        fused_reduce_into(device, expression, inputs, reduction, axis, output)
    }
}
