//! Generic C-family implementation of the provider-owned convolution seam.

use core::marker::PhantomData;

use eunomia::Pod;
use leto::{ConvolutionParameters, TransposedConvolutionParameters};

use super::key::ConvolutionKey;
use super::metadata::ConvolutionMeta;
use super::prepared::{
    PreparedConvolutionBackward, PreparedConvolutionForward, PreparedConvolutionGradient, compile,
};
use super::resources::{
    backward_aliases, forward_aliases, validate_backward_device, validate_forward_device,
};
use super::routing::{
    BiasMode, ConvolutionDirection, GradientTarget, forward_label, gradient_label,
    validate_spatial_rank,
};
use super::source::{backward_source, forward_source};
use crate::domain::accelerator::device_api::DeviceApi;
use crate::domain::convolution::{
    ConvolutionBackwardOperands, ConvolutionForwardOperands, ConvolutionOps,
    plan_convolution_backward, plan_convolution_forward, plan_transposed_convolution_backward,
    plan_transposed_convolution_forward,
};
use crate::domain::dialect::{CudaC, DialectScalar, HipC, KernelDialect};
use crate::domain::error::{HephaestusError, Result};
use crate::domain::view::StridedView;

/// A kernel dialect that compiles the shared C-family convolution source.
///
/// CUDA C and HIP C accept the same text, so both opt in; a dialect whose
/// launch ABI or syntax differs (WGSL, MSL) keeps its own provider.
pub trait ConvolutionDialect: KernelDialect {}

impl ConvolutionDialect for CudaC {}
impl ConvolutionDialect for HipC {}

/// Device bound shared by the generic convolution helpers.
trait Device: DeviceApi<CacheKey: From<ConvolutionKey>, Dialect: ConvolutionDialect> {}

impl<D> Device for D where D: DeviceApi<CacheKey: From<ConvolutionKey>, Dialect: ConvolutionDialect> {}

/// Generic C-family implementation of regular and transposed convolution.
///
/// Monomorphizes per [`DeviceApi`]; vendor crates alias it instead of
/// carrying a copy of the planning, metadata, source and launch code.
#[derive(Clone, Copy, Debug)]
pub struct CFamilyConvolutionOps<D>(PhantomData<fn() -> D>);

impl<D> CFamilyConvolutionOps<D> {
    /// Construct the convolution operation marker for device `D`.
    #[must_use]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D> Default for CFamilyConvolutionOps<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D, T> ConvolutionOps<D, T> for CFamilyConvolutionOps<D>
where
    D: Device + 'static,
    T: DialectScalar<D::Dialect> + Pod + Send + Sync + 'static,
{
    type PreparedForward<'a, const R: usize, const S: usize>
        = PreparedConvolutionForward<'a, D, T>
    where
        D: 'a,
        T: 'a;
    type PreparedBackward<'a, const R: usize, const S: usize>
        = PreparedConvolutionBackward<'a, D, T>
    where
        D: 'a,
        T: 'a;
    type PreparedTransposedForward<'a, const R: usize, const S: usize>
        = PreparedConvolutionForward<'a, D, T>
    where
        D: 'a,
        T: 'a;
    type PreparedTransposedBackward<'a, const R: usize, const S: usize>
        = PreparedConvolutionBackward<'a, D, T>
    where
        D: 'a,
        T: 'a;

    fn prepare_convolution_forward<'a, const R: usize, const S: usize>(
        &self,
        device: &'a D,
        operands: ConvolutionForwardOperands<'a, D::Buffer<T>, R>,
        parameters: ConvolutionParameters<S>,
    ) -> Result<Self::PreparedForward<'a, R, S>> {
        validate_spatial_rank::<S>()?;
        validate_forward_device(device, &operands)?;
        let plan = plan_convolution_forward::<T, _, R, S>(
            &operands,
            parameters,
            forward_aliases::<D, T, R>(&operands),
        )?;
        plan.validate_address_limit(signed_address_limit())?;
        let metadata = ConvolutionMeta::regular_forward(
            operands.input.layout,
            operands.weight.layout,
            operands.output.layout,
            operands.bias.map(|bias| bias.layout),
            parameters,
        )?;
        prepare_forward(
            device,
            operands,
            metadata,
            plan.output_elements,
            ConvolutionDirection::Regular,
        )
    }

    fn dispatch_convolution_forward<const R: usize, const S: usize>(
        &self,
        device: &D,
        prepared: &Self::PreparedForward<'_, R, S>,
    ) -> Result<()> {
        prepared.dispatch(device)
    }

    fn prepare_convolution_backward<'a, const R: usize, const S: usize>(
        &self,
        device: &'a D,
        operands: ConvolutionBackwardOperands<'a, D::Buffer<T>, R>,
        parameters: ConvolutionParameters<S>,
    ) -> Result<Self::PreparedBackward<'a, R, S>> {
        validate_spatial_rank::<S>()?;
        validate_backward_device(device, &operands)?;
        let plan = plan_convolution_backward::<T, _, R, S>(
            &operands,
            parameters,
            backward_aliases::<D, T, R>(&operands),
        )?;
        plan.validate_address_limit(signed_address_limit())?;
        let metadata = ConvolutionMeta::regular_backward(
            operands.input.layout,
            operands.weight.layout,
            operands.grad_output.layout,
            parameters,
        )?;
        prepare_backward(device, operands, metadata, ConvolutionDirection::Regular)
    }

    fn dispatch_convolution_backward<const R: usize, const S: usize>(
        &self,
        device: &D,
        prepared: &Self::PreparedBackward<'_, R, S>,
    ) -> Result<()> {
        prepared.dispatch(device)
    }

    fn prepare_convolution_transposed_forward<'a, const R: usize, const S: usize>(
        &self,
        device: &'a D,
        operands: ConvolutionForwardOperands<'a, D::Buffer<T>, R>,
        parameters: TransposedConvolutionParameters<S>,
    ) -> Result<Self::PreparedTransposedForward<'a, R, S>> {
        validate_spatial_rank::<S>()?;
        validate_forward_device(device, &operands)?;
        let plan = plan_transposed_convolution_forward::<T, _, R, S>(
            &operands,
            parameters,
            forward_aliases::<D, T, R>(&operands),
        )?;
        plan.validate_address_limit(signed_address_limit())?;
        let metadata = ConvolutionMeta::transposed_forward(
            operands.input.layout,
            operands.weight.layout,
            operands.output.layout,
            operands.bias.map(|bias| bias.layout),
            parameters,
        )?;
        prepare_forward(
            device,
            operands,
            metadata,
            plan.output_elements,
            ConvolutionDirection::Transposed,
        )
    }

    fn dispatch_convolution_transposed_forward<const R: usize, const S: usize>(
        &self,
        device: &D,
        prepared: &Self::PreparedTransposedForward<'_, R, S>,
    ) -> Result<()> {
        prepared.dispatch(device)
    }

    fn prepare_convolution_transposed_backward<'a, const R: usize, const S: usize>(
        &self,
        device: &'a D,
        operands: ConvolutionBackwardOperands<'a, D::Buffer<T>, R>,
        parameters: TransposedConvolutionParameters<S>,
    ) -> Result<Self::PreparedTransposedBackward<'a, R, S>> {
        validate_spatial_rank::<S>()?;
        validate_backward_device(device, &operands)?;
        let plan = plan_transposed_convolution_backward::<T, _, R, S>(
            &operands,
            parameters,
            backward_aliases::<D, T, R>(&operands),
        )?;
        plan.validate_address_limit(signed_address_limit())?;
        let metadata = ConvolutionMeta::transposed_backward(
            operands.input.layout,
            operands.weight.layout,
            operands.grad_output.layout,
            parameters,
        )?;
        prepare_backward(device, operands, metadata, ConvolutionDirection::Transposed)
    }

    fn dispatch_convolution_transposed_backward<const R: usize, const S: usize>(
        &self,
        device: &D,
        prepared: &Self::PreparedTransposedBackward<'_, R, S>,
    ) -> Result<()> {
        prepared.dispatch(device)
    }
}

fn prepare_forward<'a, D, T, const R: usize>(
    device: &'a D,
    operands: ConvolutionForwardOperands<'a, D::Buffer<T>, R>,
    metadata: ConvolutionMeta,
    elements: usize,
    direction: ConvolutionDirection,
) -> Result<PreparedConvolutionForward<'a, D, T>>
where
    D: Device + 'static,
    T: DialectScalar<D::Dialect> + Pod + 'static,
{
    let (_, entry) = forward_label(direction);
    let bias_mode = if operands.bias.is_some() {
        BiasMode::Present
    } else {
        BiasMode::Absent
    };
    let kernel = if elements == 0 {
        None
    } else {
        let source = forward_source(T::TYPE_TOKEN, entry, direction, bias_mode, R - 2);
        Some(compile::<D, T>(
            device,
            entry,
            R - 2,
            bias_mode == BiasMode::Present,
            source,
        )?)
    };
    Ok(PreparedConvolutionForward::new(
        device, kernel, operands, metadata, elements,
    ))
}

fn prepare_backward<'a, D, T, const R: usize>(
    device: &'a D,
    operands: ConvolutionBackwardOperands<'a, D::Buffer<T>, R>,
    metadata: ConvolutionMeta,
    direction: ConvolutionDirection,
) -> Result<PreparedConvolutionBackward<'a, D, T>>
where
    D: Device + 'static,
    T: DialectScalar<D::Dialect> + Pod + 'static,
{
    let input = operands
        .gradients
        .input
        .map(|target| {
            prepare_gradient(
                device,
                &operands,
                target,
                metadata,
                direction,
                GradientTarget::Input,
            )
        })
        .transpose()?;
    let weight = operands
        .gradients
        .weight
        .map(|target| {
            prepare_gradient(
                device,
                &operands,
                target,
                metadata,
                direction,
                GradientTarget::Weight,
            )
        })
        .transpose()?;
    let bias = operands
        .gradients
        .bias
        .map(|target| prepare_bias_gradient(device, &operands, target, metadata, direction))
        .transpose()?;
    Ok(PreparedConvolutionBackward::new(
        device, input, weight, bias,
    ))
}

fn prepare_gradient<'a, D, T, const R: usize>(
    device: &D,
    operands: &ConvolutionBackwardOperands<'a, D::Buffer<T>, R>,
    target: StridedView<'a, D::Buffer<T>, R>,
    metadata: ConvolutionMeta,
    direction: ConvolutionDirection,
    gradient: GradientTarget,
) -> Result<PreparedConvolutionGradient<'a, D, T>>
where
    D: Device + 'static,
    T: DialectScalar<D::Dialect> + Pod + 'static,
{
    let (_, entry) = gradient_label(direction, gradient);
    let elements = target.layout.checked_size().map_err(layout_error)?;
    let kernel = if elements == 0 {
        None
    } else {
        let source = backward_source(T::TYPE_TOKEN, entry, direction, gradient, R - 2);
        Some(compile::<D, T>(device, entry, R - 2, false, source)?)
    };
    let metadata = metadata.with_target(target.layout)?;
    let second = match gradient {
        GradientTarget::Input => operands.weight.buffer,
        GradientTarget::Weight => operands.input.buffer,
        GradientTarget::Bias => {
            return Err(HephaestusError::InvalidConfiguration {
                message: "bias gradient must use the bias preparation path".to_string(),
            });
        }
    };
    Ok(PreparedConvolutionBackward::gradient(
        kernel,
        operands.grad_output.buffer,
        Some(second),
        target.buffer,
        metadata,
        elements,
    ))
}

fn prepare_bias_gradient<'a, D, T, const R: usize>(
    device: &D,
    operands: &ConvolutionBackwardOperands<'a, D::Buffer<T>, R>,
    target: StridedView<'a, D::Buffer<T>, 1>,
    metadata: ConvolutionMeta,
    direction: ConvolutionDirection,
) -> Result<PreparedConvolutionGradient<'a, D, T>>
where
    D: Device + 'static,
    T: DialectScalar<D::Dialect> + Pod + 'static,
{
    let gradient = GradientTarget::Bias;
    let (_, entry) = gradient_label(direction, gradient);
    let elements = target.layout.checked_size().map_err(layout_error)?;
    let kernel = if elements == 0 {
        None
    } else {
        let source = backward_source(T::TYPE_TOKEN, entry, direction, gradient, R - 2);
        Some(compile::<D, T>(device, entry, R - 2, false, source)?)
    };
    Ok(PreparedConvolutionBackward::gradient(
        kernel,
        operands.grad_output.buffer,
        None,
        target.buffer,
        metadata.with_target(target.layout)?,
        elements,
    ))
}

fn signed_address_limit() -> usize {
    usize::try_from(i32::MAX).expect("invariant: supported hosts represent i32 in usize")
}

fn layout_error(error: leto::LetoError) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: format!("convolution target layout rejected: {error}"),
    }
}
