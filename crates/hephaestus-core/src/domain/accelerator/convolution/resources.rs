//! Operand device membership and aliasing checks.

use eunomia::Pod;

use crate::domain::accelerator::device_api::DeviceApi;
use crate::domain::convolution::{ConvolutionBackwardOperands, ConvolutionForwardOperands};
use crate::domain::error::{HephaestusError, Result};

#[doc(hidden)]
pub fn validate_forward_device<D: DeviceApi, T: Pod, const R: usize>(
    device: &D,
    operands: &ConvolutionForwardOperands<'_, D::Buffer<T>, R>,
) -> Result<()> {
    let all_match = device.owns_buffer(operands.input.buffer)
        && device.owns_buffer(operands.weight.buffer)
        && operands
            .bias
            .is_none_or(|bias| device.owns_buffer(bias.buffer))
        && device.owns_buffer(operands.output.buffer);
    require_matching_device(device, all_match)
}

#[doc(hidden)]
pub fn validate_backward_device<D: DeviceApi, T: Pod, const R: usize>(
    device: &D,
    operands: &ConvolutionBackwardOperands<'_, D::Buffer<T>, R>,
) -> Result<()> {
    let all_match = device.owns_buffer(operands.input.buffer)
        && device.owns_buffer(operands.weight.buffer)
        && device.owns_buffer(operands.grad_output.buffer)
        && operands
            .gradients
            .input
            .is_none_or(|view| device.owns_buffer(view.buffer))
        && operands
            .gradients
            .weight
            .is_none_or(|view| device.owns_buffer(view.buffer))
        && operands
            .gradients
            .bias
            .is_none_or(|view| device.owns_buffer(view.buffer));
    require_matching_device(device, all_match)
}

#[doc(hidden)]
#[must_use]
pub fn forward_aliases<D: DeviceApi, T: Pod, const R: usize>(
    operands: &ConvolutionForwardOperands<'_, D::Buffer<T>, R>,
) -> bool {
    D::buffers_alias(operands.output.buffer, operands.input.buffer)
        || D::buffers_alias(operands.output.buffer, operands.weight.buffer)
        || operands
            .bias
            .is_some_and(|bias| D::buffers_alias(operands.output.buffer, bias.buffer))
}

#[doc(hidden)]
#[must_use]
pub fn backward_aliases<D: DeviceApi, T: Pod, const R: usize>(
    operands: &ConvolutionBackwardOperands<'_, D::Buffer<T>, R>,
) -> bool {
    let reads = [
        operands.input.buffer,
        operands.weight.buffer,
        operands.grad_output.buffer,
    ];
    let input = operands.gradients.input.map(|view| view.buffer);
    let weight = operands.gradients.weight.map(|view| view.buffer);
    let bias = operands.gradients.bias.map(|view| view.buffer);
    let target_reads_alias = [input, weight, bias]
        .into_iter()
        .flatten()
        .any(|target| reads.into_iter().any(|read| D::buffers_alias(target, read)));
    let targets_alias = input.is_some_and(|input| {
        weight.is_some_and(|weight| D::buffers_alias(input, weight))
            || bias.is_some_and(|bias| D::buffers_alias(input, bias))
    }) || weight
        .is_some_and(|weight| bias.is_some_and(|bias| D::buffers_alias(weight, bias)));
    target_reads_alias || targets_alias
}

fn require_matching_device<D: DeviceApi>(device: &D, all_match: bool) -> Result<()> {
    if all_match {
        Ok(())
    } else {
        Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "{} convolution operands must belong to the dispatch device",
                device.backend_name()
            ),
        })
    }
}
