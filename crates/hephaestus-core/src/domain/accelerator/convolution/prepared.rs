//! Prepared convolution launches with borrowed device operands.

use core::any::TypeId;

use eunomia::Pod;

use super::key::ConvolutionKey;
use super::metadata::ConvolutionMeta;
use crate::domain::accelerator::device_api::{DeviceApi, LaunchGeometry};
use crate::domain::convolution::ConvolutionForwardOperands;
use crate::domain::error::{HephaestusError, Result};
use crate::domain::launch::BlockWidth;

const BLOCK_WIDTH: BlockWidth = BlockWidth::DEFAULT;

pub(super) fn compile<D, T: 'static>(
    device: &D,
    entry: &'static str,
    spatial_rank: usize,
    bias: bool,
    source: String,
) -> Result<D::Kernel>
where
    D: DeviceApi<CacheKey: From<ConvolutionKey>>,
{
    let key = ConvolutionKey {
        entry,
        scalar: TypeId::of::<T>(),
        spatial_rank,
        bias,
    };
    device.compile_cached(key.into(), entry, || source)
}

/// Prepared forward convolution with borrowed device operands.
pub struct PreparedConvolutionForward<'a, D: DeviceApi, T: Pod> {
    device: &'a D,
    kernel: Option<D::Kernel>,
    input: &'a D::Buffer<T>,
    weight: &'a D::Buffer<T>,
    bias: Option<&'a D::Buffer<T>>,
    output: &'a D::Buffer<T>,
    metadata: ConvolutionMeta,
    elements: usize,
}

impl<'a, D: DeviceApi, T: Pod> PreparedConvolutionForward<'a, D, T> {
    pub(super) fn new<const R: usize>(
        device: &'a D,
        kernel: Option<D::Kernel>,
        operands: ConvolutionForwardOperands<'a, D::Buffer<T>, R>,
        metadata: ConvolutionMeta,
        elements: usize,
    ) -> Self {
        Self {
            device,
            kernel,
            input: operands.input.buffer,
            weight: operands.weight.buffer,
            bias: operands.bias.map(|bias| bias.buffer),
            output: operands.output.buffer,
            metadata,
            elements,
        }
    }

    pub(super) fn dispatch(&self, device: &D) -> Result<()> {
        validate_device(self.device, device)?;
        let Some(kernel) = self.kernel.as_ref() else {
            return Ok(());
        };
        let input = D::device_ptr(self.input);
        let weight = D::device_ptr(self.weight);
        let output = D::device_ptr(self.output);
        if let Some(bias) = self.bias.map(D::device_ptr) {
            let args = [input, weight, bias, output];
            return launch(device, kernel, &self.metadata, self.elements, &args);
        }
        let args = [input, weight, output];
        launch(device, kernel, &self.metadata, self.elements, &args)
    }
}

pub(super) struct PreparedConvolutionGradient<'a, D: DeviceApi, T: Pod> {
    kernel: Option<D::Kernel>,
    first: &'a D::Buffer<T>,
    second: Option<&'a D::Buffer<T>>,
    target: &'a D::Buffer<T>,
    metadata: ConvolutionMeta,
    elements: usize,
}

impl<'a, D: DeviceApi, T: Pod> PreparedConvolutionGradient<'a, D, T> {
    const fn new(
        kernel: Option<D::Kernel>,
        first: &'a D::Buffer<T>,
        second: Option<&'a D::Buffer<T>>,
        target: &'a D::Buffer<T>,
        metadata: ConvolutionMeta,
        elements: usize,
    ) -> Self {
        Self {
            kernel,
            first,
            second,
            target,
            metadata,
            elements,
        }
    }

    fn dispatch(&self, device: &D) -> Result<()> {
        let Some(kernel) = self.kernel.as_ref() else {
            return Ok(());
        };
        let first = D::device_ptr(self.first);
        let target = D::device_ptr(self.target);
        if let Some(second) = self.second.map(D::device_ptr) {
            let args = [first, second, target];
            return launch(device, kernel, &self.metadata, self.elements, &args);
        }
        let args = [first, target];
        launch(device, kernel, &self.metadata, self.elements, &args)
    }
}

/// Every selected additive-gradient kernel prepared as one unit.
pub struct PreparedConvolutionBackward<'a, D: DeviceApi, T: Pod> {
    device: &'a D,
    input: Option<PreparedConvolutionGradient<'a, D, T>>,
    weight: Option<PreparedConvolutionGradient<'a, D, T>>,
    bias: Option<PreparedConvolutionGradient<'a, D, T>>,
}

impl<'a, D: DeviceApi, T: Pod> PreparedConvolutionBackward<'a, D, T> {
    pub(super) const fn new(
        device: &'a D,
        input: Option<PreparedConvolutionGradient<'a, D, T>>,
        weight: Option<PreparedConvolutionGradient<'a, D, T>>,
        bias: Option<PreparedConvolutionGradient<'a, D, T>>,
    ) -> Self {
        Self {
            device,
            input,
            weight,
            bias,
        }
    }

    pub(super) fn gradient(
        kernel: Option<D::Kernel>,
        first: &'a D::Buffer<T>,
        second: Option<&'a D::Buffer<T>>,
        target: &'a D::Buffer<T>,
        metadata: ConvolutionMeta,
        elements: usize,
    ) -> PreparedConvolutionGradient<'a, D, T> {
        PreparedConvolutionGradient::new(kernel, first, second, target, metadata, elements)
    }

    pub(super) fn dispatch(&self, device: &D) -> Result<()> {
        validate_device(self.device, device)?;
        for gradient in [&self.input, &self.weight, &self.bias]
            .into_iter()
            .flatten()
        {
            gradient.dispatch(device)?;
        }
        Ok(())
    }
}

fn validate_device<D: DeviceApi>(owner: &D, requested: &D) -> Result<()> {
    if owner.same_device(requested) {
        Ok(())
    } else {
        Err(HephaestusError::DispatchFailed {
            message: format!(
                "prepared {} convolution belongs to a different device",
                owner.backend_name()
            ),
        })
    }
}

fn launch<D: DeviceApi>(
    device: &D,
    kernel: &D::Kernel,
    metadata: &ConvolutionMeta,
    elements: usize,
    args: &[D::DevicePtr],
) -> Result<()> {
    let blocks = grid_size(elements)?;
    device.launch(
        kernel,
        LaunchGeometry::linear(blocks, BLOCK_WIDTH),
        metadata,
        args,
    )
}

fn grid_size(elements: usize) -> Result<u32> {
    u64::try_from(elements)
        .ok()
        .and_then(|items| BLOCK_WIDTH.checked_covering_blocks(items))
        .ok_or_else(|| HephaestusError::DispatchFailed {
            message: format!("convolution element count {elements} exceeds the grid range"),
        })
}
