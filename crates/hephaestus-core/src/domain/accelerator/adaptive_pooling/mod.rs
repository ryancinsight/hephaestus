//! Shared CUDA/HIP adaptive pooling through the device-API seam.

mod source;

use core::any::TypeId;

use eunomia::Pod;

use super::device_api::{DeviceApi, LaunchGeometry};
use crate::domain::adaptive_pooling::{AdaptivePoolingMode, plan_adaptive_pooling_dispatch};
use crate::{BlockWidth, DeviceBuffer, DialectScalar, Result, StridedView};

const ENTRY: &str = "adaptive_pooling_kernel";

/// Cache key for one C-family adaptive-pooling specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdaptivePoolingKey {
    /// Host scalar identity.
    pub scalar: TypeId,
    /// Whether this kernel reduces by maximum.
    pub maximum: bool,
    /// Whether window products require 64-bit arithmetic.
    pub wide_windows: bool,
}

/// Validate and launch adaptive pooling on a C-family backend.
///
/// # Errors
///
/// Returns a typed layout, compilation, or launch failure.
pub fn adaptive_pool_axis_into<D, T>(
    device: &D,
    input: StridedView<'_, D::Buffer<T>, 2>,
    axis: usize,
    mode: AdaptivePoolingMode,
    output: StridedView<'_, D::Buffer<T>, 2>,
) -> Result<()>
where
    D: DeviceApi,
    D::CacheKey: From<AdaptivePoolingKey>,
    T: DialectScalar<D::Dialect> + Pod,
{
    let Some(plan) = plan_adaptive_pooling_dispatch(
        input.layout,
        input.buffer.len(),
        output.layout,
        output.buffer.len(),
        axis,
    )?
    else {
        return Ok(());
    };
    let key = AdaptivePoolingKey {
        scalar: TypeId::of::<T>(),
        maximum: matches!(mode, AdaptivePoolingMode::Maximum),
        wide_windows: plan.wide_windows(),
    };
    let kernel = device.compile_cached(key.into(), ENTRY, || {
        source::adaptive_pooling_source::<D::Dialect, T>(mode, key.wide_windows)
    })?;
    let width = BlockWidth::DEFAULT;
    let geometry = LaunchGeometry::linear(plan.work_items.div_ceil(width.get()), width);
    device.launch(
        &kernel,
        geometry,
        &plan,
        &[D::device_ptr(input.buffer), D::device_ptr(output.buffer)],
    )
}
