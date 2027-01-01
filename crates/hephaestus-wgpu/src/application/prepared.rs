//! Shared validation and submission for prepared WGPU operations.

use hephaestus_core::{HephaestusError, Result};

use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::{PipelineCache, WgpuDevice};

#[inline]
pub(crate) fn device_owner(device: &WgpuDevice) -> PipelineCache {
    device.pipeline_cache.clone()
}

pub(crate) fn validate_device_owner(
    owner: &PipelineCache,
    device: &WgpuDevice,
    operation: &str,
) -> Result<()> {
    if std::sync::Arc::ptr_eq(owner, &device.pipeline_cache) {
        Ok(())
    } else {
        Err(HephaestusError::DispatchFailed {
            message: format!("prepared WGPU {operation} belongs to a different device"),
        })
    }
}

pub(crate) fn validate_buffer_owner<T>(
    buffer: &WgpuBuffer<T>,
    device: &WgpuDevice,
    operation: &str,
) -> Result<()> {
    if buffer.belongs_to(&device.pipeline_cache) {
        Ok(())
    } else {
        Err(HephaestusError::DispatchFailed {
            message: format!("WGPU {operation} buffer belongs to a different device"),
        })
    }
}

pub(crate) fn checked_bind_group(
    device: &WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    label: &'static str,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> Result<wgpu::BindGroup> {
    device
        .scoped_operation(label, || {
            Ok(device
                .inner()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries,
                }))
        })
        .map_err(|error| match error {
            HephaestusError::DispatchFailed { message } => HephaestusError::DispatchFailed {
                message: message
                    .strip_prefix(&format!("{label}: "))
                    .map_or(message.clone(), |rest| {
                        format!("{label} bind-group creation failed: {rest}")
                    }),
            },
            other => other,
        })
}

pub(crate) fn checked_submit(
    device: &WgpuDevice,
    label: &'static str,
    encoder: wgpu::CommandEncoder,
) -> Result<()> {
    checked_submit_indexed(device, label, encoder).map(|_| ())
}

/// Submit `encoder` under scoped error detection, returning the submission's
/// queue index so callers can wait on exactly this submission instead of
/// draining the whole queue.
pub(crate) fn checked_submit_indexed(
    device: &WgpuDevice,
    label: &'static str,
    encoder: wgpu::CommandEncoder,
) -> Result<wgpu::SubmissionIndex> {
    device.flush_batch()?;
    device
        .scoped_operation(label, || Ok(device.queue().submit(Some(encoder.finish()))))
        .map_err(|error| match error {
            // Keep the existing command-submission error class for OOM.
            HephaestusError::AllocationFailed { message } => {
                HephaestusError::DispatchFailed { message }
            }
            error => error,
        })
}
