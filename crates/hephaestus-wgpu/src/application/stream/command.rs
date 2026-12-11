//! Command-stream recording and bound dispatch.

use crate::application::bindings::UniformBuffers;
use crate::application::prepared::{checked_submit_indexed, validate_device_owner};
use crate::infrastructure::device::PipelineCache;

use super::grouped::WgpuGroupedSequence;
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::{DispatchGrid, Result};

/// WGPU command stream for ordered kernel dispatch, copies, and fills.
pub struct WgpuCommandStream<'d> {
    pub(crate) device: &'d WgpuDevice,
    pub(crate) encoder: wgpu::CommandEncoder,
    pub(crate) uniform_buffers: UniformBuffers,
}

/// A fully bound WGPU dispatch whose immutable resources are prepared once.
///
/// The dispatch retains device provenance and can be recorded repeatedly.
#[must_use]
pub struct WgpuBoundDispatch {
    pub(crate) owner: PipelineCache,
    pub(crate) pipeline: wgpu::ComputePipeline,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) _parameters: wgpu::Buffer,
    pub(crate) grid: DispatchGrid,
}

impl WgpuBoundDispatch {
    /// Record the retained command into an already open WGPU compute pass.
    ///
    /// # Errors
    ///
    /// Rejects a sequence from a different device before recording commands.
    pub fn encode_in_sequence(&self, sequence: &mut WgpuGroupedSequence<'_>) -> Result<()> {
        validate_device_owner(&self.owner, sequence.device(), "bound dispatch")?;
        self.encode_in_pass(sequence.raw_pass_mut());
        Ok(())
    }

    pub(crate) fn encode_in_pass(&self, pass: &mut wgpu::ComputePass<'_>) {
        if self.grid.x == 0 || self.grid.y == 0 || self.grid.z == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.grid.x, self.grid.y, self.grid.z);
    }
}

impl WgpuCommandStream<'_> {
    /// Return the device that opened the command stream.
    #[must_use]
    pub const fn device(&self) -> &WgpuDevice {
        self.device
    }

    pub(crate) fn encode_bound_sequence(
        &mut self,
        label: &str,
        prepared: &[WgpuBoundDispatch],
    ) -> Result<()> {
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
        for command in prepared {
            command.encode_in_pass(&mut pass);
        }
        Ok(())
    }

    /// Submit this stream and wait at most `timeout` for device completion.
    ///
    /// A timed-out stream has already been submitted and may complete later.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceWaitTimeout`](hephaestus_core::HephaestusError::DeviceWaitTimeout)
    /// when the indexed wait expires, or
    /// [`DispatchFailed`](hephaestus_core::HephaestusError::DispatchFailed)
    /// when WGPU rejects submission. Other poll failures return
    /// [`TransferFailed`](hephaestus_core::HephaestusError::TransferFailed).
    pub fn submit_with_timeout(self, timeout: std::time::Duration) -> Result<()> {
        let device = self.device;
        let submission = self.submit_indexed()?;
        device.wait_for_queue(Some(submission), timeout, "hephaestus-command-stream")
    }

    /// Submit this stream and return the submission's queue index, so the
    /// caller can wait on exactly this submission (index-scoped poll)
    /// instead of draining the whole queue.
    pub(crate) fn submit_indexed(self) -> Result<wgpu::SubmissionIndex> {
        let submission_index =
            checked_submit_indexed(self.device, "hephaestus-command-stream", self.encoder)?;
        // Subsequent queue writes to recycled uniforms follow this submission.
        drop(self.uniform_buffers);
        Ok(submission_index)
    }
}
