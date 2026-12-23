use hephaestus_core::Result;

use crate::application::pipeline::encode_compute_pass_2d;
use crate::application::prepared::validate_device_owner;
use crate::infrastructure::device::WgpuDevice;

use super::types::PreparedElementwise;

impl PreparedElementwise {
    /// Encode work after the caller has validated the prepared device owner.
    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder, label: &'static str) {
        if let (Some(pipeline), Some(bind_group)) = (&self.pipeline, &self.bind_group) {
            encode_compute_pass_2d(
                encoder,
                pipeline,
                bind_group,
                self.groups_x,
                self.groups_y,
                label,
            );
        }
    }
}

pub(crate) fn dispatch_prepared(
    device: &WgpuDevice,
    prepared: &PreparedElementwise,
    label: &'static str,
) -> Result<()> {
    validate_device_owner(&prepared.owner, device, "elementwise operation")?;
    let (Some(pipeline), Some(bind_group)) = (&prepared.pipeline, &prepared.bind_group) else {
        return Ok(());
    };

    device.submit_pass_or_batch_shared(label, prepared.retained_uniforms(), |pass| {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(prepared.groups_x, prepared.groups_y, 1);
    })
}
