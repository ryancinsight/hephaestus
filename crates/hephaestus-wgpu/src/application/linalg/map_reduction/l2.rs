//! L2/Frobenius norm: the fused `Σ x²` map-reduction finished by a square root.

use hephaestus_core::{BlockWidth, ComputeDevice, Result};

use super::{DotOp, L2NormScalar, PreparedMapReduction, prepare_map_reduction};
use crate::application::elementwise::SqrtOp;
use crate::application::elementwise::unary::unary_pipeline;
use crate::application::pipeline::encode_compute_pass;
use crate::application::prepared::{checked_bind_group, checked_submit, validate_buffer_owner};
use crate::application::strided::StridedOperand;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

/// Prepared L2/Frobenius norm over a fixed input and output allocation.
pub struct PreparedL2Norm<T> {
    mapped: PreparedMapReduction<T>,
    finish: Option<FinishNorm<T>>,
}

struct FinishNorm<T> {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    output: WgpuBuffer<T>,
}

impl<T> PreparedL2Norm<T> {
    /// Dispatch the fused map, reduction tree, and square root in one command buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if command encoding or submission fails.
    pub fn dispatch(&self, device: &WgpuDevice) -> Result<()> {
        if self.finish.is_none() && self.mapped.pass.is_some() {
            return self.mapped.dispatch(device, "hephaestus-prepared-l2-norm");
        }
        validate_buffer_owner(self.output(), device, "L2 norm")?;
        let mut encoder = device
            .inner()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("hephaestus-prepared-l2-norm"),
            });
        if let Some(finish) = &self.finish {
            self.mapped.encode(&mut encoder)?;
            encode_compute_pass(
                &mut encoder,
                &finish.pipeline,
                &finish.bind_group,
                1,
                "hephaestus-prepared-l2-norm-sqrt",
            );
        } else {
            // Reset the output on every empty dispatch, including after a
            // caller writes to the retained buffer between dispatches.
            encoder.clear_buffer(self.output().raw(), 0, None);
        }
        checked_submit(device, "hephaestus-prepared-l2-norm", encoder)
    }

    /// Return the stable scalar output buffer.
    #[must_use]
    pub fn output(&self) -> &WgpuBuffer<T> {
        self.finish
            .as_ref()
            .map_or_else(|| self.mapped.output(), |finish| &finish.output)
    }
}

/// Prepare `sqrt(Σ x²)` over a fixed device buffer.
///
/// # Errors
///
/// Returns an error when the view layout is invalid for its buffer or the
/// required GPU resources cannot be allocated.
pub fn prepare_norm_l2<T, const N: usize>(
    device: &WgpuDevice,
    view: StridedOperand<'_, T, N>,
) -> Result<PreparedL2Norm<T>>
where
    T: L2NormScalar,
{
    let mapped = prepare_map_reduction::<DotOp, T, N>(device, view, view, true)?;
    if mapped.reduction.is_none() {
        return Ok(PreparedL2Norm {
            mapped,
            finish: None,
        });
    }
    let output = device.alloc_uninitialized::<T>(1)?;
    let pipeline = unary_pipeline::<SqrtOp, T>(device, BlockWidth::DEFAULT);
    let bind_group = checked_bind_group(
        device,
        &pipeline,
        "hephaestus-prepared-l2-norm-sqrt",
        &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: mapped.output().buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.buffer.as_entire_binding(),
            },
        ],
    )?;
    Ok(PreparedL2Norm {
        mapped,
        finish: Some(FinishNorm {
            pipeline,
            bind_group,
            output,
        }),
    })
}

/// Compute the L2 / Frobenius norm `sqrt(Σ x²)` on the GPU.
pub fn norm_l2<T, const N: usize>(
    device: &WgpuDevice,
    view: StridedOperand<'_, T, N>,
) -> Result<WgpuBuffer<T>>
where
    T: L2NormScalar,
{
    let prepared = prepare_norm_l2(device, view)?;
    if prepared.mapped.pass.is_some() {
        prepared.dispatch(device)?;
    }
    Ok(match prepared.finish {
        Some(finish) => finish.output,
        None => prepared.mapped.into_output(),
    })
}
