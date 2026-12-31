//! Shared alias validation, `f64` capability gate, and single-pass dispatch
//! encoding for elementwise operations.

use hephaestus_core::{DialectScalar, HephaestusError, Result, UnaryExpr, Wgsl};

use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use crate::infrastructure::pool::PooledBuffer;

pub(super) fn reject_output_alias<T, U>(
    input_label: &'static str,
    input: &WgpuBuffer<T>,
    out: &WgpuBuffer<U>,
) -> Result<()> {
    if input.aliases(out) {
        return Err(HephaestusError::DispatchFailed {
            message: format!("output buffer must not alias {input_label} input"),
        });
    }
    Ok(())
}

/// Reject a unary dispatch whose WGSL template cannot target `f64` buffers.
///
/// Templates reporting [`UnaryExpr::SUPPORTS_F64`] `false` spell `select`
/// with literal-only arms, which concretize to `f32` and fail shader
/// validation against `array<f64>` outputs. Failing here keeps the error a
/// typed unsupported-operation rejection instead of a driver compile
/// failure. Every unary shader-build path (contiguous, strided, seam
/// prepare) calls this before emitting WGSL.
pub(crate) fn reject_unsupported_unary<Op, T>() -> Result<()>
where
    Op: UnaryExpr<Wgsl>,
    T: DialectScalar<Wgsl>,
{
    if !Op::SUPPORTS_F64 && core::any::TypeId::of::<T>() == core::any::TypeId::of::<f64>() {
        return Err(HephaestusError::Unsupported {
            message: format!(
                "{} does not support f64 in WGSL: literal-only `select` arms concretize f32",
                core::any::type_name::<Op>()
            ),
        });
    }
    Ok(())
}

/// Encode a single-pass elementwise compute dispatch.
///
/// This is the SSOT for the encode-bind-dispatch pattern shared by
/// [`super::binary_elementwise_into`], [`super::unary_elementwise_into`], and
/// [`super::scalar_elementwise_into`]. Callers build their `entries` slice on the
/// stack (max 3 entries) and pass the already-computed workgroup count.
///
/// # Errors
///
/// Returns `DispatchFailed` if the workgroup count computation overflows
/// `u32`.
pub(crate) fn encode_elementwise(
    device: &WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    label: &'static str,
    entries: &[wgpu::BindGroupEntry<'_>],
    uniforms: impl IntoIterator<Item = PooledBuffer>,
    groups: u32,
) -> Result<()> {
    let groups = crate::application::pipeline::validate_workgroups_1d(device, groups, label)?;
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &pipeline.get_bind_group_layout(0),
            entries,
        });

    device.submit_pass_or_batch(label, uniforms, |pass| {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    })
}
