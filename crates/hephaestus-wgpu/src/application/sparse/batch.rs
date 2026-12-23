//! Batched dispatch for prepared sparse WGPU operations.

use super::{PreparedSpmm, PreparedSpmv};
use eunomia::Pod;
use hephaestus_core::{DialectScalar, HephaestusError, Result, Wgsl};
use std::borrow::Borrow;

/// A prepared sparse operation that can be recorded into a shared command
/// encoder.
///
/// The scalar type remains monomorphized; the closed operation set uses enum
/// dispatch instead of a vtable on the repeated-dispatch path.
pub enum PreparedSparseDispatch<'a, T> {
    /// Prepared CSR matrix-vector product.
    Spmv(&'a PreparedSpmv<T>),
    /// Prepared CSR matrix-matrix product.
    Spmm(&'a PreparedSpmm<T>),
}

impl<T> PreparedSparseDispatch<'_, T> {
    fn device(&self) -> &crate::infrastructure::device::WgpuDevice {
        match self {
            Self::Spmv(op) => op.device(),
            Self::Spmm(op) => op.device(),
        }
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        match self {
            Self::Spmv(op) => op.encode(encoder),
            Self::Spmm(op) => op.encode(encoder),
        }
    }
}

/// Submit multiple prepared sparse operations through one command buffer.
///
/// This amortizes WGPU queue submission overhead for repeated tiny sparse
/// products while preserving each operation's prepared bind group and metadata.
///
/// # Errors
///
/// Returns [`HephaestusError::DispatchFailed`] when the batch contains prepared
/// operations from different WGPU devices.
pub fn submit_prepared_sparse_batch<T: DialectScalar<Wgsl> + Pod>(
    operations: &[PreparedSparseDispatch<'_, T>],
) -> Result<()> {
    submit_prepared_sparse_batch_iter(operations.iter())
}

/// Submit a prepared batch from a replayable iterator without staging it.
///
/// Used by backend adapters that translate borrowed operation descriptors.
/// The iterator and its clone must yield the same prepared operations.
///
/// # Errors
///
/// Returns a dispatch error when the operations belong to different devices.
#[doc(hidden)]
pub fn submit_prepared_sparse_batch_iter<'op, T: DialectScalar<Wgsl> + Pod>(
    mut operations: impl Iterator<Item = impl Borrow<PreparedSparseDispatch<'op, T>>> + Clone,
) -> Result<()> {
    let Some(first) = operations.next() else {
        return Ok(());
    };

    let first = first.borrow();
    let device = first.device();
    // Validate the complete batch before recording any operation.
    if operations
        .clone()
        .any(|op| !std::ptr::eq(op.borrow().device().inner(), device.inner()))
    {
        return Err(HephaestusError::DispatchFailed {
            message: "prepared sparse batch contains operations from different WGPU devices"
                .to_string(),
        });
    }

    let mut encoder = device
        .inner()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hephaestus-sparse-batch"),
        });
    first.encode(&mut encoder);
    for operation in operations {
        operation.borrow().encode(&mut encoder);
    }
    device.flush_batch()?;
    device.queue().submit(Some(encoder.finish()));
    Ok(())
}
