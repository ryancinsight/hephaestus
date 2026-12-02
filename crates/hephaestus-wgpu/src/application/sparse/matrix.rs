//! GPU-resident CSR matrix type and CPU/GPU transfer constructors.

use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use eunomia::Pod;
use hephaestus_core::{ComputeDevice, DeviceBuffer, DialectScalar, HephaestusError, Result, Wgsl};

/// Compressed Sparse Row matrix on the GPU: stores only the non-zero elements
/// in device-resident buffers.
#[derive(Debug, Clone)]
pub struct GpuCsrMatrix<T> {
    values: WgpuBuffer<T>,
    indices: WgpuBuffer<u32>,
    col_indices_len: usize,
    nrows: usize,
    ncols: usize,
}

impl<T: DialectScalar<Wgsl> + Pod + leto_ops::Scalar> GpuCsrMatrix<T> {
    /// Upload a CPU-side Leto `CsrMatrix` to the GPU.
    ///
    /// # Errors
    ///
    /// Returns an index-width, staging allocation, or transfer failure.
    pub fn from_cpu(device: &WgpuDevice, cpu_matrix: &leto_ops::CsrMatrix<T>) -> Result<Self> {
        let (values, col_indices, row_ptr) = cpu_matrix.as_parts();
        let (nrows, ncols) = cpu_matrix.shape();
        Self::from_parts(device, values, col_indices, row_ptr, nrows, ncols)
    }

    /// Upload canonical CSR parts to the GPU.
    ///
    /// The structural contract is the caller's: this narrows indices to the
    /// native width and transfers. `from_cpu` satisfies it by construction,
    /// and the [`hephaestus_core::SparseOperatorOps`] seam validates raw parts
    /// before calling here.
    ///
    /// # Errors
    ///
    /// Returns an index-width, staging allocation, or transfer failure.
    pub fn from_parts(
        device: &WgpuDevice,
        values: &[T],
        col_indices: &[usize],
        row_ptr: &[usize],
        nrows: usize,
        ncols: usize,
    ) -> Result<Self> {
        let indices = pack_indices(col_indices, row_ptr)?;
        let values_buf = device.upload(values)?;
        let indices_buf = device.upload(&indices)?;

        Ok(Self {
            values: values_buf,
            indices: indices_buf,
            col_indices_len: col_indices.len(),
            nrows,
            ncols,
        })
    }

    /// Download the GPU-resident sparse matrix back to a CPU Leto `CsrMatrix`.
    pub fn to_cpu(&self, device: &WgpuDevice) -> Result<leto_ops::CsrMatrix<T>> {
        let mut values = vec![T::ZERO; self.values.len()];
        device.download(&self.values, &mut values)?;

        let mut indices = vec![0u32; self.indices.len()];
        device.download(&self.indices, &mut indices)?;

        let (col_u32, row_u32) = indices.split_at(self.col_indices_len);
        let col_indices = col_u32
            .iter()
            .map(|&j| {
                usize::try_from(j).map_err(|_| HephaestusError::DispatchFailed {
                    message: format!("device column index {j} exceeds the host usize range"),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let row_ptr = row_u32
            .iter()
            .map(|&r| {
                usize::try_from(r).map_err(|_| HephaestusError::DispatchFailed {
                    message: format!("device row pointer {r} exceeds the host usize range"),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        leto_ops::CsrMatrix::from_parts(values, col_indices, row_ptr, self.nrows, self.ncols)
            .map_err(|e| hephaestus_core::HephaestusError::AllocationFailed {
                message: format!("Failed to reconstruct CPU CsrMatrix: {e}"),
            })
    }
}

fn pack_indices(col_indices: &[usize], row_ptr: &[usize]) -> Result<Vec<u32>> {
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(col_indices.len() + row_ptr.len())
        .map_err(|error| HephaestusError::AllocationFailed {
            message: format!("CSR index staging allocation failed: {error}"),
        })?;
    for (part, kind) in [(col_indices, "column index"), (row_ptr, "row pointer")] {
        for &index in part {
            indices.push(
                u32::try_from(index).map_err(|_| HephaestusError::DispatchFailed {
                    message: format!("CSR {kind} {index} exceeds u32 range"),
                })?,
            );
        }
    }
    Ok(indices)
}

impl<T> GpuCsrMatrix<T> {
    /// `(nrows, ncols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Number of stored non-zero entries.
    #[must_use]
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Access the underlying values buffer.
    #[must_use]
    #[inline]
    pub fn values(&self) -> &WgpuBuffer<T> {
        &self.values
    }

    pub(crate) fn indices(&self) -> &WgpuBuffer<u32> {
        &self.indices
    }

    pub(crate) fn row_ptr_offset(&self) -> usize {
        self.col_indices_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_indices_pack_columns_then_row_offsets() {
        let indices = pack_indices(&[2, 1, 3], &[0, 1, 1, 3]).expect("valid CSR indices");
        assert_eq!(indices, [2, 1, 3, 0, 1, 1, 3]);
        let empty = pack_indices(&[], &[0, 0]).expect("empty CSR row");
        assert_eq!(empty, [0, 0]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sparse_indices_reject_unrepresentable_columns_and_offsets() {
        for (columns, offsets, kind) in [
            ([1_usize << 32], [0, 1], "column index"),
            ([0], [0, 1_usize << 32], "row pointer"),
        ] {
            assert!(matches!(pack_indices(&columns, &offsets),
                Err(HephaestusError::DispatchFailed { message })
                    if message == format!("CSR {kind} 4294967296 exceeds u32 range")
            ));
        }
    }
}
