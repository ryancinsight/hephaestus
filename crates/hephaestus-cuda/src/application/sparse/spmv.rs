//! GPU-resident sparse matrix–vector product `y = A · x` on CUDA CSR buffers.

use super::GpuCsrMatrix;
use crate::application::pipeline::{
    LaunchConfig, PipelineKey, cached_kernel, grid_size, launch_kernel,
};
use crate::infrastructure::buffer::CudaBuffer;
use crate::infrastructure::device::CudaDevice;
use core::marker::PhantomData;
use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, ComputeDevice, CudaC, DeviceBuffer, DialectScalar, HephaestusError, Result,
};

pub(crate) struct SparseSpmvKernel<T>(pub(crate) PhantomData<T>);

pub(crate) fn spmv_shader_source<T: DialectScalar<CudaC>>() -> String {
    format!(
        r#"{prelude}
extern "C" __global__ void spmv_kernel(
    const {ty}* values,
    const unsigned int* col_indices,
    const unsigned int* row_ptr,
    const {ty}* x,
    {ty}* y,
    unsigned int nrows
) {{
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nrows) {{
        return;
    }}

    unsigned int begin = row_ptr[row];
    unsigned int end = row_ptr[row + 1u];
    {ty} acc = 0;
    for (unsigned int idx = begin; idx < end; idx++) {{
        acc += values[idx] * x[col_indices[idx]];
    }}
    y[row] = acc;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN
    )
}

/// Compute `y = A · x` into a pre-allocated output buffer `y` (length `nrows`).
pub fn spmv_into<T: DialectScalar<CudaC> + leto_ops::Scalar + Pod>(
    device: &CudaDevice,
    a: &GpuCsrMatrix<T>,
    x: &CudaBuffer<T>,
    y: &mut CudaBuffer<T>,
) -> Result<()> {
    let (nrows, ncols) = a.shape();
    if x.len() != ncols {
        return Err(HephaestusError::LengthMismatch {
            host_len: ncols,
            device_len: x.len(),
        });
    }
    if y.len() != nrows {
        return Err(HephaestusError::LengthMismatch {
            host_len: nrows,
            device_len: y.len(),
        });
    }
    if !a.values().belongs_to(device)
        || !a.col_indices().belongs_to(device)
        || !a.row_ptr().belongs_to(device)
        || !x.belongs_to(device)
        || !y.belongs_to(device)
    {
        return Err(HephaestusError::DispatchFailed {
            message: "SpMV operand or output buffer belongs to a different CUDA device".to_string(),
        });
    }
    if nrows == 0 {
        return Ok(());
    }

    let width = BlockWidth::DEFAULT;
    let grid = grid_size(nrows, width)?;
    let mut nrows_val = u32::try_from(nrows).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("SpMV row count {nrows} exceeds u32 range"),
    })?;

    let key = PipelineKey::Spmv {
        marker: std::any::TypeId::of::<SparseSpmvKernel<T>>(),
        scalar: std::any::TypeId::of::<T>(),
    };

    let kernel = cached_kernel(device, key, "spmv_kernel", || spmv_shader_source::<T>())?;

    let mut values_ptr = a.values().raw();
    let mut col_indices_ptr = a.col_indices().raw();
    let mut row_ptr_ptr = a.row_ptr().raw();
    let mut x_ptr = x.raw();
    let mut y_ptr = y.raw();

    // Argument list mirrors `spmv_kernel(const T*, const unsigned int*,
    // const unsigned int*, const T*, T*, unsigned int)`.
    let mut args: [*mut std::ffi::c_void; 6] = [
        &mut values_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut col_indices_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut row_ptr_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut x_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut y_ptr as *mut u64 as *mut std::ffi::c_void,
        &mut nrows_val as *mut u32 as *mut std::ffi::c_void,
    ];

    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid, width),
        &mut args,
    )
}

/// Compute `y = A · x`, allocating the result buffer.
pub fn spmv<T: DialectScalar<CudaC> + leto_ops::Scalar + Pod>(
    device: &CudaDevice,
    a: &GpuCsrMatrix<T>,
    x: &CudaBuffer<T>,
) -> Result<CudaBuffer<T>> {
    let (nrows, _) = a.shape();
    let mut y = device.alloc_uninitialized::<T>(nrows)?;
    spmv_into(device, a, x, &mut y)?;
    Ok(y)
}
