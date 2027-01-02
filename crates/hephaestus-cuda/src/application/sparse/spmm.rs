//! GPU-resident sparse–dense matrix product `C = A · B` on CUDA CSR buffers.

use super::GpuCsrMatrix;
use crate::application::linalg::AsGpuMatrixOperand;
use crate::application::pipeline::{
    LaunchConfig, PipelineKey, cached_kernel, grid_size, launch_kernel,
};
use crate::infrastructure::buffer::CudaBuffer;
use crate::infrastructure::device::CudaDevice;
use core::marker::PhantomData;
use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, ComputeDevice, CudaC, DeviceBuffer, DialectScalar, HephaestusError, Result,
    map_layout_err,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpmmMeta {
    rows: u32,
    cols: u32,
    b_stride_row: i32,
    b_stride_col: i32,
    b_offset: u32,
}

pub(crate) struct SparseSpmmKernel<T>(pub(crate) PhantomData<T>);

pub(crate) fn to_u32(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("{what} {value} exceeds u32 range"),
    })
}

pub(crate) fn to_i32(value: isize, what: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("{what} {value} exceeds i32 range"),
    })
}

fn checked_spmm_output_len(nrows: usize, bcols: usize) -> Result<usize> {
    nrows
        .checked_mul(bcols)
        .ok_or_else(|| HephaestusError::DispatchFailed {
            message: format!("SpMM output length overflows usize: {nrows} * {bcols}"),
        })
}

pub(crate) fn spmm_shader_source<T: DialectScalar<CudaC>>() -> String {
    format!(
        r#"{prelude}
struct SpmmMeta {{
    unsigned int rows;
    unsigned int cols;
    int b_stride_row;
    int b_stride_col;
    unsigned int b_offset;
}};

extern "C" __global__ void spmm_kernel(
    SpmmMeta meta,
    const {ty}* values,
    const unsigned int* col_indices,
    const unsigned int* row_ptr,
    const {ty}* b,
    {ty}* c
) {{
    unsigned int flat = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int len = meta.rows * meta.cols;
    if (flat >= len) {{
        return;
    }}

    unsigned int row = flat / meta.cols;
    unsigned int col = flat - row * meta.cols;
    
    unsigned int begin = row_ptr[row];
    unsigned int end = row_ptr[row + 1u];
    {ty} acc = 0;
    for (unsigned int idx = begin; idx < end; idx++) {{
        unsigned int b_row = col_indices[idx];
        int b_offset = (int)meta.b_offset + (int)b_row * meta.b_stride_row + (int)col * meta.b_stride_col;
        acc += values[idx] * b[b_offset];
    }}
    c[flat] = acc;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN
    )
}

/// Compute `C = A · B` into a pre-allocated output buffer `c`.
pub fn spmm_into<
    'a,
    T: DialectScalar<CudaC> + leto_ops::Scalar + Pod,
    B: AsGpuMatrixOperand<'a, T>,
>(
    device: &CudaDevice,
    a: &GpuCsrMatrix<T>,
    b: &B,
    c: &mut CudaBuffer<T>,
) -> Result<()> {
    let (nrows, ncols) = a.shape();
    let b_op = b.as_operand();
    let [b_rows, bcols] = b_op.layout.shape();

    if b_rows != ncols {
        return Err(HephaestusError::LengthMismatch {
            host_len: ncols,
            device_len: b_rows,
        });
    }

    if !a.values().belongs_to(device)
        || !a.col_indices().belongs_to(device)
        || !a.row_ptr().belongs_to(device)
        || !b_op.buffer.belongs_to(device)
        || !c.belongs_to(device)
    {
        return Err(HephaestusError::DispatchFailed {
            message: "SpMM operand or output buffer belongs to a different CUDA device".to_string(),
        });
    }
    if b_op.buffer.aliases(c)
        || a.values().aliases(c)
        || a.col_indices().aliases(c)
        || a.row_ptr().aliases(c)
    {
        return Err(HephaestusError::DispatchFailed {
            message: "SpMM output buffer must not alias an input buffer".to_string(),
        });
    }

    let expected_c_len = checked_spmm_output_len(nrows, bcols)?;
    if c.len() != expected_c_len {
        return Err(HephaestusError::LengthMismatch {
            host_len: expected_c_len,
            device_len: c.len(),
        });
    }
    b_op.layout
        .validate_storage_len(b_op.buffer.len())
        .map_err(map_layout_err)?;
    if expected_c_len == 0 {
        return Ok(());
    }
    u32::try_from(expected_c_len).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("SpMM output length {expected_c_len} exceeds u32 range"),
    })?;

    let meta = SpmmMeta {
        rows: to_u32(nrows, "CSR row count")?,
        cols: to_u32(bcols, "dense rhs column count")?,
        b_stride_row: to_i32(b_op.layout.strides()[0], "dense rhs row stride")?,
        b_stride_col: to_i32(b_op.layout.strides()[1], "dense rhs column stride")?,
        b_offset: to_u32(b_op.layout.offset(), "dense rhs offset")?,
    };

    let width = BlockWidth::DEFAULT;
    let grid = grid_size(expected_c_len, width)?;

    let key = PipelineKey::Spmm {
        marker: std::any::TypeId::of::<SparseSpmmKernel<T>>(),
        scalar: std::any::TypeId::of::<T>(),
    };

    let kernel = cached_kernel(device, key, "spmm_kernel", || spmm_shader_source::<T>())?;

    let mut meta_val = meta;
    let mut values_ptr = a.values().raw();
    let mut col_indices_ptr = a.col_indices().raw();
    let mut row_ptr_ptr = a.row_ptr().raw();
    let mut b_ptr = b_op.buffer.raw();
    let mut c_ptr = c.raw();

    // Argument list mirrors `spmm_kernel(SpmmMeta, const T*, const unsigned int*,
    // const unsigned int*, const T*, T*)`.
    let mut args: [*mut std::ffi::c_void; 6] = [
        core::ptr::addr_of_mut!(meta_val)
            .cast::<SpmmMeta>()
            .cast::<std::ffi::c_void>(),
        core::ptr::addr_of_mut!(values_ptr)
            .cast::<u64>()
            .cast::<std::ffi::c_void>(),
        core::ptr::addr_of_mut!(col_indices_ptr)
            .cast::<u64>()
            .cast::<std::ffi::c_void>(),
        core::ptr::addr_of_mut!(row_ptr_ptr)
            .cast::<u64>()
            .cast::<std::ffi::c_void>(),
        core::ptr::addr_of_mut!(b_ptr)
            .cast::<u64>()
            .cast::<std::ffi::c_void>(),
        core::ptr::addr_of_mut!(c_ptr)
            .cast::<u64>()
            .cast::<std::ffi::c_void>(),
    ];

    launch_kernel(
        device,
        &kernel,
        LaunchConfig::linear(grid, width),
        &mut args,
    )
}

/// Compute multiple sparse matrix-vector products into a pre-allocated output
/// batch.
///
/// Columns of `x_batch` are independent RHS vectors, and columns of `y_batch`
/// are the corresponding `A · x_j` outputs. CUDA uses the same sparse-dense
/// kernel as [`spmm_into`] so multi-RHS SpMV amortizes launch overhead without a
/// duplicate kernel.
pub fn spmv_many_into<
    'a,
    T: DialectScalar<CudaC> + leto_ops::Scalar + Pod,
    B: AsGpuMatrixOperand<'a, T>,
>(
    device: &CudaDevice,
    a: &GpuCsrMatrix<T>,
    x_batch: &B,
    y_batch: &mut CudaBuffer<T>,
) -> Result<()> {
    spmm_into(device, a, x_batch, y_batch)
}

/// Compute `C = A · B`, allocating the result buffer.
pub fn spmm<'a, T: DialectScalar<CudaC> + leto_ops::Scalar + Pod, B: AsGpuMatrixOperand<'a, T>>(
    device: &CudaDevice,
    a: &GpuCsrMatrix<T>,
    b: &B,
) -> Result<CudaBuffer<T>> {
    let (nrows, _) = a.shape();
    let b_op = b.as_operand();
    let [_, bcols] = b_op.layout.shape();

    let output_len = checked_spmm_output_len(nrows, bcols)?;
    let mut c = device.alloc_uninitialized::<T>(output_len)?;
    spmm_into(device, a, b, &mut c)?;
    Ok(c)
}

/// Compute multiple sparse matrix-vector products, allocating the output batch.
pub fn spmv_many<
    'a,
    T: DialectScalar<CudaC> + leto_ops::Scalar + Pod,
    B: AsGpuMatrixOperand<'a, T>,
>(
    device: &CudaDevice,
    a: &GpuCsrMatrix<T>,
    x_batch: &B,
) -> Result<CudaBuffer<T>> {
    spmm(device, a, x_batch)
}

#[cfg(test)]
mod tests {
    use super::{checked_spmm_output_len, spmm_shader_source};
    use hephaestus_core::HephaestusError;

    #[test]
    fn f16_spmm_and_spmv_emit_cuda_fp16_prelude() {
        let prelude =
            <eunomia::F16 as hephaestus_core::DialectScalar<hephaestus_core::CudaC>>::PRELUDE;
        assert!(spmm_shader_source::<eunomia::F16>().starts_with(prelude));
        assert!(super::super::spmv::spmv_shader_source::<eunomia::F16>().starts_with(prelude));
    }

    #[test]
    fn spmm_output_len_overflow_returns_dispatch_failed() {
        assert_eq!(checked_spmm_output_len(3, 4).expect("valid"), 12);
        assert!(matches!(
            checked_spmm_output_len(usize::MAX, 2),
            Err(HephaestusError::DispatchFailed { .. })
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn spmm_into_rejects_aliased_outputs() {
        use super::super::seam::CudaSparseOps;
        use super::spmm_into;
        use crate::application::strided::StridedOperand;
        use crate::infrastructure::buffer::CudaBuffer;
        use core::mem::ManuallyDrop;
        use hephaestus_core::{ComputeDevice, DeviceBuffer, SparseOperatorOps};
        use std::sync::Arc;

        let Ok(device) = crate::CudaDevice::try_default() else {
            return;
        };
        let matrix = CudaSparseOps
            .upload_csr(&device, &[1.0_f32], &[0], &[0, 1], 1, 1)
            .expect("upload csr");
        let b = device.upload(&[2.0_f32]).expect("upload b");
        let layout = leto::Layout::c_contiguous([1, 1]).expect("layout");
        let b_op = StridedOperand {
            buffer: &b,
            layout: &layout,
        };
        for (ptr, len, tier, ctx) in [
            (b.raw(), b.len(), b.tier(), b.owner_context()),
            (
                matrix.values().raw(),
                matrix.values().len(),
                matrix.values().tier(),
                matrix.values().owner_context(),
            ),
            (
                matrix.col_indices().raw(),
                matrix.col_indices().len(),
                matrix.col_indices().tier(),
                matrix.col_indices().owner_context(),
            ),
            (
                matrix.row_ptr().raw(),
                matrix.row_ptr().len(),
                matrix.row_ptr().tier(),
                matrix.row_ptr().owner_context(),
            ),
        ] {
            let mut aliased = ManuallyDrop::new(CudaBuffer::new(
                ptr,
                1.min(len),
                tier,
                Arc::clone(ctx.expect("buffer context")),
            ));
            assert!(matches!(
                spmm_into(&device, &matrix, &b_op, &mut aliased),
                Err(HephaestusError::DispatchFailed { .. })
            ));
        }
    }
}
