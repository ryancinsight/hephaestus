//! Packed matrix-layout metadata and kernel-cache keys.

use core::marker::PhantomData;
use eunomia::{Pod, Zeroable};

/// Packed layout metadata matching the WGSL `MatrixLayout` uniform.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuMatrixLayout {
    pub(crate) shape: [u32; 2],
    pub(crate) strides: [i32; 2],
    pub(crate) offset: u32,
    pub(crate) _pad: [u32; 3], // pad to 32 bytes (multiple of 16)
}

/// Packed layout metadata matching the WGSL `BatchedMatrixLayout` uniform.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuBatchedMatrixLayout {
    pub(crate) shape: [u32; 2],
    pub(crate) strides: [i32; 2],
    pub(crate) offset: u32,
    pub(crate) batch_stride: i32,
    pub(crate) _pad: [u32; 2], // pad to 32 bytes (multiple of 16)
}

const _: () = assert!(core::mem::size_of::<GpuMatrixLayout>() == 32);
const _: () = assert!(core::mem::size_of::<GpuBatchedMatrixLayout>() == 32);

/// Packed trio of matrix layouts matching the WGSL `MatrixLayouts` uniform.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuMatrixLayouts {
    pub(crate) a: GpuMatrixLayout,
    pub(crate) b: GpuMatrixLayout,
    pub(crate) c: GpuMatrixLayout,
}

const _: () = assert!(core::mem::size_of::<GpuMatrixLayouts>() == 96);

/// Packed trio of batched matrix layouts matching the WGSL `BatchedMatrixLayouts` uniform.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuBatchedMatrixLayouts {
    pub(crate) a: GpuBatchedMatrixLayout,
    pub(crate) b: GpuBatchedMatrixLayout,
    pub(crate) c: GpuBatchedMatrixLayout,
}

const _: () = assert!(core::mem::size_of::<GpuBatchedMatrixLayouts>() == 96);

pub(crate) struct MatmulKernel<T>(PhantomData<T>);

pub(crate) struct TiledMatmul64Kernel<T>(PhantomData<T>);

pub(crate) struct TiledMatmul32Kernel<T>(PhantomData<T>);

pub(crate) struct BatchedMatmulKernel<T>(PhantomData<T>);

pub(crate) struct TiledBatchedMatmul64Kernel<T>(PhantomData<T>);

pub(crate) struct TiledBatchedMatmul32Kernel<T>(PhantomData<T>);

pub(crate) struct GemvTransposedVec8Kernel<T>(PhantomData<T>);

pub(crate) struct GemvTransposedVec4Kernel<T>(PhantomData<T>);

pub(crate) struct GemvTransposedScalarKernel<T>(PhantomData<T>);

pub(crate) struct GemvRowMajorKernel<T>(PhantomData<T>);

pub(crate) struct KronKernel<T>(PhantomData<T>);

pub(crate) struct IdentityKernel<T>(PhantomData<T>);
