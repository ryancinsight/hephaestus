# hephaestus-rocm

Native AMD ROCm/HIP device substrate for the Atlas accelerator stack. It
implements the shared `hephaestus_core::ComputeDevice` seam over a dynamically
loaded HIP runtime and hipRTC compiler (no build-time ROCm SDK required), so
consumers that bind generically (`<D: ComputeDevice>`) substitute ROCm for wgpu
or CUDA without source changes. Most consumers reach it through the
`hephaestus-compute` facade as `hephaestus::rocm`.

## What it provides

- Dynamically loaded HIP device acquisition (Linux and Windows), driver-backed
  limits, topology, hardware identity (`DeviceInfo` with PCI bus ID and
  discrete/integrated class), typed `RocmBuffer<T>`, transfer, and
  synchronization.
- hipRTC-compiled and module-launched kernels across the operation families:
  contiguous and rank-≤8 strided elementwise, reductions and rank-2 axis
  reductions, scans, map-reductions, Kronecker products, matrix powers, matrix
  properties, tiled and batched matrix multiplication, and CSR sparse products.
  Sparse storage owns values, column indices, and row pointers in typed device
  buffers, and multi-RHS SpMV reuses the SpMM kernel rather than duplicating it.
- Native HIP scaled dot-product attention, mean cross-entropy, and regular and
  transposed convolution with additive gradients.
- `RocmMultiStorageKernel` and `RocmCommandStream` over HIP's ordered default
  stream, implementing the shared multi-storage and grouped-kernel seams.

## Requirements and features

The `rocm` feature enables the dynamically loaded HIP runtime and hipRTC
compiler via `libloading`. Building with `--features rocm` requires no ROCm SDK
or import library at compile time; at runtime, the provider searches standard
HIP/ROCm library names and `HIP_PATH`/`ROCM_PATH` directories. On hosts without
a ROCm runtime or AMD device, `RocmDevice::try_default` returns a typed
`HephaestusError::AdapterUnavailable` error — it does not fall back to WGPU or
CPU. Without the `rocm` feature, the crate compiles as a zero-dependency stub
returning the same typed error.

`decomposition` adds the device-resident factorization surface: Cholesky,
partial/complete-pivot LU, Householder and column-pivoted QR, bidiagonalization,
SVD, UDU, Bunch–Kaufman, Hessenberg, real Schur, and symmetric and general
eigen decompositions.

## Documentation

- API reference: [docs.rs/hephaestus-rocm](https://docs.rs/hephaestus-rocm)
- Workspace overview: the
  [repository README](https://github.com/ryancinsight/hephaestus#readme)

## License

MIT OR Apache-2.0
