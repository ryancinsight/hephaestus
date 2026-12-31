//! Monomorphized compute dispatch over the wgpu device.

pub(crate) mod bindings;
/// Dense matrix decompositions (Cholesky, LU, QR).
#[cfg(feature = "decomposition")]
pub mod decomposition;
/// Elementwise binary kernels.
pub mod elementwise;
#[cfg(test)]
mod index_arithmetic;
/// Linear algebra compute operations.
pub mod linalg;
pub(crate) mod pipeline;

/// Provider-owned three-dimensional acoustic FDTD kernels.
pub mod fdtd;
/// Runtime-rank expression fusion.
pub mod fusion;
/// Provider-owned finite-difference stencil operators.
pub mod stencil;

/// Closed-loop adaptive `hephaestus-ir` kernel synthesis and execution.
pub mod adaptive_ir;
/// Device-neutral rank-2 adaptive pooling (average / maximum) seam.
pub mod adaptive_pooling_seam;
/// Device-neutral rank-2 argmax/argmin seam implementation.
pub mod arg_reduce_seam;
/// Native WGSL scaled dot-product attention.
pub mod attention;
/// Device-neutral axis-reduction seam implementation.
pub mod axis_reduction_seam;
/// Per-builtin driver capability canary for WGSL.
pub mod canary;
/// Device-neutral n-D concatenation seam implementation.
pub mod cat_seam;
/// Native WGSL regular and transposed convolution.
pub mod convolution;
/// Device-neutral batched cross-product seam implementation.
pub mod cross_product_seam;
/// Device-neutral decomposition seam implementation.
#[cfg(feature = "decomposition")]
pub mod decomposition_seam;
/// Device-neutral dense product seam implementation.
pub mod dense_product_seam;
/// Device-neutral inner-product seam implementation.
pub mod dot_seam;
/// Device-neutral elementwise seam implementation.
pub mod elementwise_seam;
/// Device-neutral embedding-table gather seam implementation.
pub mod embedding_seam;
/// Head-masked SparseMoH Flash-Decoding seam helpers.
pub(crate) mod flash_decode_moh_seam;
/// Device-neutral fused Split-K Flash-Decoding seam implementation.
pub mod flash_decode_seam;
/// Device-neutral full-reduction seam implementation.
pub mod full_reduction_seam;
/// Device-neutral n-D gather seam implementation.
pub mod gather_seam;
/// Device-neutral n-D scatter-assignment seam implementation.
pub mod index_put_seam;
/// Device-neutral n-D index-selection seam implementation.
pub mod index_select_seam;
/// Device-neutral rank-2 axis resampling (nearest / linear) seam.
pub mod interpolation_seam;
/// Zero-copy `hephaestus-ir` compute pipeline compilation and dispatch.
pub mod ir_dispatch;
/// Device-neutral fused linear-attention seam implementation.
pub mod linear_attn_seam;
pub mod llm_seam;
/// Native WGSL mean cross-entropy.
pub mod loss;
/// Device-neutral n-D masked-fill seam.
pub mod masked_fill_seam;
/// Indexed quantized sparse MoE and head-masked quantized matmul seam helpers.
pub(crate) mod moe_quant_seam;
/// Device-neutral nonzero-coordinate seam implementation.
pub mod nonzero_seam;
/// Device-neutral n-D padding seam.
pub mod pad_seam;
/// Runtime-parameter unary elementwise dispatch.
pub mod parameterized_elementwise;
pub(crate) mod prepared;
/// Device-neutral affine 4-bit group-64 quantized matmul seam implementation.
pub mod q4_seam;
/// Device-neutral fused GPU Quest block-selection seam helpers.
pub(crate) mod quest_select_seam;
/// Seeded host-delegated PRNG initializers.
pub mod random;
/// Device-neutral seeded random initialization seam.
#[cfg(any(feature = "decomposition", feature = "sparse"))]
pub mod random_seam;
/// Reduction compute operations.
pub mod reduction;
/// Device-neutral rank-2 axis roll (circular shift) seam.
pub mod roll_seam;
/// Prefix and suffix scan compute operations.
pub mod scan;
/// Device-neutral prefix/scan seam implementation.
pub mod scan_seam;
/// Device-neutral n-D scatter-add seam implementation.
pub mod scatter_seam;
/// Zero-copy, workspace-reusing WGSL shader validation and cross-target lowering SSOT.
pub mod shader_validation;
/// Device-neutral stable-sort seam implementation.
pub mod sort_seam;
#[cfg(feature = "sparse")]
/// GPU Compressed Sparse Row (CSR) sparse matrix operations.
pub mod sparse;
/// Device-neutral zero-D2H SparseMoL halting, SparseMoD token routing, and indirect row-indexed decode seam.
pub mod sparse_depth_loop_seam;
/// Device-neutral bottleneck-MLP sparse router and MoH head-weight seam.
pub mod sparse_router_mlp_seam;
/// Device-neutral fused GPU sparse router and MoH head-weight seam implementation.
pub mod sparse_router_seam;
/// Device-neutral n-D splitting seam implementation.
pub mod split_seam;
/// Device-neutral n-D stacking seam implementation.
pub mod stack_seam;
/// Provider-owned stateful parameter updates.
pub mod stateful_update;
/// Generic WGSL storage-kernel dispatch.
pub mod storage_kernel;
/// Backend-neutral command stream implementation for authored WGSL kernels.
pub mod stream;
/// Strided-layout-aware dispatch over leto layout metadata.
pub mod strided;
/// Device-neutral n-D tiling seam implementation.
pub mod tile_seam;
/// Device-neutral rank-2 top-k selection seam implementation.
pub mod topk_seam;
/// Device-neutral rank-2 triangular masking (tril / triu) seam.
pub mod triangular_seam;
/// Volume ray-integral kernels (CT/dose ray-trace primitive).
/// Dense vector-operation seam implementation.
pub mod vector;
pub mod volume;
/// Device-neutral n-D conditional-selection seam implementation.
pub mod where_seam;
/// Native WGSL pooling and sliding-window operations.
pub mod window;
