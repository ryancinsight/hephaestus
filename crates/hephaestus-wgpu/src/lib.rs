#![deny(missing_docs)]
//! # hephaestus-wgpu
//!
//! The portable wgpu backend of the Atlas accelerator substrate (atlas ADR
//! 0001). Implements the `hephaestus-core` [`ComputeDevice`] seam over a
//! wgpu device/queue pair: adapter acquisition, typed device buffers,
//! monomorphized compute kernels, runtime-rank fusion, and retained dispatch.
//!
//! The crate re-exports the exact [`wgpu`] crate version it builds against so
//! downstream migration code can author provider-owned WGPU bindings without
//! adding a second direct `wgpu` dependency.
//!
//! [`ComputeDevice`]: hephaestus_core::ComputeDevice

/// Provider compute operations and prepared command streams.
pub mod application;
/// wgpu device, queue, and buffer infrastructure.
pub mod infrastructure;

#[cfg(test)]
mod test_support;

pub use application::adaptive_pooling_seam::WgpuAdaptivePoolingOps;
pub use application::arg_reduce_seam::WgpuArgReduceOps;
pub use application::attention::WgpuAttentionOps;
pub use application::axis_reduction_seam::WgpuAxisReductionOps;
pub use application::canary::{
    BuiltinVerdict, CanaryWidth, MathBuiltin, PrecisionGrade, PrecisionReport, builtin_verdict,
    probe_exp_routine, probe_precision, require_builtin, require_expr_safe, scan_builtins,
    width_of,
};
pub use application::cat_seam::{WgpuCatOps, cat_into};
pub use application::convolution::WgpuConvolutionOps;
pub use application::cross_product_seam::WgpuCrossProductOps;
#[cfg(feature = "decomposition")]
pub use application::decomposition_seam::WgpuDecompositionOps;
pub use application::dense_product_seam::WgpuDenseProductOps;
pub use application::dot_seam::WgpuDotOps;
pub use application::elementwise::{
    AbsOp, AcosOp, AcoshOp, AddOp, AsinOp, AsinhOp, AtanOp, AtanhOp, CeilOp, CosOp, CoshOp, DivOp,
    EluGradOp, EluOp, EqOp, ErfOp, ErfcOp, Exp2Op, ExpNegOp, ExpOp, Expm1Op, FloorOp, GeOp,
    GeluGradOp, GeluOp, GeluTanhGradOp, GeluTanhOp, GtOp, HardsigmoidGradOp, HardsigmoidOp,
    HardswishGradOp, HardswishOp, IdentityOp, J0Op, J1Op, K0Op, LeOp, LgammaOp, LnOp, Log1pOp,
    Log2Op, Log10Op, LtOp, MishGradOp, MishOp, MulOp, NeOp, NegOp, PowOp, RecipOp, ReluGradOp,
    ReluOp, RoundOp, SigmoidGradOp, SigmoidOp, SignOp, SiluGradOp, SiluOp, SinOp, SincOp, SinhOp,
    SoftplusGradOp, SoftplusOp, SoftsignGradOp, SoftsignOp, SqrtOp, SubOp, TanOp, TanhGradOp,
    TanhOp, TruncOp, binary_elementwise, binary_elementwise_into, binary_elementwise_typed,
    binary_elementwise_typed_into, scalar_elementwise, scalar_elementwise_into, unary_elementwise,
    unary_elementwise_into,
};
pub use application::elementwise_seam::{PreparedElementwise, WgpuElementwiseOps};
pub use application::embedding_seam::WgpuEmbeddingOps;
pub use application::fdtd::{Fdtd3dKernel, WgpuFdtd3dOps};
pub use application::flash_decode_seam::WgpuFlashAttentionDecodeOps;
pub use application::full_reduction_seam::{PreparedFullReduction, WgpuFullReductionOps};
pub use application::fusion::WgpuFusionOps;
pub use application::gather_seam::{WgpuGatherOps, gather_into};
pub use application::index_put_seam::{WgpuIndexPutOps, index_put_into};
pub use application::index_select_seam::{WgpuIndexSelectOps, index_select_into};
pub use application::interpolation_seam::WgpuInterpolationOps;
pub use application::ir_dispatch::{WgpuIrCompiler, WgpuIrPipeline};
#[cfg(feature = "decomposition")]
pub use application::linalg::MatrixDecompose;
pub use application::linalg::{
    AsGpuMatrixOperand, L2NormScalar, MatmulZero, MatrixFunction, MatrixIdentityScalar, MatrixNorm,
    MatrixProduct, MatrixProperties, MatrixRankScalar, MatrixSolve, PreparedDot, PreparedL2Norm,
    batched_matmul, batched_matmul_into, det, dot, kron, kron_into, matmul, matmul_into, matpow,
    matrix_rank, matrix_rank_with_tolerance, norm_l1, norm_l2, norm_max, prepare_dot,
    prepare_norm_l2, trace,
};
#[cfg(any(feature = "decomposition", feature = "sparse"))]
pub use application::linalg::{matexp, pinv};
pub use application::linear_attn_seam::WgpuLinearAttentionOps;
pub use application::llm_seam::{WgpuRmsNormOps, WgpuRotaryEmbeddingOps, WgpuSwiGluOps};
pub use application::loss::{
    CtcKernel, PreparedCrossEntropyBackward, PreparedCrossEntropyForward, WgpuCrossEntropyOps,
    WgpuCtcOps,
};
pub use application::masked_fill_seam::{WgpuMaskedFillOps, masked_fill_into};
pub use application::nonzero_seam::{WgpuNonzeroOps, nonzero_into};
pub use application::pad_seam::{WgpuPadOps, pad_into};
pub use application::parameterized_elementwise::{
    CeluGradOp, CeluOp, HardshrinkGradOp, HardshrinkOp, HardtanhGradOp, HardtanhOp,
    LeakyReluGradOp, LeakyReluOp, SoftshrinkGradOp, SoftshrinkOp, ThresholdGradOp, ThresholdOp,
    WgpuParameterizedUnaryOps, parameterized_unary_strided_into,
};
pub use application::q4_seam::WgpuQuantizedMatmulOps;
#[cfg(any(feature = "decomposition", feature = "sparse"))]
pub use application::random::{normal_with_seed, uniform_with_seed};
#[cfg(any(feature = "decomposition", feature = "sparse"))]
pub use application::random_seam::WgpuRandomOps;
pub use application::reduction::{
    MaxOp, MinOp, PreparedAxisReduction, PreparedReduction, ProdOp, SumOp, max_axis, max_axis_into,
    max_axis3_into, mean_axis, mean_axis_into, mean_axis3_into, min_axis, min_axis_into,
    min_axis3_into, prepare_max_axis_into, prepare_mean_axis_into, prepare_min_axis_into,
    prepare_reduce_axis_into, prepare_reduction, prepare_reduction_with_width,
    prepare_sum_axis_into, prod_axis, prod_axis_into, prod_axis3_into, reduce_axis,
    reduce_axis_into, reduce_axis3_into, reduction, reduction_with_width,
    submit_prepared_axis_reduction_batch, submit_prepared_mixed_reduction_batch,
    submit_prepared_reduction_batch, sum_axis, sum_axis_into,
};
pub use application::roll_seam::WgpuRollOps;
pub use application::scan::{
    CumProdOp, CumSumOp, ScanDirection, cumprod, cumprod_into, cumsum, cumsum_into, scan_axis,
    scan_axis_into, suffix_prod, suffix_prod_into, suffix_sum, suffix_sum_into,
};
pub use application::scan_seam::{PreparedScan, WgpuScanOps};
pub use application::scatter_seam::{WgpuScatterOps, scatter_add_into};
#[cfg(feature = "shader-validation")]
pub use application::shader_validation::{
    Dx12HlslTarget, MetalMslTarget, PortableComputeTargets, VulkanSpirvTarget,
};
pub use application::shader_validation::{
    ShaderCacheKey, ShaderCacheStats, ShaderCapabilities, ShaderTarget, ShaderValidationCache,
    ShaderValidationError, ShaderValidationReport, ShaderValidationWorkspace, WgslTarget,
    validate_batch,
};
pub use application::sort_seam::{WgpuSortOps, sort_into};
#[cfg(feature = "sparse")]
pub use application::sparse::{
    GpuCsrMatrix, PreparedSparseDispatch, PreparedSpmm, PreparedSpmv, WgpuSparseOps, prepare_spmm,
    prepare_spmv, prepare_spmv_many, spmm, spmm_into, spmv, spmv_into, spmv_many, spmv_many_into,
    submit_prepared_sparse_batch,
};
pub use application::sparse_depth_loop_seam::{WgpuRowIndexedDecodeOps, WgpuSparseDepthLoopOps};
pub use application::sparse_router_mlp_seam::WgpuSparseRouterMlpOps;
pub use application::sparse_router_seam::WgpuSparseRouterOps;
pub use application::split_seam::{WgpuSplitOps, split_into};
pub use application::stack_seam::{WgpuStackOps, stack_into};
pub use application::stateful_update::WgpuStatefulUpdateOps;
pub use application::stencil::{
    BoundaryCondition, FixedFd3DKernel, FixedFd3DParams, FixedFd3DScheme, Laplacian2DKernel,
    Laplacian2DParams, LaplacianPolarity, Staggered3DKernel, Staggered3DParams, StaggeredAxis,
    WgpuFixedFd3DOps, WgpuStaggered3DOps, WgpuStencilOps,
};
pub use application::storage_kernel::{
    WgslBinaryStorageKernel, WgslMultiStorageKernel, WgslStorageBinding, WgslStorageBindingLayout,
    WgslUnaryStorageKernel,
};
pub use application::stream::{
    WgpuBoundDispatch, WgpuBoundGroupedDispatch, WgpuCommandStream, WgpuGroupedPrepared,
    WgpuGroupedSequence, WgpuPrepared,
};
pub use application::strided::{
    MAX_STRIDED_RANK, StridedOperand, binary_elementwise_strided, binary_elementwise_strided_into,
    binary_elementwise_strided_typed, binary_elementwise_strided_typed_into,
    scalar_elementwise_strided, scalar_elementwise_strided_into, unary_elementwise_strided,
    unary_elementwise_strided_into,
};
pub use application::tile_seam::{WgpuTileOps, tile_into};
pub use application::topk_seam::WgpuTopKOps;
pub use application::triangular_seam::{TriangularStorage, WgpuTriangularOps};
pub use application::vector::{WgpuPreparedDot, WgpuPreparedNorm, WgpuVectorOps};
pub use application::volume::{
    FieldGeometry, RAY_STRIDE, Ray, WgpuRayIntegralOps, ray_line_integrals, ray_line_integrals_into,
};
pub use application::where_seam::{WgpuWhereOps, where_into};
pub use application::window::{
    PreparedPoolingBackward, PreparedPoolingForward, PreparedSlidingWindowFold,
    PreparedSlidingWindowUnfold, WgpuPoolingOps, WgpuSlidingWindowOps, WgpuWindowScalar,
};
pub use hephaestus_ir as ir;
pub use wgpu;

pub use application::adaptive_ir::WgpuAdaptiveIrExecutor;
pub use infrastructure::bind_group_cache::BindGroupCacheStats;
pub use infrastructure::buffer::WgpuBuffer;
pub use infrastructure::device::{
    BatchGuard, DEFAULT_FUSION_PIPELINE_CACHE_CAPACITY, FusionPipelineCacheStats, WgpuDevice,
};
pub use infrastructure::executor::MoiraiDispatchExecutor;
pub use infrastructure::storage_pool::StoragePoolStats;

#[cfg(feature = "decomposition")]
pub use application::decomposition::{
    GpuBidiagonalDecomposition, GpuBunchKaufmanDecomposition, GpuCholesky,
    GpuColPivQrDecomposition, GpuFullPivLuDecomposition, GpuHessenbergDecomposition,
    GpuLuDecomposition, GpuQrDecomposition, GpuRealSchur, GpuSvdDecomposition,
    GpuSymmetricEigenDecomposition, GpuUduDecomposition, bidiagonalize, bunch_kaufman,
    cholesky_decompose, cholesky_decompose_blocked, col_piv_qr, col_piv_qr_blocked, eigenvalues,
    full_piv_lu, full_piv_lu_blocked, hessenberg, lu_decompose, lu_decompose_blocked, qr_decompose,
    qr_decompose_blocked, schur, singular_values, split_packed_lu, svd_decompose,
    svd_rank_revealing, symmetric_eigen_jacobi, symmetric_eigenvalues_jacobi, udu_decompose,
};

pub use hephaestus_core::{
    AcceleratorRouteRegistry, AcceleratorTopology, AdaptiveDispatchRegulator, BinaryExpr,
    BinaryStorageKernel, CombineExpr, ComputeDevice, ComputeDeviceAcquisition,
    ComputeDeviceCapabilities, CustomAcceleratorProperties, CustomAcceleratorTopology,
    DEFAULT_ROUTE_CACHE_CAPACITY, DenseVectorOps, DeviceBuffer, DeviceFeature, DeviceInfo,
    DeviceKind, DeviceKindSet, DeviceLimits, DeviceLocality, DevicePreference, DeviceProfile,
    DeviceVendor, DialectScalar, DispatchExecutor, DispatchGrid, DispatchProfile,
    DispatchRegulator, DispatchTelemetry, ExecutionModel, ExecutionModelSet, GroupedBinding,
    GroupedCommandStream, GroupedKernelDevice, GroupedKernelInterface, GroupedKernelSource,
    HephaestusError, HeterogeneousRouter, IdentityToken, InterconnectKind, KernelDialect,
    LaunchOverhead, LocalityFirstPolicy, LowLatencyPolicy, LowPowerPolicy, MemoryDomainId,
    MemoryDomainPolicy, MemoryPressure, MemoryProfile, MemoryRegulator, MultiStorageKernel,
    NpuDeviceProperties, NpuTopology, OpIdentity, PciBusId, PipelineRoutePlan, PrecisionSet,
    Result, RouteCacheKey, RouteCacheStats, RouteConstraints, RouteDecisionCache, RoutingPolicy,
    ScopedThreadExecutor, StageAssignment, StageSpec, SystemMemoryRegulator, ThroughputPolicy,
    TransferPlan, UnaryExpr, UnaryStorageKernel, Wgsl, WorkloadKind, WorkloadKindSet, WorkloadSpec,
};
