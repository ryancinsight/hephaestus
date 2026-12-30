// `deny` (not `forbid`): the five precision-generic rule parameter blocks
// carry `allow(unsafe_code)` manual `Pod` impls — the derive rejects generic
// `repr(C)` structs, and the impls' layout proofs are the per-width size
// asserts beside them. No other unsafe code exists in this crate.
#![deny(unsafe_code)]
#![deny(missing_docs)]
//! # hephaestus-core
//!
//! GPU-dependency-free contracts for the Atlas shared accelerator substrate
//! (atlas ADR 0001). This crate defines *what a compute device is* — device
//! acquisition results, typed device buffers, and the dispatch seam — without
//! depending on any GPU API. Backend crates (`hephaestus-wgpu`,
//! `hephaestus-cuda`, and `hephaestus-rocm`) implement these contracts.
//!
//! Consumers (`apollo` GPU transforms, `coeus` GPU tensor backends) program
//! against this seam so spectral and tensor packages share one device layer
//! without an `apollo`→`coeus` dependency edge. Autodiff stays in `coeus`;
//! kernels dispatched here are autodiff-agnostic functions. Runtime-rank
//! expression fusion uses borrowed [`DynamicStridedView`] values and leaves
//! expression lowering to each provider.

/// Device and buffer contracts.
pub mod domain;
#[cfg(any(test, feature = "test-util"))]
pub mod test_support;

pub use domain::accelerator::convolution::{
    CFamilyConvolutionOps, ConvolutionDialect, ConvolutionKey,
};
pub use domain::accelerator::device_api::{DeviceApi, LaunchGeometry};
pub use domain::accelerator::ray_integral::C_FAMILY_RAY_INTEGRAL_SOURCE;
pub use domain::accelerator::scan::{
    AXIS_SCAN_ENTRY, AxisScanDialect, AxisScanKey, AxisScanLaunch, AxisScanOps, PreparedAxisScan,
    c_family_axis_scan_source, launch_planned_axis_scan, plan_axis_scan_launch,
};
pub use domain::accelerator::window::{
    CFamilyPoolingOps, CFamilySlidingWindowOps, WindowDialect, WindowKey, WindowOperation,
    c_family_window_source,
};
pub use domain::accelerator_profile::{
    AcceleratorTopology, CustomAcceleratorProperties, CustomAcceleratorTopology, DeviceLocality,
    DeviceProfile, DispatchProfile, ExecutionModel, InterconnectKind, LaunchOverhead,
    MemoryDomainId, MemoryProfile, NpuDeviceProperties, NpuTopology, PrecisionSet, TransferPlan,
    WorkloadKind, WorkloadKindSet,
};
pub use domain::adaptive_pooling::{
    AdaptivePoolingMode, AdaptivePoolingOps, adaptive_window, validate_adaptive_pooling_shape,
};
pub use domain::arg_reduce::{ArgReduceOps, validate_arg_reduce_shape};
pub use domain::attention::{
    AttentionBackwardOperands, AttentionCausality, AttentionForwardOperands,
    AttentionGradientViews, AttentionMask, AttentionOps, AttentionPlan, AttentionScalar,
    AttentionSemanticStatus, GroupedKeepMask, plan_attention_backward, plan_attention_forward,
};
pub use domain::buffer::DeviceBuffer;
pub use domain::cat::{CatOps, validate_cat_shape};
pub use domain::convolution::{
    ConvolutionBackwardOperands, ConvolutionForwardOperands, ConvolutionGradientViews,
    ConvolutionOps, ConvolutionPlan, TransposedConvolutionPlan, plan_convolution_backward,
    plan_convolution_forward, plan_transposed_convolution_backward,
    plan_transposed_convolution_forward,
};
pub use domain::cross_product::{CrossProductOps, validate_cross_product_lengths};
pub use domain::ctc::{
    CtcBackwardParams, CtcKernel, CtcOps, CtcProblem, CtcSampleMeta, CtcStateBuffers, CtcStepOps,
    CtcStepParams, drive_ctc_forward,
};
pub use domain::decomposition::{
    BlockedCholeskyBackend, BlockedCholeskyFactors, BlockedDecompositionBackend, BlockedLuFactors,
    BlockedQrBackend, BlockedQrFactors, PanelRegion, TrailingGemm, TrailingHh, TrailingSyrk,
    apply_packed_qr_panel_left, blocked_cholesky, blocked_lu, blocked_qr, factor_cholesky_panel,
    factor_lu_panel, panel_cholesky_packed, panel_lu_packed, panel_qr_packed,
    require_dense_operand, split_packed_lu, validate_square_operand,
};
pub use domain::decomposition_seam::{
    BidiagonalHandle, BunchKaufmanHandle, CholeskyHandle, ColPivQrHandle, DecompositionOps,
    FullPivLuHandle, HessenbergHandle, LuHandle, QrHandle, SchurHandle, SvdHandle,
    SymmetricEigenHandle, UduHandle,
};
pub use domain::dense_product::{DenseCompositionOps, DenseMatrixFunctionOps, DenseProductOps};
pub use domain::device::{
    ComputeDevice, ComputeDeviceAcquisition, ComputeDeviceCapabilities, DeviceFeature,
    DeviceLimits, DevicePreference, validate_buffer_size, validate_slice_alignment,
};
pub use domain::dialect::{CudaC, DialectScalar, HipC, Host, KernelDialect, Wgsl};
pub use domain::dot::{DotOps, validate_dot_shape};
pub use domain::elementwise::ElementwiseOps;
pub use domain::embedding::{
    EmbeddingOps, validate_embedding_gather_shape, validate_embedding_padding_idx,
    validate_embedding_scatter_add_shape,
};
pub use domain::error::{HephaestusError, Result};
pub use domain::fdtd::{Fdtd3dOps, Fdtd3dParams, FdtdMedium, FdtdVelocity};
pub use domain::fixed_fd::{FixedFd3DOps, FixedFd3DParams, FixedFd3DScheme};
pub use domain::fusion::{
    FUSION_WORKGROUP_WIDTH, FusedElementwiseOps, FusedExpression, FusedReduction,
    FusedReductionOps, FusionLayoutInfo, FusionPipelineKey, FusionScalar, MAX_FUSION_RANK,
    elementwise_source, fusion_expression_shape, reduction_source, validate_c_expression_source,
};
pub use domain::gather::{GatherOps, validate_gather_shape};
pub use domain::graph::{
    CoreMlMil, GraphDevice, GraphDialect, GraphInterface, GraphProgram, MlirAie, OnnxIr, StableHlo,
    TensorPortDecl, validate_graph_arity,
};
pub use domain::index_put::{IndexPutOps, validate_index_put_shape};
pub use domain::index_select::{IndexSelectOps, plan_index_select, validate_index_select_shape};
pub use domain::interface::{
    Access, BindingDecl, GroupedBindingDecl, GroupedKernelInterface, GroupedKernelSource,
    KernelInterface, KernelSource,
};
pub use domain::interpolation::{
    InterpolationMode, InterpolationOps, validate_interpolation_shape,
};
pub use domain::kernel::{
    BinaryStorageKernel, DispatchGrid, FlatMultiStorageKernel, MultiStorageDevice,
    MultiStorageKernel, UnaryStorageKernel,
};
pub use domain::launch::{BlockWidth, ceiling_quotient_source};
pub use domain::llm_ops::{
    FLASH_DECODE_MULTI_QUERY_MAX_SEQ_Q, FlashAttentionDecodeOps, FlashDecodeConfig,
    LinearAttentionOps, Q4_GROUP_SIZE, Q4_WEIGHTS_PER_U32, Q4Group64Packed, Q8_GROUP_SIZE,
    Q8_WEIGHTS_PER_U32, Q8Group64Packed, QkNormRopeKvWriteConfig, QuantizedMatmulOps,
    QuestSelectConfig, RmsNormOps, RotaryEmbeddingOps, SwiGluOps, dequantize_q4_group64_f32,
    dequantize_q8_group64_f32, invert_unit_lower_tri_f64_slice, quantize_q4_group64_f16,
    quantize_q4_group64_f32, quantize_q8_group64_f16, quantize_q8_group64_f32,
    validate_flash_decode_config, validate_flash_decode_multi_query_config,
    validate_flash_decode_paged_config, validate_flash_decode_paged_two_tier_config,
    validate_flash_decode_two_tier_config, validate_q4_gate_up_swiglu_shapes,
    validate_q4_matmul_shapes, validate_q8_gate_up_swiglu_shapes, validate_q8_matmul_shapes,
    validate_qk_norm_rope_kv_write_config, validate_quest_select_config,
    validate_rms_norm_offset_shape, validate_rms_norm_residual_shape, validate_rms_norm_shape,
    validate_rope_shape, validate_swiglu_shape, validate_unit_lower_tri_shape,
};
pub use domain::loss::{
    CrossEntropyBackwardOperands, CrossEntropyForwardOperands, CrossEntropyOps, CrossEntropyPlan,
    CrossEntropyScalar, CrossEntropyStatus, plan_cross_entropy_backward,
    plan_cross_entropy_forward,
};
pub use domain::masked_fill::{MaskedFillOps, validate_masked_fill_shape};
pub use domain::nonzero::{NonzeroOps, validate_nonzero_shape};
pub use domain::ops::{
    AbsOp, AcosOp, AcoshOp, AddOp, AsinOp, AsinhOp, AtanOp, AtanhOp, BinaryExpr, BinaryValue,
    CeilOp, CombineExpr, CombineValue, CosOp, CoshOp, CumProdOp, CumSumOp, DivOp, EluGradOp, EluOp,
    EqOp, ErfOp, ErfcOp, Exp2Op, ExpNegOp, ExpOp, Expm1Op, FloorOp, GeOp, GeluGradOp, GeluOp,
    GeluTanhGradOp, GeluTanhOp, GtOp, HardsigmoidGradOp, HardsigmoidOp, HardswishGradOp,
    HardswishOp, IdentityOp, IdentityToken, J0Op, J1Op, K0Op, LeOp, LgammaOp, LnOp, Log1pOp,
    Log2Op, Log10Op, LtOp, MaxOp, MinOp, MishGradOp, MishOp, MulOp, NeOp, NegOp, OpIdentity, PowOp,
    ProdOp, RecipOp, ReluGradOp, ReluOp, RoundOp, SigmoidGradOp, SigmoidOp, SignOp, SiluGradOp,
    SiluOp, SinOp, SincOp, SinhOp, SoftplusGradOp, SoftplusOp, SoftsignGradOp, SoftsignOp, SqrtOp,
    SubOp, SumOp, TanOp, TanhGradOp, TanhOp, TruncOp, TypedBinaryExpr, TypedBinaryValue, UnaryExpr,
    UnaryValue,
};
pub use domain::pad::{PadOps, PadWidth, validate_pad_shape};
pub use domain::parameterized::{
    CeluGradOp, CeluOp, HardshrinkGradOp, HardshrinkOp, HardtanhGradOp, HardtanhOp,
    LeakyReluGradOp, LeakyReluOp, ParameterizedUnaryExpr, ParameterizedUnaryOps,
    ParameterizedUnaryValue, SoftshrinkGradOp, SoftshrinkOp, ThresholdGradOp, ThresholdOp,
    validate_parameterized_output,
};
pub use domain::pooling::{
    PoolingBackwardOperands, PoolingForwardOperands, PoolingMode, PoolingOps, PoolingPlan,
    plan_pooling_backward, plan_pooling_forward,
};
pub use domain::random::RandomInitOps;
pub use domain::reduction::{
    AxisReduction3Dispatch, AxisReduction3Meta, AxisReductionDispatch, AxisReductionMeta,
    AxisReductionOps, FullReductionOps, StridedComputeBackend, checked_shared_bytes,
    plan_axis_reduction, plan_axis_reduction_3d, reduction_pass_count, validate_reduction_width,
};
pub use domain::regulation::{
    AdaptiveDispatchRegulator, DispatchExecutor, DispatchRegulator, DispatchTelemetry,
    MemoryDomainPolicy, MemoryPressure, MemoryRegulator, MemoryReservation, ScopedThreadExecutor,
    SystemMemoryRegulator, WorkloadSpec,
};
pub use domain::roll::{RollOps, plan_roll_shifts, validate_roll_shape};
pub use domain::routing::{
    AcceleratorRouteRegistry, DEFAULT_ROUTE_CACHE_CAPACITY, DeviceKindSet, ExecutionModelSet,
    HeterogeneousRouter, LocalityFirstPolicy, LowLatencyPolicy, LowPowerPolicy, PipelineRoutePlan,
    RouteCacheKey, RouteCacheStats, RouteConstraints, RouteDecisionCache, RoutingPolicy,
    StageAssignment, StageSpec, ThroughputPolicy,
};
pub use domain::scan::{AxisScanDispatch, AxisScanMeta, ScanDirection, ScanOps, plan_axis_scan};
pub use domain::scatter::{ScatterOps, validate_scatter_shape};
pub use domain::sliding_window::{
    SlidingWindowFoldOperands, SlidingWindowOps, SlidingWindowPlan, SlidingWindowUnfoldOperands,
    plan_sliding_window_fold, plan_sliding_window_unfold,
};
pub use domain::sort::{SortOps, validate_sort_shape};
pub use domain::sparse::{BatchSubmitOps, SparseOperatorOps, validate_csr};
pub use domain::sparse_depth_loop_ops::{
    ModRouteConfig, MolHaltStepConfig, RowIndexedDecodeOps, SparseDepthLoopOps,
    validate_flash_decode_row_indexed, validate_gather_scatter_rows, validate_mod_route_tokens,
    validate_moe_down_active_rows, validate_moe_gate_up_active_rows, validate_mol_halt_step,
    validate_quant_gate_up_active_rows, validate_quant_head_masked_active_rows,
    validate_quant_matmul_active_rows,
};
pub use domain::sparse_router_mlp_ops::{
    SparseRouterMlpConfig, SparseRouterMlpOps, validate_moh_router_mlp_config,
    validate_sparse_router_mlp_config,
};
pub use domain::sparse_routing_ops::{
    HeadMaskedFlashDecodeConfig, MohHeadExpandConfig, SPARSE_ROUTER_MAX_SLOTS, SparseRouterConfig,
    SparseRouterOps, SparseRouterScoreKind, validate_head_masked_flash_decode_config,
    validate_head_masked_flash_decode_multi_query_config, validate_head_masked_quant_matmul_shapes,
    validate_moe_down_reduce_indexed_shapes, validate_moe_gate_up_swiglu_indexed_shapes,
    validate_moh_router_config, validate_sparse_router_config,
};
pub use domain::split::{SplitOps, validate_split_shape};
pub use domain::stack::{StackOps, validate_stack_shape};
pub use domain::staggered::{Staggered3DOps, Staggered3DParams, StaggeredAxis};
pub use domain::stateful_update::{
    AdaGrad, AdaGradParameters, Adam, AdamParameters, AdamW, AdamWParameters, RmsProp,
    RmsPropParameters, Sgd, SgdParameters, StatefulUpdateAliasing, StatefulUpdateMeta,
    StatefulUpdateOperands, StatefulUpdateOps, StatefulUpdatePlan, StatefulUpdateRule,
    StatefulUpdateStep, UpdateWidth, plan_stateful_update,
};
pub use domain::stencil::{BoundaryCondition, Laplacian2DParams, LaplacianPolarity, StencilOps};
pub use domain::stream::{
    Binding, CommandStream, GroupedBinding, GroupedCommandStream, GroupedKernelDevice,
    GroupedKernelSequence, KernelDevice, validate_bindings, validate_grouped_bindings,
};
pub use domain::strided::{
    MAX_STRIDED_RANK, StridedMeta, map_layout_err, pad_shape, pad_shape_dyn, pad_strides,
    pad_usize_strides_dyn, to_u32,
};
pub use domain::system::{
    BackendDiagnostic, BackendProbeStatus, DeviceInfo, DeviceKind, DeviceVendor, DeviceWorkSlice,
    NativeDeviceClaims, PciBusId, SystemDiscoveryConfig, SystemDiscoveryReport,
    is_software_adapter_name, partition_work, transfer_buffer, transfer_buffer_into,
};
pub use domain::tile::{TileOps, TileReps, validate_tile_shape};
pub use domain::topk::{TopKOps, validate_topk_shape};
pub use domain::triangular::{
    TriangularMode, TriangularOps, triangular_keeps, validate_triangular_shape,
};
pub use domain::vector::{DenseVectorOps, RetainedReductions, VectorFactor, VectorScalar};
pub use domain::view::{DynamicStridedView, StridedOperand, StridedView};
pub use domain::volume::{
    FieldGeometry, RAY_STRIDE, Ray, RayIntegralOps, validate_ray_line_integrals,
};
pub use domain::where_cond::{WhereOps, validate_where_shape};
pub use domain::window::WindowPlan;
