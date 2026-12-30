//! Domain contracts: errors, typed device buffers, and accelerator seams.

/// One generic accelerator layer over the narrow device-API seam.
pub mod accelerator;
/// Architecture-neutral device profiles, memory domains, topology snapshots, and transfer plans.
pub mod accelerator_profile;
/// Device-neutral rank-2 adaptive pooling (average / maximum) seam.
pub mod adaptive_pooling;
/// Device-neutral rank-2 argmax/argmin seam.
pub mod arg_reduce;
/// Device-neutral scaled dot-product attention contracts and planning.
pub mod attention;
/// Typed device-buffer contract.
pub mod buffer;
/// Device-neutral n-D concatenation seam.
pub mod cat;
/// Device-neutral convolution operands, planning, and dispatch seam.
pub mod convolution;
/// Device-neutral batched 3-vector cross product seam.
pub mod cross_product;
/// Backend-neutral connectionist temporal classification seam.
pub mod ctc;
/// Shared CPU-side panel factorisation routines for blocked decomposition.
pub mod decomposition;
/// Device-neutral dense decomposition seam (ADR 0042).
pub mod decomposition_seam;
/// Device-neutral dense product seam (ADR 0044).
pub mod dense_product;
/// Compute-device acquisition and transfer seam.
pub mod device;
/// Kernel-dialect markers and per-dialect scalar tokens.
pub mod dialect;
/// Device-neutral inner product over strided views.
pub mod dot;
/// Backend-neutral elementwise operations over strided n-D views.
pub mod elementwise;
/// Device-neutral embedding-table gather seam.
pub mod embedding;
/// Error contracts shared by all backends.
pub mod error;
/// Backend-neutral volume ray-integral geometry and validation.
/// Provider-neutral three-dimensional acoustic FDTD contracts.
pub mod fdtd;
/// Fixed-scheme three-dimensional first-derivative contracts.
pub mod fixed_fd;
/// Runtime-rank expression-fusion contracts.
pub mod fusion;
/// Device-neutral n-D gather seam.
pub mod gather;
/// Non-SIMT compiled graph/tensor program seam for TPUs, NPUs, and AI ASICs.
pub mod graph;
/// Device-neutral n-D scatter-assignment seam.
pub mod index_put;
/// Device-neutral n-D index-selection seam.
pub mod index_select;
/// Backend-neutral kernel authoring: interface and source declarations.
pub mod interface;
/// Device-neutral rank-2 axis resampling (nearest / linear) seam.
pub mod interpolation;
/// Kernel-dispatch contracts shared by accelerator backends.
pub mod kernel;
/// Launch-shape vocabulary for occupancy-planned dispatch.
pub mod launch;
/// Device-neutral fused LLM kernel seams (RMSNorm, RoPE, SwiGLU).
pub mod llm_ops;
/// Device-neutral classification-loss operands, planning, and dispatch seam.
pub mod loss;
/// Device-neutral n-D masked-fill seam.
pub mod masked_fill;
/// Device-neutral nonzero-coordinate extraction over strided views.
pub mod nonzero;
/// Zero-sized operation markers with per-dialect shader expressions.
pub mod ops;
/// Device-neutral n-D padding seam.
pub mod pad;
/// Runtime-parameter unary expressions and their backend-neutral dispatch seam.
pub mod parameterized;
/// Shared narrowing/error helpers for dispatch planning.
pub(crate) mod planning;
/// Device-neutral spatial pooling operands, planning, and dispatch seam.
pub mod pooling;
/// Device-neutral seeded random initialization seam.
pub mod random;
/// Backend-neutral axis-reduction validation and dispatch planning.
pub mod reduction;
/// Dispatch and memory regulation seams for Moirai and Mnemosyne.
pub mod regulation;
/// Device-neutral rank-2 axis roll (circular shift) seam.
pub mod roll;
/// Heterogeneous multi-accelerator pipeline routing across GPUs, NPUs, TPUs, FPGAs, DSPs, ASICs, and CPUs.
pub mod routing;
/// Backend-neutral axis-scan validation and dispatch planning.
pub mod scan;
/// Device-neutral n-D scatter-add seam.
pub mod scatter;
/// Device-neutral spatial unfold/fold operands, planning, and dispatch seam.
pub mod sliding_window;
/// Device-neutral n-D stable sort over strided views.
pub mod sort;
/// Device-neutral sparse operator contracts.
pub mod sparse;
/// Device-neutral zero-D2H SparseMoL/SparseMoD and row-indexed decode contracts.
pub mod sparse_depth_loop_ops;
/// Device-neutral bottleneck-MLP sparse router contracts.
pub mod sparse_router_mlp_ops;
/// Device-neutral sparse routing, MoH, and indexed MoE kernel contracts.
pub mod sparse_routing_ops;
/// Device-neutral n-D splitting seam.
pub mod split;
/// Device-neutral n-D stacking seam.
pub mod stack;
/// Backend-neutral two-dimensional Laplacian stencil parameters.
pub mod staggered;
/// Provider-owned stateful parameter-update rules and dispatch seam.
pub mod stateful_update;
pub mod stencil;
/// Authored-kernel dispatch seam: prepared pipelines, bindings, streams.
pub mod stream;
/// Device-agnostic strided kernel metadata and layout packing.
pub mod strided;
/// Hardware identity, deduplication, heterogeneous partitioning, and cross-device transfers.
pub mod system;
/// Device-neutral n-D tiling over strided views.
pub mod tile;
/// Device-neutral rank-2 top-k selection seam.
pub mod topk;
/// Device-neutral rank-2 triangular masking (tril / triu) seam.
pub mod triangular;
/// Dense vector-operation contracts.
pub mod vector;
/// Device-neutral strided views over backend buffers.
pub mod view;
/// Volume contracts.
pub mod volume;
/// Device-neutral n-D conditional selection over strided views.
pub mod where_cond;
/// Shared spatial-window geometry and validation.
pub mod window;
