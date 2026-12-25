//! Registration inventory for the consolidated WGPU integration contract suite.
//!
//! Kept apart from `contracts.rs` so the harness (device acquisition, the macro)
//! and the exhaustive case list each stay one readable unit: the list is the
//! migration guard, and a diff that adds a case shows up as a diff on the list
//! alone rather than buried in the harness.

// The case paths below name sibling modules of this test crate, so the list is
// written at the crate root's scope even though it lives beside the harness.
use crate::*;

type ContractCase = (&'static str, fn());

macro_rules! contract_cases {
    ($($(#[$meta:meta])* $case:path),+ $(,)?) => {
        pub(crate) const CONTRACT_CASES: &[ContractCase] = &[
            $(
                $(#[$meta])*
                (stringify!($case), $case)
            ),+
        ];
    };
}

contract_cases!(
    contract::upload_download_round_trips_values,
    contract::bounded_default_waits_leave_the_success_path_unchanged,
    contract::device_local_copy_preserves_values_and_rejects_mismatch,
    contract::uninitialized_allocation_is_fully_overwritten_before_read,
    contract::odd_u16_storage_preserves_logical_values_when_device_exists,
    contract::test_placement_aware_allocation,
    contract::download_rejects_length_mismatch,
    contract::elementwise_add_matches_cpu_reference,
    contract::elementwise_mul_matches_cpu_reference_integral,
    contract::elementwise_rejects_input_length_mismatch,
    contract::elementwise_into_reuses_caller_output_buffers,
    contract::elementwise_into_rejects_output_input_aliasing,
    contract::elementwise_unary_matches_cpu_reference,
    contract::elementwise_lgamma_matches_cpu_reference,
    contract::elementwise_activation_markers_match_cpu_reference,
    contract::elementwise_scalar_matches_cpu_reference,
    contract::reduction_sum_matches_cpu_reference,
    contract::reduction_min_max_matches_cpu_reference,
    contract::reduction_width_is_part_of_dispatch_contract,
    contract::axis_reductions_match_leto_reference,
    contract::mixed_prepared_reduction_batch_preserves_scalar_and_axis_results,
    contract::axis_reduction_grid_stride_matches_leto_reference_beyond_block_width,
    contract::axis_zero_tiling_matches_exact_multi_tile_oracles,
    contract::axis_scans_match_leto_reference,
    contract::cumprod_convenience_preserves_strided_and_empty_contract,
    contract::acquisition_reports_themis_topology_from_adapter,
    contract::linalg_matmul_matches_cpu_reference,
    contract::linalg_batched_matmul_matches_cpu_reference,
    contract::linalg_allocating_kron_matches_the_into_path,
    contract::linalg_matpow_zero_exponent_overwrites_alternate_identity_storage,
    contract::linalg_matpow_rejects_non_square,
    contract::linalg_dot_matches_cpu_reference,
    contract::prepared_dot_reuses_output_and_observes_input_updates,
    contract::linalg_trace_matches_cpu_reference,
    contract::linalg_matrix_rank_rejects_empty_operands,
    contract::linalg_det_rejects_rectangular_operands,
    contract::matrix_rank_relative_tolerance_is_the_discriminator,
    contract::det_of_near_singular_triangular_is_exact_pivot_product,
    #[cfg(feature = "decomposition")]
    contract::blocked_cholesky_zeroes_strict_upper_outside_diagonal_blocks,
    #[cfg(feature = "decomposition")]
    contract::symmetric_eigen_jacobi_rejects_non_symmetric_input,
    #[cfg(feature = "decomposition")]
    contract::eigenvalues_match_closed_form_diagonal,
    #[cfg(feature = "decomposition")]
    contract::eigenvalues_match_exact_complex_pair_blocks,
    #[cfg(feature = "decomposition")]
    contract::eigenvalues_match_structured_and_dense_leto_oracles,
    #[cfg(feature = "decomposition")]
    contract::eigenvalues_symmetric_input_is_real_and_matches_leto,
    #[cfg(feature = "decomposition")]
    contract::eigenvalues_rejects_non_square_input,
    #[cfg(feature = "decomposition")]
    contract::singular_values_match_closed_form_diagonal,
    #[cfg(feature = "decomposition")]
    contract::svd_decompose_reconstructs_leto_reference,
    #[cfg(feature = "decomposition")]
    contract::svd_rank_revealing_accepts_rank_deficient_matrix,
    #[cfg(feature = "decomposition")]
    contract::bidiagonalize_reconstructs_and_preserves_singular_values,
    #[cfg(feature = "decomposition")]
    contract::bidiagonalize_rejects_wide_matrix,
    #[cfg(feature = "decomposition")]
    contract::schur_reconstructs_quasi_triangular_and_preserves_spectrum,
    #[cfg(feature = "decomposition")]
    contract::schur_rejects_rectangular_matrix,
    #[cfg(feature = "decomposition")]
    contract::hessenberg_reconstructs_and_preserves_similarity_invariants,
    #[cfg(feature = "decomposition")]
    contract::hessenberg_rejects_rectangular_matrix,
    #[cfg(feature = "decomposition")]
    contract::full_piv_lu_reconstructs_and_matches_leto_oracles,
    #[cfg(feature = "decomposition")]
    contract::full_piv_lu_reveals_rank_deficiency_and_rejects_inverse,
    #[cfg(feature = "decomposition")]
    contract::full_piv_lu_rejects_rectangular_matrix,
    #[cfg(feature = "decomposition")]
    contract::blocked_pivoted_decompositions_match_ordinary_contracts,
    contract::write_buffer_overwrites_existing_data,
    contract::write_buffer_rejects_length_mismatch,
    contract::write_buffer_empty_is_noop,
    contract::write_buffer_integer_types,
    contract::write_sub_buffer_overwrites_only_requested_range,
    contract::write_sub_buffer_rejects_out_of_range_write,
    contract::write_sub_buffer_empty_tail_write_is_noop,
    #[cfg(feature = "decomposition")]
    contract::cholesky_rejects_singular_matrix,
    #[cfg(feature = "decomposition")]
    contract::lu_rejects_singular_matrix,
    contract::linalg_norms_match_cpu_reference,
    contract::prepared_l2_norm_reuses_output_and_observes_input_updates,
    contract::linalg_reductions_accept_strided_views,
    #[cfg(feature = "decomposition")]
    contract::blocked_lu_contract,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_least_squares_matches_leto_reference,
    #[cfg(feature = "decomposition")]
    contract::qr_r_buffer_is_upper_triangular_on_both_entry_points,
    #[cfg(feature = "decomposition")]
    contract::qr_accumulated_q_matches_host_reference,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_preserves_panel_boundary_contracts,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_identity_yields_identity_r,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_solve_known_system_accurate,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_rejects_underdetermined,
    #[cfg(feature = "decomposition")]
    contract::blocked_cholesky_contract,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_contract,
    #[cfg(feature = "decomposition")]
    contract::blocked_cholesky_solve_known_system_accurate,
    #[cfg(feature = "decomposition")]
    contract::blocked_cholesky_solve_multi_panel_matches_leto_reference,
    #[cfg(feature = "decomposition")]
    contract::blocked_cholesky_rejects_singular_matrix,
    #[cfg(feature = "decomposition")]
    contract::udu_decompose_rejects_invalid_contracts,
    #[cfg(feature = "decomposition")]
    contract::bunch_kaufman_rejects_rectangular_and_nonsymmetric,
    #[cfg(any(feature = "decomposition", feature = "sparse"))]
    contract::linalg_matrix_function_diagnostics_are_stable,
    #[cfg(any(feature = "decomposition", feature = "sparse"))]
    contract::test_wgpu_uniform_and_normal_with_seed,
    #[cfg(feature = "sparse")]
    contract::test_wgpu_sparse_matrix_spmv_spmm,
    #[cfg(feature = "decomposition")]
    contract::blocked_cholesky_rejects_non_dense_operands,
    #[cfg(feature = "decomposition")]
    contract::blocked_lu_rejects_non_dense_operands,
    #[cfg(feature = "decomposition")]
    contract::blocked_qr_rejects_non_dense_operands,
    #[cfg(feature = "decomposition")]
    contract::blocked_pivoted_decompositions_reject_non_dense_operands,
    #[cfg(feature = "decomposition")]
    contract::empty_qr_preserves_shape_and_identity,
    contract::fdtd_3d_provider_matches_sequential_cpu_reference,
    adaptive_pooling_contracts::wgpu_satisfies_the_adaptive_pooling_contract,
    arg_reduce_contracts::wgpu_satisfies_the_arg_reduce_contract,
    attention_contracts::wgpu_satisfies_the_attention_contract,
    attention_contracts::prepared_dispatch_resets_semantic_status_after_failure,
    attention_contracts::zero_probability_prefix_preserves_stable_convex_output,
    attention_contracts::flash_decode_two_tier_and_paged_tail_parity,
    attention_contracts::quest_select_blocks_parity_and_2stage_fallback,
    attention_contracts::linear_attn_invert_unit_lower_tri_parity_and_edges,
    axis_reduction_contracts::wgpu_satisfies_the_axis_reduction_contract,
    convolution_contracts::wgpu_satisfies_the_convolution_contract,
    cross_product_contracts::wgpu_satisfies_the_cross_product_contract,
    ctc_contracts::wgpu_satisfies_the_ctc_contract,
    cat_contracts::wgpu_satisfies_the_cat_contract,
    #[cfg(feature = "decomposition")]
    decomposition_contracts::non_blocked_decomposition_heap_readbacks_are_provider_owned,
    #[cfg(feature = "decomposition")]
    decomposition_contracts::wgpu_satisfies_the_decomposition_contract,
    dense_product_contracts::wgpu_satisfies_the_dense_product_contract,
    dense_vector_contracts::wgpu_satisfies_the_dense_vector_contract,
    dense_vector_contracts::wgpu_satisfies_the_dense_vector_contract_f64,
    dense_vector::axpy_matches_the_cpu_reference,
    dense_vector::xpay_matches_the_cpu_reference,
    dense_vector::scale_and_copy_match_the_cpu_reference,
    dense_vector::subtract_matches_the_cpu_reference,
    dense_vector::reductions_match_the_cpu_reference,
    dense_vector::prepared_reductions_reuse_their_bound_allocation,
    dense_vector::mismatched_lengths_are_rejected,
    dot_contracts::wgpu_satisfies_the_dot_contract,
    dot_contracts::wgpu_satisfies_the_dot_contract_f64,
    elementwise_contracts::wgpu_satisfies_the_elementwise_contract,
    embedding_contracts::wgpu_satisfies_the_embedding_gather_contract,
    batch_contracts::batch_uniform_non_clobber_and_ordering,
    batch_contracts::batch_retains_prepared_elementwise_uniforms_after_drop,
    batch_contracts::batch_retains_parameterized_stateful_and_strided_scalar_uniforms,
    batch_contracts::batch_retains_prepared_reduction_and_attention_uniforms_after_drop,
    f16_and_grid_contracts::f16_kernels_execute_end_to_end_on_metal,
    f16_and_grid_contracts::gemv_and_batched_matmul_parity_f32_and_f16,
    f16_and_grid_contracts::strided_identity_2d_grid_scales_past_16_7m_elements,
    llm_contracts::llm_fused_ops_and_unchecked_gather_parity_on_metal,
    fusion_contracts::runtime_rank_elementwise_broadcast_matches_reference,
    fusion_contracts::runtime_rank_reduction_matches_reference,
    fusion_contracts::runtime_rank_empty_sum_uses_identity_and_mean_rejects_empty_axis,
    fusion_contracts::fusion_rejects_noninjective_output,
    fusion_contracts::wgpu_satisfies_the_fusion_contract,
    fusion_contracts::wgpu_fusion_respects_precision_capabilities,
    fixed_fd_contracts::wgpu_satisfies_the_fixed_fd_contract,
    full_reduction_contracts::wgpu_satisfies_the_full_reduction_contract,
    gather_contracts::wgpu_satisfies_the_gather_contract,
    index_put_contracts::wgpu_satisfies_the_index_put_contract,
    index_select_contracts::wgpu_satisfies_the_index_select_contract,
    interpolation_contracts::wgpu_satisfies_the_interpolation_contract,
    masked_fill_contracts::wgpu_satisfies_the_masked_fill_contract,
    nonzero_contracts::wgpu_satisfies_the_nonzero_contract,
    pad_contracts::wgpu_satisfies_the_pad_contract,
    parameterized_unary_contracts::wgpu_satisfies_the_parameterized_unary_contract,
    #[cfg(any(feature = "decomposition", feature = "sparse"))]
    random_contracts::wgpu_satisfies_the_random_init_contract,
    ray_integral_contracts::wgpu_satisfies_the_ray_integral_contract,
    retained_reduction_contracts::wgpu_satisfies_the_retained_reduction_contract,
    retained_reduction_contracts::wgpu_satisfies_the_retained_reduction_contract_f64,
    roll_contracts::wgpu_satisfies_the_roll_contract,
    scan_contracts::wgpu_satisfies_the_scan_contract,
    scatter_contracts::wgpu_satisfies_the_scatter_contract,
    seam_contracts::full_reduction_honors_output_offset,
    seam_contracts::empty_full_reductions_write_operator_identities,
    seam_contracts::prepared_elementwise_rejects_cross_device_dispatch,
    seam_contracts::prepared_scan_and_full_reduction_reject_cross_device_dispatch,
    seam_contracts::overlapping_writable_layouts_fail_before_mutation,
    seam_contracts::elementwise_and_scan_match_value_oracles,
    seam_contracts::invalid_external_expression_is_a_typed_preparation_error,
    seam_contracts::invalid_external_combine_is_a_typed_preparation_error,
    seam_contracts::full_reduction_rejects_foreign_buffers_before_mutation,
    sort_contracts::wgpu_satisfies_the_sort_contract,
    #[cfg(feature = "sparse")]
    sparse_contracts::wgpu_satisfies_the_sparse_operator_contract,
    split_contracts::wgpu_satisfies_the_split_contract,
    stack_contracts::wgpu_satisfies_the_stack_contract,
    stateful_update_contracts::wgpu_satisfies_the_stateful_update_contract,
    stateful_update_contracts::wgpu_stateful_update_respects_precision_capabilities,
    stateful_update_contracts::foreign_device_buffers_fail_before_mutation,
    staggered_contracts::wgpu_satisfies_the_staggered_contract,
    staggered3d::staggered_gradient_matches_cpu_on_every_axis,
    staggered3d::staggered_divergence_matches_cpu_on_every_axis,
    staggered3d::staggered_high_order_matches_cpu,
    staggered3d::a_field_constant_along_the_axis_has_no_device_gradient,
    staggered3d::the_device_pair_is_a_negative_adjoint,
    staggered3d::a_grid_thinner_than_the_stencil_is_rejected,
    staggered3d::storage_length_mismatch_is_rejected_before_launch,
    stencil_contracts::wgpu_satisfies_the_stencil_contract,
    topk_contracts::wgpu_satisfies_the_topk_contract,
    stencil_laplacian::laplacian_minimum_grid_matches_cpu_reference,
    stencil_laplacian::laplacian_dirichlet_matches_cpu_reference,
    stencil_laplacian::laplacian_neumann_matches_cpu_reference,
    stencil_laplacian::laplacian_periodic_matches_cpu_reference,
    stencil_laplacian::laplacian_non_square_2x3_matches_cpu_reference,
    stencil_laplacian::laplacian_non_square_3x2_matches_cpu_reference,
    stencil_laplacian::laplacian_large_dirichlet_16x16_matches_cpu_reference,
    stencil_laplacian::laplacian_large_periodic_16x16_matches_cpu_reference,
    stencil_laplacian::laplacian_storage_length_mismatch_is_rejected_before_launch,
    strided::strided_add_transposed_input_matches_cpu,
    strided::strided_broadcast_inputs_match_cpu,
    strided::strided_offset_output_writes_only_selected_region,
    strided::strided_rejects_aliasing_output_and_short_buffers,
    strided::strided_rank3_batched_matches_cpu,
    strided::strided_rank8_matches_cpu,
    strided::strided_unary_transposed_matches_cpu,
    strided::strided_unary_broadcasts_input_to_output_shape,
    strided::strided_scalar_matches_binary_broadcast_semantics,
    strided::non_default_block_width_produces_identical_results,
    tile_contracts::wgpu_satisfies_the_tile_contract,
    transfer_contracts::wgpu_satisfies_the_transfer_contract,
    triangular_contracts::wgpu_satisfies_the_triangular_contract,
    triangular_contracts::oversized_storage_binding_fails_before_output_mutation,
    triangular_contracts::unsupported_workgroup_width_fails_before_output_mutation,
    typed_elementwise_contracts::wgpu_satisfies_the_typed_elementwise_contract,
    typed_elementwise::typed_comparisons_are_exact_indicators_for_unsigned_operands,
    typed_elementwise::typed_comparisons_order_signed_operands_by_sign,
    typed_elementwise::typed_comparisons_are_exact_indicators_for_finite_floats,
    typed_elementwise::typed_comparison_into_writes_caller_storage_and_matches_allocating_form,
    typed_elementwise::typed_comparison_rejects_length_mismatch,
    typed_elementwise::typed_comparison_strided_into_respects_source_strides,
    typed_elementwise::typed_comparison_strided_broadcasts_into_dense_output,
    volume_ray_integral::uniform_field_integrates_to_value_times_chord,
    volume_ray_integral::affine_field_is_integrated_exactly_by_midpoint,
    volume_ray_integral::step_size_does_not_change_a_uniform_integral,
    volume_ray_integral::oblique_ray_matches_cpu_reference,
    wgpu_reexport::provider_exports_wgpu_abi_types,
    where_contracts::wgpu_satisfies_the_where_contract,
    slab_and_batch_contracts::coalesced_batch_raw_chain_and_clear_zero,
    slab_and_batch_contracts::slab_pool_safety_odd_f16_reduction_and_copy,
    h2_kernels_contracts::gemv_f16_vec8_parity_and_fallbacks,
    h2_kernels_contracts::arg_reduce_two_stage_parity_and_tie_break,
    h2_kernels_contracts::attention_backward_row_dot_parity,
    h2_kernels_contracts::rms_norm_offset_parity,
    h2_kernels_contracts::flash_decode_parity_splitk_window_sink_and_paged,
    slab_and_batch_contracts::direct_elementwise_owner_double_recycle_and_2049_batch,
    slab_and_batch_contracts::batch_uniform_arena_multi_op_parity_vs_unbatched,
    slab_and_batch_contracts::batch_uniform_arena_overflow_auto_flushes_without_corruption,
    slab_and_batch_contracts::batch_uniform_arena_consecutive_batches_no_clobbering,
    slab_and_batch_contracts::bind_group_cache_hits_invalidation_and_prepared_isolation,
    h2_kernels_contracts::h2_review_edge_regressions,
    rmw_and_scatter_unchecked_contracts::scatter_add_into_unchecked_parity_padding_oob_and_batch,
    rmw_and_scatter_unchecked_contracts::copy_strided_into_preserves_outside_and_rejects_aliases,
    rmw_and_scatter_unchecked_contracts::binary_update_inplace_into_rmw_preserves_outside_and_rejects_aliases,
    tiled_gemm_and_cache_contracts::tiled_matmul_sizes_strides_offsets_f32_and_f16,
    tiled_gemm_and_cache_contracts::tiled_batched_matmul_broadcast_offsets_and_f16,
    tiled_gemm_and_cache_contracts::matmul_rejects_missing_f16_and_grid_limits,
    tiled_gemm_and_cache_contracts::stateful_update_and_strided_bind_group_cache_hits,
    challenger_cycle11_contracts::challenger_tiled_matmul_and_batched_boundary_poison,
    challenger_cycle11_contracts::challenger_rmw_copy_strided_and_scatter_unchecked_poison,
    challenger_cycle11_contracts::challenger_cache_arena_bind_group_lifecycle_stress,
);

// The registration inventory partitions into disjoint sets: 192 unconditional
// cases, 44 decomposition-only cases, two sparse-only cases, and three cases
// enabled by either optional feature. Native-precision capability/rejection
// contracts belong to the unconditional set. These cardinalities retain the
// independent migration guard for every feature combination.
pub(crate) const EXPECTED_CONTRACT_CASES: usize =
    192 + if cfg!(feature = "decomposition") {
        44
    } else {
        0
    } + if cfg!(feature = "sparse") { 2 } else { 0 }
        + if cfg!(any(feature = "decomposition", feature = "sparse")) {
            3
        } else {
            0
        };
