//! The forward preflight: operand finiteness, then weight arithmetic.

use core::num::NonZeroUsize;

use hephaestus_core::{AttentionForwardOperands, AttentionPlan, AttentionSemanticStatus};
use leto::ArrayView;

use super::read::{all_finite, attention_score, attention_score_slices, contiguous_row3, is_kept};
use crate::HostBuffer;

const _: () = {
    assert!(
        AttentionSemanticStatus::NonFiniteQuery.code()
            < AttentionSemanticStatus::NonFiniteKey.code()
    );
    assert!(
        AttentionSemanticStatus::NonFiniteKey.code()
            < AttentionSemanticStatus::NonFiniteValue.code()
    );
    assert!(
        AttentionSemanticStatus::NonFiniteValue.code()
            < AttentionSemanticStatus::NonFiniteKeep.code()
    );
    assert!(
        AttentionSemanticStatus::NonFiniteKeep.code()
            < AttentionSemanticStatus::NonFiniteWeightsArithmetic.code()
    );
};

/// Illegal-aliasing predicate mirroring `hephaestus-wgpu`'s
/// `application/attention/resources.rs::forward_aliases`.
pub(super) fn forward_aliases(
    operands: &AttentionForwardOperands<'_, HostBuffer<f32>, f32>,
) -> bool {
    let reads = [
        operands.query.buffer,
        operands.key.buffer,
        operands.value.buffer,
    ];
    let mask = operands.mask.grouped_keep().map(|keep| keep.view().buffer);
    operands.output.buffer.aliases(operands.weights.buffer)
        || [operands.output.buffer, operands.weights.buffer]
            .into_iter()
            .any(|target| {
                reads.into_iter().any(|read| target.aliases(read))
                    || mask.is_some_and(|mask| target.aliases(mask))
            })
}

/// Recompute `hephaestus-wgpu`'s five forward preflight kernels and reduce
/// them to their minimum, exactly as their shared `atomicMin` status word
/// does.
///
/// Checks run in strictly ascending `AttentionSemanticStatus` code order
/// (compile-time asserted above), so the first failure is guaranteed to be the
/// global minimum and skips later operand scans and O(B*Q*K*D) score arithmetic.
pub(super) fn forward_preflight_status(
    query: &ArrayView<'_, f32, 3>,
    key: &ArrayView<'_, f32, 3>,
    value: &ArrayView<'_, f32, 3>,
    grouped: Option<(ArrayView<'_, f32, 2>, NonZeroUsize)>,
    causal: bool,
    plan: AttentionPlan,
    scale: f32,
) -> u32 {
    if !all_finite(query) {
        return AttentionSemanticStatus::NonFiniteQuery.code();
    }
    if !all_finite(key) {
        return AttentionSemanticStatus::NonFiniteKey.code();
    }
    if !all_finite(value) {
        return AttentionSemanticStatus::NonFiniteValue.code();
    }
    if let Some((view, _)) = grouped
        && !all_finite(&view)
    {
        return AttentionSemanticStatus::NonFiniteKeep.code();
    }
    forward_arithmetic_status(query, key, grouped, causal, plan, scale)
}

/// Recompute `hephaestus-wgpu`'s `forward_arithmetic_preflight_shader`.
fn forward_arithmetic_status(
    query: &ArrayView<'_, f32, 3>,
    key: &ArrayView<'_, f32, 3>,
    grouped: Option<(ArrayView<'_, f32, 2>, NonZeroUsize)>,
    causal: bool,
    plan: AttentionPlan,
    scale: f32,
) -> u32 {
    let nonfinite_code = AttentionSemanticStatus::NonFiniteWeightsArithmetic.code();
    let contiguous_qk = query.as_slice().zip(key.as_slice());
    // Reuse one thread-local scratch buffer across all `(batch, query_index)`
    // lanes so pass 2 consumes the exact kept scores computed in pass 1 without
    // per-call heap allocations or recomputing the O(key_feature) dot products.
    thread_local! {
        static SCORE_POOL: mnemosyne_arena::ScratchPool<f32> =
            const { mnemosyne_arena::ScratchPool::new() };
    }
    SCORE_POOL.with(|pool| {
        pool.with_scratch(plan.key_sequence, |scratch| {
            let kept_scores = &mut scratch[..plan.key_sequence];
            for batch in 0..plan.batch {
                for query_index in 0..plan.query_sequence {
                    let mut maximum = f32::MIN;
                    let mut kept_len = 0usize;
                    let q_row = contiguous_qk.map(|(q_slice, _)| {
                        contiguous_row3(
                            q_slice,
                            plan.query_sequence,
                            plan.key_feature,
                            batch,
                            query_index,
                        )
                    });
                    for key_index in 0..plan.key_sequence {
                        if !is_kept(grouped, causal, batch, query_index, key_index) {
                            continue;
                        }
                        let (score, nonfinite) =
                            if let (Some(q_row), Some((_, k_slice))) = (q_row, contiguous_qk) {
                                let k_row = contiguous_row3(
                                    k_slice,
                                    plan.key_sequence,
                                    plan.key_feature,
                                    batch,
                                    key_index,
                                );
                                attention_score_slices(q_row, k_row, scale)
                            } else {
                                attention_score(
                                    query,
                                    key,
                                    batch,
                                    query_index,
                                    key_index,
                                    plan.key_feature,
                                    scale,
                                )
                            };
                        if nonfinite {
                            return nonfinite_code;
                        }
                        if score > maximum {
                            maximum = score;
                        }
                        kept_scores[kept_len] = score;
                        kept_len += 1;
                    }
                    if kept_len == 0 {
                        continue;
                    }
                    let mut denominator = 0.0_f32;
                    for &score in &kept_scores[..kept_len] {
                        denominator += (score - maximum).exp();
                        if !denominator.is_finite() {
                            return nonfinite_code;
                        }
                    }
                }
            }
            u32::MAX
        })
    })
}
