//! Accuracy sweep for [`ErfOp`](hephaestus_core::ErfOp).
//!
//! `erf(x)` nears `2x/sqrt(pi)` as `x` goes to 0, so only relative error shows
//! a form that loses it. The old WGSL rendering computed `1 - p(t) exp(-x^2)`
//! there and cancelled: 1.7% off at `1e-5` and exactly 0 at `1e-7` (#604). The
//! sweep covers the small arguments logarithmically, the switch between the two
//! WGSL arms at `|x| = 0.5`, and the saturated range.

use hephaestus_core::{ComputeDevice, DialectScalar, ElementwiseOps, ErfOp, UnaryExpr};

use super::{SweepDialect, assert_unary_sweep_within, sweep_inputs, without_subnormals};

/// 4096 points over `[-4, 4]` with the arm switch and its neighbours, and both
/// signs of 2^-n for every normal `n`.
fn inputs() -> Vec<f32> {
    let below_switch = f32::from_bits(0.5_f32.to_bits() - 1);
    let mut inputs = sweep_inputs(
        -4.0,
        4.0,
        4096,
        &[
            0.5,
            -0.5,
            below_switch,
            -below_switch,
            1.0e-5, // 1.7% relative error under the old form
            1.0e-7, // read back 0 under the old form
            0.0,    // +0 (the builder adds -0)
        ],
    );
    inputs.extend((1..=126).flat_map(|n| [2.0_f32.powi(-n), -2.0_f32.powi(-n)]));
    inputs
}

/// Sweep [`ErfOp`](hephaestus_core::ErfOp) on one backend.
///
/// Bounds: CUDA `3` ULP (`erff` at `2` in the Programming Guide table, whose
/// maxima come from non-exhaustive tests); HIP `4` ULP (no HIP-published `erff`
/// row was found, so any excess on hardware CI is a finding); WGSL `16` ULP. On
/// WGSL the series arm stays within `3` ULP. The arm above `0.5` returns values
/// of at least `0.52`, whose ULP is `6e-8`: the form's published `1.5e-7` is
/// `2.5` ULP, and the subtracted term, at most `0.48`, carries the `2.5` ULP
/// division and the `3 + 2x^2` ULP `exp` of the WGSL table at up to its own
/// size, about `10` more.
pub fn assert_erf_sweep<D, E>(device: &D, ops: &E, dialect: SweepDialect)
where
    D: ComputeDevice,
    E: ElementwiseOps<D, f32>,
    f32: DialectScalar<E::Dialect>,
    ErfOp: UnaryExpr<E::Dialect>,
{
    dialect.check::<E::Dialect>();
    let max_ulp = match dialect {
        SweepDialect::CudaC => 3.0,
        SweepDialect::HipC => 4.0,
        SweepDialect::Wgsl => 16.0,
    };
    let mut inputs = inputs();
    if dialect == SweepDialect::Wgsl {
        // WGSL permits flushing subnormals.
        inputs = without_subnormals(&inputs);
    }
    assert_unary_sweep_within::<D, E, ErfOp>(device, ops, "erf", &inputs, max_ulp);
}
