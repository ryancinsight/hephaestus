//! Error-function expressions.

use super::super::UnaryExpr;
use super::super::{ErfOp, ErfcOp};
use crate::domain::dialect::{CudaC, Wgsl};

// WGSL has no `erf` builtin. Abramowitz & Stegun 7.1.26 has an absolute error of
// 1.5e-7 and subtracts two values near 1 as `x` goes to 0, so its relative error
// grows without limit there: `erf(1e-7)` read back 0. Below `|x| = 0.5` the
// spelling selects the odd Taylor series through `x^11` instead, a pure
// polynomial with no subtraction to cancel (the `expm1` precedent). Its
// truncation is 2e-9 relative at 0.5; an f32 sweep of the exact operations
// peaks at 1.5e-7. The arm above 0.5 keeps the bits of the old rendering.
macro_rules! wgsl_erf_series {
    () => {
        concat!(
            "(x) * (1.1283791670955126 + ((x) * (x)) * (-0.37612638903183754 + ",
            "((x) * (x)) * (0.11283791670955126 + ((x) * (x)) * (-0.026866170645131252 + ",
            "((x) * (x)) * (0.005223977625442188 + ((x) * (x)) * -0.0008548327023450852)))))"
        )
    };
}

macro_rules! wgsl_erf_expr {
    () => {
        concat!(
            "select((sign((x)) * (1.0 - (((((1.061405429 * (1.0 / (1.0 + 0.3275911 * abs((x)))) - 1.453152027) * (1.0 / (1.0 + 0.3275911 * abs((x)))) + 1.421413741) * (1.0 / (1.0 + 0.3275911 * abs((x)))) - 0.284496736) * (1.0 / (1.0 + 0.3275911 * abs((x)))) + 0.254829592) * (1.0 / (1.0 + 0.3275911 * abs((x))))) * exp(-((x)) * ((x)))))",
            ", ",
            wgsl_erf_series!(),
            ", abs(x) < 0.5)"
        )
    };
}

macro_rules! wgsl_erfc_expr {
    () => {
        concat!(
            "select((2.0 - ",
            wgsl_erfc_nr_pos!("(abs(x))"),
            "), ",
            wgsl_erfc_nr_pos!("(abs(x))"),
            ", (x) >= 0.0)"
        )
    };
}

// Both arms are f32-graded, and WGSL offers no f64 `exp`, so the WGSL spelling
// reports `SUPPORTS_F64 = false` per the select precedent.
impl UnaryExpr<Wgsl> for ErfOp {
    const EXPR: &'static str = wgsl_erf_expr!();
    const SUPPORTS_F64: bool = false;
}
impl UnaryExpr<CudaC> for ErfOp {
    const EXPR: &'static str = "erf(x)";
}
impl UnaryExpr<Wgsl> for ErfcOp {
    const EXPR: &'static str = wgsl_erfc_expr!();
}
impl UnaryExpr<CudaC> for ErfcOp {
    const EXPR: &'static str = "erfc(x)";
}
