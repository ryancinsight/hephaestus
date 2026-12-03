use eunomia::Zeroable;

use super::*;
use crate::{Adam, StatefulUpdateRule, Wgsl};

fn assert_invalid<T>(result: Result<T>, expected: &str) {
    match result {
        Err(HephaestusError::InvalidConfiguration { message }) => {
            assert_eq!(message, expected)
        }
        Err(error) => panic!("expected InvalidConfiguration({expected:?}), got {error}"),
        Ok(_) => panic!("expected InvalidConfiguration({expected:?}), got success"),
    }
}

#[test]
fn rejects_zeroed_adam_parameter_block() {
    let parameters = AdamParameters::<f32>::zeroed();
    assert!(<Adam as StatefulUpdateRule<Wgsl>>::validate_parameters(&parameters).is_err());
}

#[test]
fn adam_bias_correction_matches_closed_form() {
    let parameters = AdamParameters::<f32>::new(0.01, 0.9, 0.999, 1.0e-8, 3)
        .expect("analytically valid Adam parameters");
    // eunomia `powi` squares (b^3 is b*(b*b)), unlike std; spell that order.
    assert_eq!(
        parameters.bias_correction_one,
        1.0 - 0.9_f32 * (0.9_f32 * 0.9_f32)
    );
    assert_eq!(
        parameters.bias_correction_two,
        1.0 - 0.999_f32 * (0.999_f32 * 0.999_f32)
    );
}

#[test]
fn rejects_nonfinite_and_out_of_domain_parameters() {
    assert_invalid(
        SgdParameters::<f32>::new(f32::NAN, 0.0),
        "SGD parameter learning_rate must be finite, got NaN",
    );
    assert_invalid(
        SgdParameters::<f32>::new(0.1, 1.0),
        "SGD momentum must lie in [0, 1)",
    );
    assert_invalid(
        AdamParameters::<f32>::new(-0.1, 0.9, 0.999, 1.0e-8, 1),
        "Adam parameter learning_rate must be nonnegative, got -0.1",
    );
    assert_invalid(
        RmsPropParameters::<f32>::new(0.1, 1.0, 1.0e-8),
        "RMSProp alpha must lie in [0, 1) and epsilon must be positive",
    );
    assert_invalid(
        AdaGradParameters::<f32>::new(0.1, 0.0),
        "AdaGrad epsilon must be positive",
    );
    assert_invalid(
        AdamWParameters::<f32>::new(0.1, 0.9, 0.999, 1.0e-8, -0.1, 1),
        "AdamW parameter weight_decay must be nonnegative, got -0.1",
    );
}

fn assert_learning_rate_domain<T: crate::UpdateWidth>() {
    for rate in [0.0, -0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let lr = T::from_f32(rate);
        let beta = T::from_f32(0.9);
        let eps = T::from_f32(1.0e-8);
        let results = [
            SgdParameters::<T>::new(lr, beta).map(|_| ()),
            AdamParameters::<T>::new(lr, beta, T::from_f32(0.999), eps, 1).map(|_| ()),
            AdamWParameters::<T>::new(lr, beta, T::from_f32(0.999), eps, T::from_f32(0.01), 1)
                .map(|_| ()),
            RmsPropParameters::<T>::new(lr, beta, eps).map(|_| ()),
            AdaGradParameters::<T>::new(lr, eps).map(|_| ()),
        ];
        for result in results {
            if rate == 0.0 {
                result.expect("zero learning rate");
            } else {
                assert!(matches!(
                    result,
                    Err(HephaestusError::InvalidConfiguration { .. })
                ));
            }
        }
    }
}

#[test]
fn all_rules_accept_zero_and_reject_negative_or_nonfinite_rates() {
    assert_learning_rate_domain::<f32>();
    assert_learning_rate_domain::<f64>();
}

#[test]
fn f64_bias_correction_matches_closed_form() {
    let parameters = AdamParameters::<f64>::new(0.01, 0.9, 0.999, 1.0e-8, 3)
        .expect("analytically valid f64 Adam parameters");
    // eunomia `powi` squares (b^3 is b*(b*b)), unlike std; spell that order.
    assert_eq!(
        parameters.bias_correction_one,
        1.0 - 0.9_f64 * (0.9_f64 * 0.9_f64)
    );
    assert_eq!(
        parameters.bias_correction_two,
        1.0 - 0.999_f64 * (0.999_f64 * 0.999_f64)
    );
}

#[test]
fn f64_rejects_nonfinite_and_out_of_domain_parameters() {
    assert_invalid(
        SgdParameters::<f64>::new(f64::NAN, 0.0),
        "SGD parameter learning_rate must be finite, got NaN",
    );
    assert_invalid(
        SgdParameters::<f64>::new(0.1, 1.0),
        "SGD momentum must lie in [0, 1)",
    );
    assert_invalid(
        AdamParameters::<f64>::new(-0.1, 0.9, 0.999, 1.0e-8, 1),
        "Adam parameter learning_rate must be nonnegative, got -0.1",
    );
    assert_invalid(
        RmsPropParameters::<f64>::new(0.1, 1.0, 1.0e-8),
        "RMSProp alpha must lie in [0, 1) and epsilon must be positive",
    );
    assert_invalid(
        AdaGradParameters::<f64>::new(0.1, 0.0),
        "AdaGrad epsilon must be positive",
    );
    assert_invalid(
        AdamWParameters::<f64>::new(0.1, 0.9, 0.999, 1.0e-8, -0.1, 1),
        "AdamW parameter weight_decay must be nonnegative, got -0.1",
    );
}

#[test]
fn f64_rejects_zeroed_adam_parameter_block() {
    let parameters = AdamParameters::<f64>::zeroed();
    assert!(<Adam as StatefulUpdateRule<Wgsl>>::validate_parameters(&parameters).is_err());
}
