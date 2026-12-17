//! Host instantiation of the shared ray-integral clause, plus the
//! host-specific cases it does not reach.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use hephaestus_conformance::assert_ray_integral_contract;
use hephaestus_core::{ComputeDevice, FieldGeometry, HephaestusError, RayIntegralOps};
use hephaestus_host::{HostDevice, HostRayIntegralOps};

fn geometry() -> FieldGeometry {
    FieldGeometry::new(
        [3, 3, 3],
        [Length::from_base(0.0); 3],
        [Length::from_base(1.0); 3],
    )
    .expect("geometry")
}

fn step(metres: f32) -> Length<f32> {
    Length::from_base(metres)
}

#[test]
fn host_satisfies_the_ray_integral_contract() {
    assert_ray_integral_contract(&HostDevice::new(), &HostRayIntegralOps);
}

/// A diagonal ray through a uniform field integrates to the value times the
/// chord `2·sqrt(3)`. The 14 midpoint samples of 0.5 sum exactly, so the
/// error is the chord's own rounding (the unit direction, the slab products,
/// the segment division) and the final multiply: a few ULPs, bounded by 8ε.
#[test]
fn a_diagonal_chord_through_a_uniform_field_integrates_to_its_length() {
    let device = HostDevice::new();
    let field = device.upload(&[0.5f32; 27]).expect("field");
    let unit = 1.0 / 3.0f32.sqrt();
    let rays = device
        .upload(&[-1.0f32, -1.0, -1.0, unit, unit, unit])
        .expect("rays");
    let out = device.alloc_zeroed::<f32>(1).expect("out");
    HostRayIntegralOps
        .ray_line_integrals_into(&device, &field, geometry(), &rays, step(0.25), &out)
        .expect("integrate");
    let mut got = [0.0f32; 1];
    device.download(&out, &mut got).expect("download");
    let expected = 0.5 * 2.0 * 3.0f32.sqrt();
    assert!(
        (got[0] - expected).abs() <= 8.0 * f32::EPSILON * expected,
        "{} != {expected}",
        got[0]
    );
}

#[test]
fn an_output_aliasing_the_field_is_rejected() {
    let device = HostDevice::new();
    let field = device.upload(&[0.5f32; 27]).expect("field");
    let rays = device
        .upload(&[-1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0])
        .expect("rays");
    let error = HostRayIntegralOps
        .ray_line_integrals_into(
            &device,
            &field,
            geometry(),
            &rays,
            step(0.5),
            &field.clone(),
        )
        .expect_err("aliased output must be rejected");
    assert!(
        matches!(error, HephaestusError::DispatchFailed { .. }),
        "{error:?}"
    );
}

#[test]
fn typed_millimetre_inputs_match_the_metre_integral() {
    let origin = [
        Length::from_unit::<Millimeter>(0.0),
        Length::from_unit::<Millimeter>(-500.0),
        Length::from_unit::<Millimeter>(250.0),
    ];
    let spacing = [Length::from_unit::<Millimeter>(1000.0); 3];
    let step_mm = Length::from_unit::<Millimeter>(250.0);
    let millimetres = FieldGeometry::new([3, 3, 3], origin, spacing).expect("millimetre geometry");
    let metres = FieldGeometry::new(
        [3, 3, 3],
        origin.map(|length| Length::from_base(length.into_base())),
        spacing.map(|length| Length::from_base(length.into_base())),
    )
    .expect("metre geometry");
    let step_m = Length::from_base(step_mm.into_base());

    let origin_m = origin.map(Length::into_base);
    let spacing_m = spacing.map(Length::into_base);
    let device = HostDevice::new();
    let field = device.upload(&[0.5f32; 27]).expect("field");
    // Start one pitch before the node box and march through it along x.
    let rays = device
        .upload(&[
            origin_m[0] - spacing_m[0],
            origin_m[1] + spacing_m[1],
            origin_m[2] + spacing_m[2],
            1.0,
            0.0,
            0.0,
        ])
        .expect("rays");
    let out_m = device.alloc_zeroed::<f32>(1).expect("metre output");
    let out_mm = device.alloc_zeroed::<f32>(1).expect("millimetre output");
    HostRayIntegralOps
        .ray_line_integrals_into(&device, &field, metres, &rays, step_m, &out_m)
        .expect("metre integral");
    HostRayIntegralOps
        .ray_line_integrals_into(&device, &field, millimetres, &rays, step_mm, &out_mm)
        .expect("millimetre integral");
    let mut metre_value = [0.0_f32];
    let mut millimetre_value = [0.0_f32];
    device
        .download(&out_m, &mut metre_value)
        .expect("metre download");
    device
        .download(&out_mm, &mut millimetre_value)
        .expect("millimetre download");
    assert_eq!(metre_value[0].to_bits(), millimetre_value[0].to_bits());
    assert!(metre_value[0].is_finite() && metre_value[0] > 0.0);
}
