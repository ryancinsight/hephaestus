//! Contract clauses for device-neutral volume ray line integrals.
//!
//! Each clause is generic over the device and the seam, so every backend runs
//! the same assertions against analytical oracles: a uniform field integrates
//! to `value × chord length`, midpoint sampling integrates an affine field
//! exactly, a uniform integral is step-size independent, a ray missing
//! the volume integrates to zero, the integral is in world units for a
//! direction of any non-zero length over the ray from its origin, and the box
//! is closed, so rays along its faces, edges and corners integrate in full.
//!
//! ## Tolerance derivation
//!
//! The march accumulates at most `chord / step = 16 / 0.125 = 128` terms of
//! magnitude ≤ `0.5`. Naive `f32` summation error is bounded by
//! `n · ε · Σ|terms| ≈ 128 · 1.2e-7 · 4 ≈ 6e-5`; the assertions use `1e-4`,
//! under twice that bound. The miss oracle is exact: no step samples the
//! volume, so the accumulator never leaves zero. The non-unit-direction and
//! inside-origin cases march no more terms than the fine step-dependence
//! case, so the same bound covers them.

use aequitas::systems::si::quantities::Length;
use hephaestus_core::test_support::assert_rejects;
use hephaestus_core::{ComputeDevice, FieldGeometry, RAY_STRIDE, RayIntegralOps};

/// Absolute bound derived above from the deepest march in these clauses.
const SUM_BOUND: f32 = 1e-4;

/// 9x5x5 field, spacing 2: an 18x10x10 world-unit volume at the origin.
fn geometry() -> FieldGeometry {
    FieldGeometry::new(
        [9, 5, 5],
        [Length::from_base(0.0); 3],
        [Length::from_base(2.0); 3],
    )
    .expect("geometry")
}

/// Build the row-major host field from an index function.
fn build_field(f: impl Fn(u32, u32, u32) -> f32) -> Vec<f32> {
    build_field_on(geometry(), f)
}

/// Build the row-major host field of `g` from an index function.
fn build_field_on(g: FieldGeometry, f: impl Fn(u32, u32, u32) -> f32) -> Vec<f32> {
    let mut host = Vec::new();
    for ix in 0..g.dims()[0] {
        for iy in 0..g.dims()[1] {
            for iz in 0..g.dims()[2] {
                host.push(f(ix, iy, iz));
            }
        }
    }
    host
}

/// Integrate `rays` over `host_field` with `step`, returning one value per ray.
fn run<D, R>(device: &D, ops: &R, host_field: &[f32], rays: &[f32], step: f32) -> Vec<f32>
where
    D: ComputeDevice,
    R: RayIntegralOps<D>,
{
    run_on(device, ops, geometry(), host_field, rays, step)
}

/// Integrate `rays` over `host_field` on `geometry` with `step`.
fn run_on<D, R>(
    device: &D,
    ops: &R,
    geometry: FieldGeometry,
    host_field: &[f32],
    rays: &[f32],
    step: f32,
) -> Vec<f32>
where
    D: ComputeDevice,
    R: RayIntegralOps<D>,
{
    let field = device.upload(host_field).expect("field upload");
    let ray_buf = device.upload(rays).expect("ray upload");
    let n = rays.len() / RAY_STRIDE;
    let out = device.alloc_zeroed::<f32>(n).expect("output alloc");
    ops.ray_line_integrals_into(
        device,
        &field,
        geometry,
        &ray_buf,
        Length::from_base(step),
        &out,
    )
    .expect("ray integral dispatch");
    let mut got = vec![0.0f32; n];
    device.download(&out, &mut got).expect("download");
    got
}

/// Rays along the closed box, #605: the slab test divided by the zero direction
/// component, so a face coordinate formed `0 * inf` and the ray read as a miss.
fn assert_box_is_closed<D, R>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RayIntegralOps<D>,
{
    let name = device.backend_name();
    let uniform = build_field(|_, _, _| 0.25);
    // Every chord is the full 16 along x, or 8 along y or z, of a uniform 0.25.
    for (label, ray, want) in [
        ("y = 0 face", [-10.0, 0.0, 4.0, 1.0, 0.0, 0.0], 4.0),
        ("y = 8 face", [-10.0, 8.0, 4.0, 1.0, 0.0, 0.0], 4.0),
        ("z = 0 face", [-10.0, 4.0, 0.0, 1.0, 0.0, 0.0], 4.0),
        ("x = 16 face", [16.0, -3.0, 4.0, 0.0, 1.0, 0.0], 2.0),
        ("y = 8, z = 8 edge", [-10.0, 8.0, 8.0, 1.0, 0.0, 0.0], 4.0),
        ("x = 0, y = 0 edge", [0.0, 0.0, 20.0, 0.0, 0.0, -1.0], 2.0),
        (
            "origin on the y = 0 face",
            [4.0, 0.0, 4.0, 1.0, 0.0, 0.0],
            3.0,
        ),
        ("negative zero", [-10.0, 0.0, 4.0, 1.0, -0.0, -0.0], 4.0),
        ("just below y = 0", [-10.0, -1e-3, 4.0, 1.0, 0.0, 0.0], 0.0),
        ("just above z = 8", [-10.0, 4.0, 8.001, 1.0, 0.0, 0.0], 0.0),
    ] {
        let got = run(device, ops, &uniform, &ray, 0.5)[0];
        assert!(
            (got - want).abs() < SUM_BOUND,
            "{name}: {label}: integral {got} != {want}"
        );
    }

    // An oblique ray over a field with a different slope on every axis, so a
    // swapped axis fails. From (-2, -1, 1) along (2, 1, 0.5) the box spans
    // t in [1, 9]: a world chord of 8 sqrt(5.25) about the midpoint (8, 4, 3.5),
    // node (4, 2, 1.75), where the field is 0.12875.
    let sloped =
        build_field(|ix, iy, iz| 0.02 + 0.01 * ix as f32 + 0.03 * iy as f32 + 0.005 * iz as f32);
    let got = run(device, ops, &sloped, &[-2.0, -1.0, 1.0, 2.0, 1.0, 0.5], 0.5)[0];
    let want = 0.12875 * 8.0 * 5.25_f32.sqrt();
    assert!(
        (got - want).abs() < SUM_BOUND,
        "{name}: oblique integral {got} != {want}"
    );

    // On this grid the last y node, 2.1 + 4 * 0.1, maps back to node 4.000001,
    // just past the last one: the sample is clamped, not dropped.
    // With 14 nodes a fused 2.1 + 13 * 0.1 is one ULP below the rounded one, so a
    // kernel that computed its own corner would read the ray as outside.
    for (nodes, steps) in [(5, 4.0_f32), (14, 13.0)] {
        let inexact = FieldGeometry::new(
            [9, nodes, nodes],
            [Length::from_base(2.1); 3],
            [Length::from_base(0.1); 3],
        )
        .expect("geometry");
        let last = 2.1_f32 + steps * 0.1;
        assert!(
            inexact
                .far_corner()
                .iter()
                .skip(1)
                .all(|corner| corner.into_base().to_bits() == last.to_bits()),
            "the box ends at its last node"
        );
        let field = build_field_on(inexact, |_, _, _| 2.0);
        let ray = [0.0, last, last, 1.0, 0.0, 0.0];
        let got = run_on(device, ops, inexact, &field, &ray, 0.05)[0];
        assert!(
            (got - 1.6).abs() < SUM_BOUND,
            "{name}: far edge of an inexact grid of {nodes} nodes: integral {got} != 1.6"
        );
    }

    // One node along y: the box is a plane, and only a ray in it has a chord.
    let plane = FieldGeometry::new(
        [9, 1, 5],
        [Length::from_base(0.0); 3],
        [Length::from_base(2.0); 3],
    )
    .expect("geometry");
    let field = build_field_on(plane, |_, _, _| 0.25);
    let rays = [
        -10.0, 0.0, 4.0, 1.0, 0.0, 0.0, // in the plane
        -10.0, 0.5, 4.0, 1.0, 0.0, 0.0, // beside it
        4.0, -5.0, 4.0, 0.0, 1.0, 0.0, // through it
    ];
    let got = run_on(device, ops, plane, &field, &rays, 0.5);
    assert!(
        (got[0] - 4.0).abs() < SUM_BOUND,
        "{name}: in-plane integral {} != 4.0",
        got[0]
    );
    assert_eq!(got[1..], [0.0, 0.0], "{name}: rays off a single-node plane");
}

/// Run every ray-integral clause against one backend.
///
/// # Panics
///
/// Panics with the violated clause when the backend does not satisfy the
/// contract. Backends call this from a test that has already acquired a
/// device.
pub fn assert_ray_integral_contract<D, R>(device: &D, ops: &R)
where
    D: ComputeDevice,
    R: RayIntegralOps<D>,
{
    let name = device.backend_name();

    // Uniform field: a +x ray through the middle has chord 16, so the
    // integral is 0.25 · 16 = 4; a ray far outside in y never samples the
    // volume and stays exactly zero.
    let uniform = build_field(|_, _, _| 0.25);
    let rays = [
        -10.0, 4.0, 4.0, 1.0, 0.0, 0.0, // hit
        -10.0, 100.0, 4.0, 1.0, 0.0, 0.0, // miss
    ];
    let got = run(device, ops, &uniform, &rays, 0.5);
    assert!(
        (got[0] - 4.0).abs() < SUM_BOUND,
        "{name}: uniform chord integral {} != 4.0",
        got[0]
    );
    assert_eq!(got[1], 0.0, "{name}: a missing ray must integrate to 0");

    // Affine field f(x) = 0.005·x + 0.02 along the chord:
    // ∫₀¹⁶ f dx = 0.005·128 + 0.02·16 = 0.96, and midpoint sampling is exact
    // for affine integrands, so only summation error remains.
    let affine = build_field(|ix, _, _| 0.01 * ix as f32 + 0.02);
    let rays = [-10.0, 4.0, 4.0, 1.0, 0.0, 0.0];
    let got = run(device, ops, &affine, &rays, 1.0);
    assert!(
        (got[0] - 0.96).abs() < SUM_BOUND,
        "{name}: affine midpoint integral {} != 0.96",
        got[0]
    );

    // A uniform integral is independent of the step size.
    let coarse = run(device, ops, &uniform, &rays, 8.0)[0];
    let fine = run(device, ops, &uniform, &rays, 0.125)[0];
    assert!(
        (coarse - fine).abs() < SUM_BOUND,
        "{name}: step dependence: {coarse} vs {fine}"
    );

    // World units for a non-unit direction: doubling the direction halves
    // the parameter chord but the world chord stays 16, so the integral
    // stays 0.25 · 16 = 4.
    let rays = [-10.0, 4.0, 4.0, 2.0, 0.0, 0.0];
    let got = run(device, ops, &uniform, &rays, 0.5);
    assert!(
        (got[0] - 4.0).abs() < SUM_BOUND,
        "{name}: non-unit direction integral {} != 4.0",
        got[0]
    );

    // The domain is the ray from its origin: a ray starting at x = 4
    // inside the volume integrates t in [0, 12] (world chord 12), not the
    // whole line (chord 16), so the integral is 0.25 · 12 = 3. A ray
    // pointing away from the volume integrates nothing behind its origin,
    // and a zero direction carries no world direction at all.
    let rays = [
        4.0, 4.0, 4.0, 1.0, 0.0, 0.0, // inside origin
        -10.0, 4.0, 4.0, -1.0, 0.0, 0.0, // backward
        4.0, 4.0, 4.0, 0.0, 0.0, 0.0, // zero direction
    ];
    let got = run(device, ops, &uniform, &rays, 0.5);
    assert!(
        (got[0] - 3.0).abs() < SUM_BOUND,
        "{name}: inside-origin integral {} != 3.0",
        got[0]
    );
    assert_eq!(got[1], 0.0, "{name}: a backward ray must integrate to 0");
    assert_eq!(got[2], 0.0, "{name}: a zero direction must integrate to 0");

    assert_box_is_closed(device, ops);

    // An output shorter than the ray count is rejected and untouched.
    let field = device.upload(&uniform).expect("field upload");
    let two_rays = device
        .upload(&[
            -10.0f32, 4.0, 4.0, 1.0, 0.0, 0.0, -10.0, 4.0, 4.0, 1.0, 0.0, 0.0,
        ])
        .expect("ray upload");
    let short_out = device.upload(&[9.0f32]).expect("output upload");
    let result = ops.ray_line_integrals_into(
        device,
        &field,
        geometry(),
        &two_rays,
        Length::from_base(0.5),
        &short_out,
    );
    assert_rejects(
        &result,
        "host length 12 does not match device buffer length 6",
    );
    let mut got = [0.0f32; 1];
    device.download(&short_out, &mut got).expect("download");
    assert_eq!(
        got,
        [9.0],
        "{name}: a rejected dispatch must not touch the output"
    );
}
