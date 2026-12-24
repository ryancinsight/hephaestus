//! Backend-neutral contracts for volume ray-integral dispatch.

use aequitas::systems::si::quantities::Length;

use crate::domain::device::ComputeDevice;
use crate::{HephaestusError, Result};

/// Number of `f32` lanes per packed ray (`origin.xyz`, then `direction.xyz`).
pub const RAY_STRIDE: usize = 6;

/// Device parameter lanes: counts, origin metres, spacing metres, step metres.
const PARAMETER_LANES: usize = 11;

/// World-space description of a C-contiguous `(x, y, z)` sampled field.
///
/// The flattened element index is `(ix * ny + iy) * nz + iz`; node `i` is at
/// `origin + i * spacing` on each axis. Spacing and origin are validated by
/// [`FieldGeometry::new`] and again by [`validate_ray_line_integrals`] before
/// a backend launches a kernel. Both quantities are reduced once to metres at
/// construction; the device parameter block stays plain `f32` (ADR 0011).
///
/// ```
/// use aequitas::systems::si::{quantities::Length, units::Meter};
/// use hephaestus_core::FieldGeometry;
///
/// let geometry = FieldGeometry::new(
///     [2, 3, 4],
///     [Length::from_unit::<Meter>(0.0); 3],
///     [Length::from_unit::<Meter>(1.0); 3],
/// )
/// .expect("geometry");
/// assert_eq!(geometry.dims(), [2, 3, 4]);
/// assert_eq!(geometry.spacing()[0].into_base(), 1.0);
/// ```
///
/// A raw `f32` triple is not a length, and the fields are private, so the old
/// struct literal does not compile:
///
/// ```compile_fail
/// use hephaestus_core::FieldGeometry;
/// let _ = FieldGeometry {
///     dims: [2, 2, 2],
///     origin: [0.0_f32, 0.0, 0.0],
///     spacing: [1.0, 1.0, 1.0],
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldGeometry {
    /// Node counts per axis `[nx, ny, nz]`.
    dims: [u32; 3],
    /// World coordinate of node `(0, 0, 0)`, in metres.
    origin_m: [f32; 3],
    /// Positive node pitch per axis, in metres.
    spacing_m: [f32; 3],
}

impl FieldGeometry {
    /// Build a field geometry from node counts, an origin, and a node pitch.
    ///
    /// Origin and spacing are [`Length`] values in any linear unit and are
    /// stored as metres. Node counts are not checked here: a zero axis is a
    /// dispatch error reported by [`validate_ray_line_integrals`].
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when an origin or
    /// spacing component is non-finite, or when a spacing is not strictly
    /// positive.
    pub fn new(
        dims: [u32; 3],
        origin: [Length<f32>; 3],
        spacing: [Length<f32>; 3],
    ) -> Result<Self> {
        // TODO(aequitas#212): `origin` is a position, not a displacement.
        // `Length` is the closest quantity until an affine length coordinate
        // exists, so an origin/spacing swap still type-checks.
        let origin_m = origin.map(Length::into_base);
        let spacing_m = spacing.map(Length::into_base);
        reject_world_lengths(origin_m, spacing_m)?;
        Ok(Self {
            dims,
            origin_m,
            spacing_m,
        })
    }

    /// Node counts per axis `[nx, ny, nz]`.
    #[must_use]
    pub const fn dims(self) -> [u32; 3] {
        self.dims
    }

    /// World coordinate of node `(0, 0, 0)` on each axis.
    ///
    /// The returned lengths are in metres. See the `aequitas#212` note on
    /// [`Self::new`]: this is a position stored as a displacement length.
    #[must_use]
    pub const fn origin(self) -> [Length<f32>; 3] {
        [
            Length::from_base(self.origin_m[0]),
            Length::from_base(self.origin_m[1]),
            Length::from_base(self.origin_m[2]),
        ]
    }

    /// Positive node pitch on each axis, in metres.
    #[must_use]
    pub const fn spacing(self) -> [Length<f32>; 3] {
        [
            Length::from_base(self.spacing_m[0]),
            Length::from_base(self.spacing_m[1]),
            Length::from_base(self.spacing_m[2]),
        ]
    }

    /// Position of the last node, `origin + (dims - 1) * spacing`, in metres.
    ///
    /// The closed box ends here. Kernels receive these values instead of
    /// computing them: a device compiler may fuse the product and the sum, which
    /// can put the corner one ULP lower and leave a ray along the face outside.
    #[must_use]
    pub fn far_corner(self) -> [Length<f32>; 3] {
        [0, 1, 2].map(|axis| {
            // Counts are below 2^24 once validated, so the conversion is exact.
            let last = self.dims[axis].saturating_sub(1) as f32;
            Length::from_base(self.origin_m[axis] + last * self.spacing_m[axis])
        })
    }

    /// Device parameter lanes for one dispatch.
    ///
    /// Layout: `[nx, ny, nz, n_rays, origin.xyz metres, spacing.xyz metres, step metres]`.
    /// Counts are exact `f32` values only after [`validate_ray_line_integrals`]
    /// has accepted them. The step is read in metres with no second scale.
    #[must_use]
    pub fn parameter_lanes(self, n_rays: usize, step: Length<f32>) -> [f32; PARAMETER_LANES] {
        let step_m = step.into_base();
        [
            self.dims[0] as f32,
            self.dims[1] as f32,
            self.dims[2] as f32,
            n_rays as f32,
            self.origin_m[0],
            self.origin_m[1],
            self.origin_m[2],
            self.spacing_m[0],
            self.spacing_m[1],
            self.spacing_m[2],
            step_m,
        ]
    }
}

/// One packed ray record: an origin, then a dimensionless direction.
///
/// The six lanes are the device ray ABI. The direction is not a length: any
/// non-zero length is scaled into world units by the march, and a zero
/// direction integrates to zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    lanes: [f32; RAY_STRIDE],
}

impl Ray {
    /// Pack an origin and a dimensionless direction into the six-lane record.
    ///
    /// The origin is reduced once to metres. A zero direction is accepted.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when the origin or
    /// the direction has a non-finite component.
    pub fn new(origin: [Length<f32>; 3], direction: [f32; 3]) -> Result<Self> {
        // TODO(aequitas#212): `origin` is a position. `Length` is the closest
        // quantity until an affine length coordinate exists.
        let origin_m = origin.map(Length::into_base);
        if origin_m.iter().any(|value| !value.is_finite()) {
            return Err(HephaestusError::InvalidConfiguration {
                message: "ray origin must be finite".to_string(),
            });
        }
        if direction.iter().any(|value| !value.is_finite()) {
            return Err(HephaestusError::InvalidConfiguration {
                message: "ray direction must be finite".to_string(),
            });
        }
        Ok(Self {
            lanes: [
                origin_m[0],
                origin_m[1],
                origin_m[2],
                direction[0],
                direction[1],
                direction[2],
            ],
        })
    }

    /// Six `f32` lanes for the device ray buffer: origin metres, then direction.
    #[must_use]
    pub const fn lanes(self) -> [f32; RAY_STRIDE] {
        self.lanes
    }
}

/// Validate the shared ray-integral storage and parameter contract.
///
/// The returned ray count is the logical output length. The backend must keep
/// the field and packed rays device-resident and write one scalar per ray.
/// Counts are limited to the exactly representable `f32` range because the
/// backend parameter ABIs carry dimensions and ray count in `f32` lanes.
/// `step` is a length in any linear unit, read once as metres.
///
/// A timestep is not a march step:
///
/// ```compile_fail
/// use aequitas::systems::si::{
///     quantities::{Length, Time},
///     units::Second,
/// };
/// use hephaestus_core::{FieldGeometry, validate_ray_line_integrals};
///
/// let geometry = FieldGeometry::new(
///     [2, 3, 4],
///     [Length::from_base(0.0); 3],
///     [Length::from_base(1.0); 3],
/// )
/// .unwrap();
/// let step = Time::from_unit::<Second>(0.25);
/// let _ = validate_ray_line_integrals(24, geometry, 6, 1, step);
/// ```
///
/// # Errors
///
/// Returns a geometry, ray, or output length mismatch, a non-positive step,
/// or a count that does not fit the exact `f32` range.
pub fn validate_ray_line_integrals(
    field_len: usize,
    geometry: FieldGeometry,
    rays_len: usize,
    output_len: usize,
    step: Length<f32>,
) -> Result<usize> {
    let step = step.into_base();
    let n_rays = output_len;
    if geometry.dims.contains(&0) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "ray field dimensions must be positive, got {:?}",
                geometry.dims
            ),
        });
    }
    let expected_rays =
        n_rays
            .checked_mul(RAY_STRIDE)
            .ok_or_else(|| HephaestusError::DispatchFailed {
                message: format!("ray storage length overflows for {n_rays} rays"),
            })?;
    if rays_len != expected_rays {
        return Err(HephaestusError::LengthMismatch {
            host_len: rays_len,
            device_len: expected_rays,
        });
    }

    let expected_field = geometry
        .dims
        .into_iter()
        .try_fold(1usize, |product, dimension| {
            let dimension =
                usize::try_from(dimension).map_err(|_| HephaestusError::DispatchFailed {
                    message: format!("field dimension {dimension} does not fit host indexing"),
                })?;
            product
                .checked_mul(dimension)
                .ok_or_else(|| HephaestusError::DispatchFailed {
                    message: format!(
                        "field dimensions {:?} overflow host indexing",
                        geometry.dims
                    ),
                })
        })?;
    if field_len != expected_field {
        return Err(HephaestusError::LengthMismatch {
            host_len: field_len,
            device_len: expected_field,
        });
    }

    if !(step.is_finite() && step > 0.0) {
        return Err(HephaestusError::DispatchFailed {
            message: format!("ray-march step must be finite and positive, got {step}"),
        });
    }
    reject_world_lengths(geometry.origin_m, geometry.spacing_m)?;

    if n_rays == 0 {
        return Ok(0);
    }

    const F32_EXACT_LIMIT: usize = 1 << 24;
    for (label, count) in [
        ("dims.x", geometry.dims[0] as usize),
        ("dims.y", geometry.dims[1] as usize),
        ("dims.z", geometry.dims[2] as usize),
        ("n_rays", n_rays),
    ] {
        if count >= F32_EXACT_LIMIT {
            return Err(HephaestusError::DispatchFailed {
                message: format!("{label} = {count} exceeds the exact-f32 limit 2^24"),
            });
        }
    }
    Ok(n_rays)
}

fn reject_world_lengths(origin: [f32; 3], spacing: [f32; 3]) -> Result<()> {
    if origin
        .into_iter()
        .chain(spacing)
        .any(|value| !value.is_finite())
    {
        return Err(HephaestusError::InvalidConfiguration {
            message: "ray field origin and spacing must be finite".to_string(),
        });
    }
    if spacing.iter().any(|&value| value <= 0.0) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("ray field spacing must be positive, got {spacing:?}"),
        });
    }
    Ok(())
}

/// Device-neutral volume ray line integrals.
///
/// Marches each ray through a regular `f32` scalar field with midpoint
/// sampling and accumulates `field · dl`. The scalar type is fixed at `f32`
/// by every backend kernel; a generic scalar dimension enters here when the
/// kernels ship it, not before. Ray records are `RAY_STRIDE` floats:
/// `[origin xyz, direction xyz]`.
///
/// The domain is the ray from its origin: parameter `t` runs from
/// `max(t_enter, 0)` to `t_exit`, so only the forward half-line is
/// integrated and a ray pointing away from the volume yields zero. Both
/// the marching length and `step` are lengths: the parameter chord
/// is scaled by the direction length `|d|`, so a non-unit direction gives
/// the same integral as its normalized form. A zero direction carries no
/// world direction and integrates to zero. `step` is reduced once to metres
/// before the device parameter block.
///
/// Implementors are zero-sized per-backend markers. A bound of
/// `R: RayIntegralOps<D>` costs nothing at runtime and every call
/// monomorphizes to the backend's own kernel dispatch.
///
/// # Special values
///
/// Floating-point NaN and infinity behaviour follows the kernel
/// dialect's declared capability: see
/// [`KernelDialect::IEEE_SPECIAL_VALUES`](crate::KernelDialect::IEEE_SPECIAL_VALUES)
/// (ADR 0043) for what is and is not promised per dialect.
pub trait RayIntegralOps<D: ComputeDevice> {
    /// Integrate `field` along each ray into caller-owned `out` (one value
    /// per ray), stepping by `step`.
    ///
    /// # Errors
    ///
    /// Returns a geometry/ray/output length mismatch, a non-positive step,
    /// or the backend dispatch failure.
    fn ray_line_integrals_into(
        &self,
        device: &D,
        field: &D::Buffer<f32>,
        geometry: FieldGeometry,
        rays: &D::Buffer<f32>,
        step: Length<f32>,
        out: &D::Buffer<f32>,
    ) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use aequitas::systems::si::units::{Meter, Millimeter};

    use super::*;

    fn lengths(values: [f32; 3]) -> [Length<f32>; 3] {
        values.map(Length::from_base)
    }

    fn geometry() -> FieldGeometry {
        FieldGeometry::new(
            [2, 3, 4],
            lengths([0.0, 1.0, -2.0]),
            lengths([0.5, 1.0, 2.0]),
        )
        .expect("valid geometry")
    }

    fn step(metres: f32) -> Length<f32> {
        Length::from_base(metres)
    }

    #[test]
    fn valid_contract_returns_logical_ray_count() {
        assert_eq!(
            validate_ray_line_integrals(24, geometry(), 12, 2, step(0.25)).expect("valid volume"),
            2
        );
    }

    #[test]
    fn empty_output_still_requires_exact_storage_shapes() {
        assert_eq!(
            validate_ray_line_integrals(24, geometry(), 0, 0, step(0.25)).expect("empty volume"),
            0
        );
        assert!(matches!(
            validate_ray_line_integrals(24, geometry(), 1, 0, step(0.25)),
            Err(HephaestusError::LengthMismatch {
                host_len: 1,
                device_len: 0
            })
        ));
    }

    #[test]
    fn invalid_step_spacing_and_dimensions_are_typed_configuration_errors() {
        for metres in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                validate_ray_line_integrals(24, geometry(), 6, 1, step(metres)),
                Err(HephaestusError::DispatchFailed { .. })
            ));
        }
        assert!(matches!(
            FieldGeometry::new(
                [2, 3, 4],
                lengths([0.0, 1.0, -2.0]),
                lengths([0.5, 0.0, 2.0]),
            ),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        assert!(matches!(
            FieldGeometry::new(
                [2, 3, 4],
                lengths([0.0, f32::NAN, -2.0]),
                lengths([0.5, 1.0, 2.0]),
            ),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        let bad_dimensions = FieldGeometry::new(
            [2, 3, 0],
            lengths([0.0, 1.0, -2.0]),
            lengths([0.5, 1.0, 2.0]),
        )
        .expect("counts are checked at dispatch");
        assert!(matches!(
            validate_ray_line_integrals(0, bad_dimensions, 6, 1, step(0.25)),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
    }

    #[test]
    fn exact_f32_count_boundary_is_rejected() {
        let too_many = 1 << 24;
        let result = validate_ray_line_integrals(
            24,
            geometry(),
            too_many * RAY_STRIDE,
            too_many,
            step(0.25),
        );
        assert!(matches!(
            result,
            Err(HephaestusError::DispatchFailed { message })
                if message.contains("n_rays") && message.contains("2^24")
        ));
    }

    #[test]
    fn metre_lengths_pack_to_the_same_bits_as_the_raw_lanes() {
        let origin = [0.0_f32, 1.0, -2.0];
        let spacing = [0.5_f32, 1.0, 2.0];
        let march = 0.25_f32;
        for raw in [0.0_f32, -0.0, 1.0, -2.0, 0.5, 1.0e-3, 1.0e-7, 2.0, 1.5e-5] {
            assert_eq!(
                Length::<f32>::from_unit::<Meter>(raw).into_base().to_bits(),
                raw.to_bits(),
                "metre construction changed {raw}"
            );
        }
        let geometry = FieldGeometry::new(
            [2, 3, 4],
            origin.map(Length::from_unit::<Meter>),
            spacing.map(Length::from_unit::<Meter>),
        )
        .expect("metre geometry");
        let lanes = geometry.parameter_lanes(2, Length::from_unit::<Meter>(march));
        let expected = [
            2.0, 3.0, 4.0, 2.0, origin[0], origin[1], origin[2], spacing[0], spacing[1],
            spacing[2], march,
        ];
        for (got, want) in lanes.into_iter().zip(expected) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn millimetre_inputs_match_the_metre_lanes_they_reduce_to() {
        let origin_mm = [
            Length::from_unit::<Millimeter>(0.0),
            Length::from_unit::<Millimeter>(1000.0),
            Length::from_unit::<Millimeter>(-2000.0),
        ];
        let spacing_mm = [
            Length::from_unit::<Millimeter>(500.0),
            Length::from_unit::<Millimeter>(1000.0),
            Length::from_unit::<Millimeter>(2000.0),
        ];
        let step_mm = Length::from_unit::<Millimeter>(250.0);
        let from_millimetres =
            FieldGeometry::new([2, 3, 4], origin_mm, spacing_mm).expect("millimetre geometry");
        let from_metres = FieldGeometry::new(
            [2, 3, 4],
            origin_mm.map(Length::into_base).map(Length::from_base),
            spacing_mm.map(Length::into_base).map(Length::from_base),
        )
        .expect("metre geometry");
        let millimetre_lanes = from_millimetres.parameter_lanes(2, step_mm);
        let metre_lanes = from_metres.parameter_lanes(2, Length::from_base(step_mm.into_base()));
        for (got, want) in millimetre_lanes.into_iter().zip(metre_lanes) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        let ray = Ray::new(origin_mm, [0.0, 1.0, 0.0]).expect("ray");
        let origin_m = origin_mm.map(Length::into_base);
        assert_eq!(ray.lanes()[0].to_bits(), origin_m[0].to_bits());
        assert_eq!(ray.lanes()[1].to_bits(), origin_m[1].to_bits());
        assert_eq!(ray.lanes()[2].to_bits(), origin_m[2].to_bits());
        assert_eq!(&ray.lanes()[3..], &[0.0, 1.0, 0.0]);
    }
}
