//! Provider-neutral three-dimensional acoustic FDTD contracts.

use aequitas::systems::si::{
    quantities::{Length, MassDensity, Time, Velocity},
    units::{KilogramPerCubicMeter, Meter, MeterPerSecond, Second},
};
use eunomia::{Pod, Zeroable};

use crate::{ComputeDevice, HephaestusError, Result};

/// One cell's collocated particle-velocity storage layout.
///
/// The fourth lane preserves the 16-byte alignment required by common GPU
/// storage layouts for a three-component vector. The lanes stay plain `f32`
/// metres per second; [`FdtdVelocity::new`] and [`FdtdVelocity::components`]
/// are the typed boundary.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FdtdVelocity {
    /// Cartesian velocity components in metres per second.
    components: [f32; 3],
    /// Alignment padding; it is ignored by the kernel.
    padding: f32,
}

impl FdtdVelocity {
    /// Pack a particle-velocity vector.
    ///
    /// Each component is reduced once to metres per second. Padding is zero,
    /// so the 16-byte `Pod` layout is unchanged.
    ///
    /// A length is not a velocity:
    ///
    /// ```compile_fail
    /// use aequitas::systems::si::quantities::Length;
    /// use hephaestus_core::FdtdVelocity;
    ///
    /// let _ = FdtdVelocity::new([Length::from_base(1.0_f32); 3]);
    /// ```
    #[must_use]
    pub fn new(components: [Velocity<f32>; 3]) -> Self {
        Self {
            components: components.map(Velocity::into_base),
            padding: 0.0,
        }
    }

    /// Cartesian components in metres per second.
    #[must_use]
    pub const fn components(self) -> [Velocity<f32>; 3] {
        [
            Velocity::from_base(self.components[0]),
            Velocity::from_base(self.components[1]),
            Velocity::from_base(self.components[2]),
        ]
    }
}

/// One cell's homogeneous or heterogeneous acoustic-medium properties.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FdtdMedium {
    density: f32,
    sound_speed: f32,
}

impl FdtdMedium {
    /// Construct validated density and sound-speed properties.
    ///
    /// Density crosses the boundary as [`MassDensity`] and sound speed as
    /// [`Velocity`]; both are reduced once to SI base units in `f32`.
    /// Storage stays plain `f32` for direct parameter-block upload.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when either value is
    /// non-finite or not strictly positive.
    pub fn new(density: MassDensity<f32>, sound_speed: Velocity<f32>) -> Result<Self> {
        let density = density.in_unit::<KilogramPerCubicMeter>();
        let sound_speed = sound_speed.in_unit::<MeterPerSecond>();
        if !density.is_finite() || density <= 0.0 {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!("FDTD density must be finite and positive: {density}"),
            });
        }
        if !sound_speed.is_finite() || sound_speed <= 0.0 {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!("FDTD sound speed must be finite and positive: {sound_speed}"),
            });
        }
        Ok(Self {
            density,
            sound_speed,
        })
    }

    /// Return the density.
    ///
    /// The stored lane is kilograms per cubic metre. Re-wrapping it is free:
    /// [`MassDensity`] is a transparent newtype.
    ///
    /// Density is not a raw `f32`, so it cannot be divided as one:
    ///
    /// ```compile_fail
    /// use aequitas::systems::si::{
    ///     quantities::{MassDensity, Velocity},
    ///     units::{KilogramPerCubicMeter, MeterPerSecond},
    /// };
    /// use hephaestus_core::FdtdMedium;
    ///
    /// let medium = FdtdMedium::new(
    ///     MassDensity::from_unit::<KilogramPerCubicMeter>(1000.0),
    ///     Velocity::from_unit::<MeterPerSecond>(1500.0),
    /// )
    /// .unwrap();
    /// let ratio: f32 = medium.density() / medium.sound_speed();
    /// let _ = ratio;
    /// ```
    #[must_use]
    pub const fn density(self) -> MassDensity<f32> {
        MassDensity::from_base(self.density)
    }

    /// Return the sound speed in metres per second.
    #[must_use]
    pub const fn sound_speed(self) -> Velocity<f32> {
        Velocity::from_base(self.sound_speed)
    }
}

/// Validated dimensions, spacing, and timestep for a collocated FDTD grid.
///
/// The provider contract is explicitly `f32`: WGPU storage kernels do not
/// guarantee `f64`, and a provider that cannot honor the precision must reject
/// acquisition rather than widen and narrow silently. Spacings cross the
/// boundary as [`Length`] and the timestep as [`Time`], reduced once to SI
/// base units (metres, seconds) in `f32`; storage stays plain `f32` for
/// direct parameter-block upload. The timestep remains subject to the
/// caller's acoustic CFL analysis for its medium and grid: the CFL number
/// `c·dt/dx` is dimensionless, and sound speed lives in the medium, not here.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Fdtd3dParams {
    dimensions: [u32; 4],
    spacing_dt: [f32; 4],
}

impl Fdtd3dParams {
    /// Construct a validated three-dimensional uniform-grid contract.
    ///
    /// Each dimension must be at least three cells so the central-difference
    /// stencil has both neighbors. Spacings and timestep must be finite and
    /// strictly positive. The flattened storage length must fit `usize`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] for invalid geometry,
    /// timestep, or flattened storage size.
    pub fn new(
        nx: u32,
        ny: u32,
        nz: u32,
        dx: Length<f32>,
        dy: Length<f32>,
        dz: Length<f32>,
        dt: Time<f32>,
    ) -> Result<Self> {
        if nx < 3 || ny < 3 || nz < 3 {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!("FDTD dimensions must be at least 3: ({nx}, {ny}, {nz})"),
            });
        }
        let dx = dx.in_unit::<Meter>();
        let dy = dy.in_unit::<Meter>();
        let dz = dz.in_unit::<Meter>();
        let dt = dt.in_unit::<Second>();
        for (name, value) in [("dx", dx), ("dy", dy), ("dz", dz), ("dt", dt)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!("FDTD {name} must be finite and positive: {value}"),
                });
            }
        }
        let nx_len = usize::try_from(nx).map_err(|error| invalid_dimension("nx", nx, error))?;
        let ny_len = usize::try_from(ny).map_err(|error| invalid_dimension("ny", ny, error))?;
        let nz_len = usize::try_from(nz).map_err(|error| invalid_dimension("nz", nz, error))?;
        nx_len
            .checked_mul(ny_len)
            .and_then(|xy| xy.checked_mul(nz_len))
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: format!(
                    "FDTD flattened storage length overflows usize: ({nx}, {ny}, {nz})"
                ),
            })?;

        Ok(Self {
            dimensions: [nx, ny, nz, 0],
            spacing_dt: [dx, dy, dz, dt],
        })
    }

    /// Return the x-axis cell count.
    #[must_use]
    pub const fn nx(self) -> u32 {
        self.dimensions[0]
    }

    /// Return the y-axis cell count.
    #[must_use]
    pub const fn ny(self) -> u32 {
        self.dimensions[1]
    }

    /// Return the z-axis cell count.
    #[must_use]
    pub const fn nz(self) -> u32 {
        self.dimensions[2]
    }

    /// Return the x-axis spacing in metres.
    ///
    /// The timestep is not a spacing:
    ///
    /// ```compile_fail
    /// use aequitas::systems::si::{quantities::Length, units::{Meter, Second}};
    /// use hephaestus_core::Fdtd3dParams;
    ///
    /// let params = Fdtd3dParams::new(
    ///     4,
    ///     4,
    ///     4,
    ///     Length::from_unit::<Meter>(1.0e-3),
    ///     Length::from_unit::<Meter>(1.0e-3),
    ///     Length::from_unit::<Meter>(1.0e-3),
    ///     aequitas::systems::si::quantities::Time::from_unit::<Second>(1.0e-7),
    /// )
    /// .unwrap();
    /// let step: Length<f32> = params.dt();
    /// let _ = step;
    /// ```
    #[must_use]
    pub const fn dx(self) -> Length<f32> {
        Length::from_base(self.spacing_dt[0])
    }

    /// Return the y-axis spacing in metres.
    #[must_use]
    pub const fn dy(self) -> Length<f32> {
        Length::from_base(self.spacing_dt[1])
    }

    /// Return the z-axis spacing in metres.
    #[must_use]
    pub const fn dz(self) -> Length<f32> {
        Length::from_base(self.spacing_dt[2])
    }

    /// Return the explicit Euler timestep in seconds.
    #[must_use]
    pub const fn dt(self) -> Time<f32> {
        Time::from_base(self.spacing_dt[3])
    }

    /// Return the flattened storage length after validating the encoded dimensions.
    pub fn storage_len(self) -> Result<usize> {
        let nx = usize::try_from(self.nx())
            .map_err(|error| invalid_dimension("nx", self.nx(), error))?;
        let ny = usize::try_from(self.ny())
            .map_err(|error| invalid_dimension("ny", self.ny(), error))?;
        let nz = usize::try_from(self.nz())
            .map_err(|error| invalid_dimension("nz", self.nz(), error))?;
        nx.checked_mul(ny)
            .and_then(|xy| xy.checked_mul(nz))
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: format!(
                    "FDTD flattened storage length overflows usize: ({}, {}, {})",
                    self.nx(),
                    self.ny(),
                    self.nz()
                ),
            })
    }

    /// Validate the pressure, velocity, and medium buffers against the grid.
    pub fn validate_storage(
        self,
        pressure_len: usize,
        velocity_len: usize,
        medium_len: usize,
    ) -> Result<()> {
        let expected = self.storage_len()?;
        for actual in [pressure_len, velocity_len, medium_len] {
            if actual != expected {
                return Err(HephaestusError::LengthMismatch {
                    host_len: actual,
                    device_len: expected,
                });
            }
        }
        Ok(())
    }
}

/// Provider-owned three-dimensional collocated acoustic FDTD operations.
///
/// Implementations own pipeline compilation and dispatch. Consumers own the
/// physical source, medium construction, CPU reference, and comparison
/// policy; they pass typed provider buffers through this seam.
pub trait Fdtd3dOps<D: ComputeDevice> {
    /// Prepared provider-specific FDTD pipeline bundle.
    type Kernel;

    /// Compile the FDTD kernels for a device.
    ///
    /// # Errors
    ///
    /// Returns a provider compilation or layout error.
    fn prepare_fdtd_3d(&self, device: &D) -> Result<Self::Kernel>;

    /// Enqueue one explicit Euler FDTD step in place.
    ///
    /// The velocity update is ordered before the pressure update. Completion
    /// follows the device's normal submission contract; callers that need a
    /// host-visible result call [`ComputeDevice::synchronize`] before download.
    ///
    /// # Errors
    ///
    /// Returns a storage mismatch or provider dispatch error.
    fn step_fdtd_3d(
        &self,
        device: &D,
        kernel: &Self::Kernel,
        pressure: &D::Buffer<f32>,
        velocity: &D::Buffer<FdtdVelocity>,
        medium: &D::Buffer<FdtdMedium>,
        params: &Fdtd3dParams,
    ) -> Result<()>;
}

fn invalid_dimension(name: &str, value: u32, error: impl core::fmt::Display) -> HephaestusError {
    HephaestusError::InvalidConfiguration {
        message: format!("FDTD {name} does not fit usize: {value}, error={error}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_geometry_and_storage() {
        let params = Fdtd3dParams::new(
            4,
            5,
            6,
            Length::from_unit::<Meter>(0.1),
            Length::from_unit::<Meter>(0.2),
            Length::from_unit::<Meter>(0.3),
            Time::from_unit::<Second>(1.0e-5),
        )
        .expect("valid grid");
        assert_eq!((params.nx(), params.ny(), params.nz()), (4, 5, 6));
        assert_eq!(params.dx().into_base().to_bits(), 0.1_f32.to_bits());
        assert_eq!(params.dy().into_base().to_bits(), 0.2_f32.to_bits());
        assert_eq!(params.dz().into_base().to_bits(), 0.3_f32.to_bits());
        assert_eq!(params.dt().into_base().to_bits(), 1.0e-5_f32.to_bits());
        assert_eq!(params.storage_len().expect("valid storage"), 120);
        params
            .validate_storage(120, 120, 120)
            .expect("matching buffers");
        assert!(matches!(
            params.validate_storage(119, 120, 120),
            Err(HephaestusError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn rejects_invalid_geometry_and_medium() {
        let metre = Length::from_unit::<Meter>(1.0);
        let second = Time::from_unit::<Second>(1.0);
        assert!(matches!(
            Fdtd3dParams::new(2, 4, 4, metre, metre, metre, second),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        assert!(matches!(
            Fdtd3dParams::new(
                4,
                4,
                4,
                Length::from_unit::<Meter>(0.0),
                metre,
                metre,
                second
            ),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        assert!(matches!(
            FdtdMedium::new(
                MassDensity::from_unit::<KilogramPerCubicMeter>(f32::NAN),
                Velocity::from_unit::<MeterPerSecond>(1500.0),
            ),
            Err(HephaestusError::InvalidConfiguration { .. })
        ));
        let medium = FdtdMedium::new(
            MassDensity::from_unit::<KilogramPerCubicMeter>(1000.0),
            Velocity::from_unit::<MeterPerSecond>(1500.0),
        )
        .expect("valid medium");
        assert_eq!(medium.density().into_base().to_bits(), 1000.0_f32.to_bits());
        assert_eq!(
            medium.sound_speed().into_base().to_bits(),
            1500.0_f32.to_bits()
        );
        let raw = [1.5_f32, -0.25, 0.0];
        let velocity = FdtdVelocity::new(raw.map(Velocity::from_unit::<MeterPerSecond>));
        let from_base = FdtdVelocity::new(raw.map(Velocity::from_base));
        for ((got, named), want) in velocity
            .components()
            .into_iter()
            .zip(from_base.components())
            .zip(raw)
        {
            assert_eq!(got.into_base().to_bits(), want.to_bits());
            assert_eq!(named.into_base().to_bits(), want.to_bits());
        }
        assert_eq!(core::mem::size_of::<FdtdVelocity>(), 16);
        assert_eq!(
            core::mem::align_of::<FdtdVelocity>(),
            core::mem::align_of::<f32>()
        );
    }
}
