//! ROCm/HIP volume ray-integral dispatch.

use aequitas::systems::si::quantities::Length;
use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, C_FAMILY_RAY_INTEGRAL_SOURCE, ComputeDevice, DeviceBuffer, DispatchGrid,
    MultiStorageKernel, Result, validate_ray_line_integrals,
};

use crate::RocmDevice;
use crate::application::storage_kernel::{RocmMultiStorageKernel, RocmStorageBinding};
use crate::infrastructure::RocmBuffer;

pub use hephaestus_core::{FieldGeometry, RAY_STRIDE, Ray};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolumeParams {
    values: [f32; 11],
    far_corner: [f32; 3],
}

/// Integrate a device-resident field along packed device-resident rays.
pub fn ray_line_integrals_into(
    device: &RocmDevice,
    field: &RocmBuffer<f32>,
    geometry: FieldGeometry,
    rays: &RocmBuffer<f32>,
    step: Length<f32>,
    out: &RocmBuffer<f32>,
    width: BlockWidth,
) -> Result<()> {
    let n_rays = validate_ray_line_integrals(field.len(), geometry, rays.len(), out.len(), step)?;
    if n_rays == 0 {
        return Ok(());
    }
    let width_usize = usize::try_from(width.get()).map_err(|_| {
        hephaestus_core::HephaestusError::DispatchFailed {
            message: format!("volume block width {} exceeds usize range", width.get()),
        }
    })?;
    let groups = n_rays.div_ceil(width_usize);
    let grid = DispatchGrid::new(
        u32::try_from(groups).map_err(|_| hephaestus_core::HephaestusError::DispatchFailed {
            message: format!("volume ray grid {groups} exceeds u32 range"),
        })?,
        1,
        1,
    );
    let params = VolumeParams {
        values: geometry.parameter_lanes(n_rays, step),
        far_corner: geometry.far_corner().map(Length::into_base),
    };
    let kernel = RocmMultiStorageKernel::new(
        "hephaestus-volume-ray-integral",
        C_FAMILY_RAY_INTEGRAL_SOURCE,
        "ray_line_integrals",
        &[0, 1, 2],
        [width.get(), 1, 1],
        0,
    )?;
    MultiStorageKernel::<RocmDevice, VolumeParams, [RocmStorageBinding<'_>; 3]>::dispatch(
        &kernel,
        device,
        [
            RocmStorageBinding::new(0, field),
            RocmStorageBinding::new(1, rays),
            RocmStorageBinding::new(2, out),
        ],
        &params,
        grid,
    )
}

/// Allocate output storage and integrate a device-resident field along rays.
pub fn ray_line_integrals(
    device: &RocmDevice,
    field: &RocmBuffer<f32>,
    geometry: FieldGeometry,
    rays: &RocmBuffer<f32>,
    n_rays: usize,
    step: Length<f32>,
    width: BlockWidth,
) -> Result<RocmBuffer<f32>> {
    validate_ray_line_integrals(field.len(), geometry, rays.len(), n_rays, step)?;
    let out = device.alloc_uninitialized::<f32>(n_rays)?;
    ray_line_integrals_into(device, field, geometry, rays, step, &out, width)?;
    Ok(out)
}

/// Provider-owned implementation of [`hephaestus_core::RayIntegralOps`] for ROCm.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmRayIntegralOps;

impl hephaestus_core::RayIntegralOps<RocmDevice> for RocmRayIntegralOps {
    fn ray_line_integrals_into(
        &self,
        device: &RocmDevice,
        field: &RocmBuffer<f32>,
        geometry: hephaestus_core::FieldGeometry,
        rays: &RocmBuffer<f32>,
        step: Length<f32>,
        out: &RocmBuffer<f32>,
    ) -> hephaestus_core::Result<()> {
        ray_line_integrals_into(
            device,
            field,
            geometry,
            rays,
            step,
            out,
            BlockWidth::DEFAULT,
        )
    }
}
