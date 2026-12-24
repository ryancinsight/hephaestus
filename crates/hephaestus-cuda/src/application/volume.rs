//! CUDA volume ray-integral dispatch.

use aequitas::systems::si::quantities::Length;
use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, C_FAMILY_RAY_INTEGRAL_SOURCE, ComputeDevice, DeviceBuffer, DispatchGrid,
    MultiStorageKernel, Result, validate_ray_line_integrals,
};

use crate::CudaDevice;
use crate::application::storage_kernel::{CudaMultiStorageKernel, CudaStorageBinding};
use crate::infrastructure::buffer::CudaBuffer;

pub use hephaestus_core::{FieldGeometry, RAY_STRIDE, Ray};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolumeParams {
    values: [f32; 11],
    far_corner: [f32; 3],
}

/// Integrate a device-resident field along packed device-resident rays.
pub fn ray_line_integrals_into(
    device: &CudaDevice,
    field: &CudaBuffer<f32>,
    geometry: FieldGeometry,
    rays: &CudaBuffer<f32>,
    step: Length<f32>,
    out: &CudaBuffer<f32>,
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
    let kernel = CudaMultiStorageKernel::new(
        "hephaestus-volume-ray-integral",
        C_FAMILY_RAY_INTEGRAL_SOURCE,
        "ray_line_integrals",
        &[0, 1, 2],
        [width.get(), 1, 1],
        0,
    )?;
    MultiStorageKernel::<CudaDevice, VolumeParams, [CudaStorageBinding<'_>; 3]>::dispatch(
        &kernel,
        device,
        [
            CudaStorageBinding::new(0, field),
            CudaStorageBinding::new(1, rays),
            CudaStorageBinding::new(2, out),
        ],
        &params,
        grid,
    )
}

/// Allocate output storage and integrate a device-resident field along rays.
pub fn ray_line_integrals(
    device: &CudaDevice,
    field: &CudaBuffer<f32>,
    geometry: FieldGeometry,
    rays: &CudaBuffer<f32>,
    n_rays: usize,
    step: Length<f32>,
    width: BlockWidth,
) -> Result<CudaBuffer<f32>> {
    validate_ray_line_integrals(field.len(), geometry, rays.len(), n_rays, step)?;
    let out = device.alloc_uninitialized::<f32>(n_rays)?;
    ray_line_integrals_into(device, field, geometry, rays, step, &out, width)?;
    Ok(out)
}

/// Provider-owned implementation of [`hephaestus_core::RayIntegralOps`] for CUDA.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaRayIntegralOps;

impl hephaestus_core::RayIntegralOps<CudaDevice> for CudaRayIntegralOps {
    fn ray_line_integrals_into(
        &self,
        device: &CudaDevice,
        field: &CudaBuffer<f32>,
        geometry: hephaestus_core::FieldGeometry,
        rays: &CudaBuffer<f32>,
        step: Length<f32>,
        out: &CudaBuffer<f32>,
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
