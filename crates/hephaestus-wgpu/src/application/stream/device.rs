//! Device-side stream opening.

use super::command::WgpuBoundDispatch;
use super::prepared::WgpuPrepared;
use super::storage_bindings::push_storage_bind_group_entries;
use crate::application::bindings::BindGroupEntries;
use crate::application::prepared::{checked_bind_group, device_owner, validate_device_owner};
use crate::infrastructure::device::WgpuDevice;
use hephaestus_core::{
    Binding, DispatchGrid, HephaestusError, KernelSource, Result, Wgsl, validate_bindings,
};

impl WgpuDevice {
    /// Retain immutable storage bindings, uniform data and launch geometry.
    ///
    /// The result records into a caller-owned grouped sequence without rebinding.
    ///
    /// # Errors
    ///
    /// Returns a typed ownership, binding, limit, allocation, or provider failure.
    pub fn bind_dispatch<K: KernelSource<Wgsl>>(
        &self,
        prepared: &WgpuPrepared<K>,
        bindings: &[Binding<'_, WgpuDevice>],
        params: &K::Params,
        grid: DispatchGrid,
    ) -> Result<WgpuBoundDispatch> {
        validate_device_owner(&prepared.owner, self, "pipeline")?;
        validate_bindings::<WgpuDevice>(K::LABEL, K::BINDINGS, bindings)?;
        let parameter_size = Self::padded_size::<K::Params>(1)?.max(wgpu::COPY_BUFFER_ALIGNMENT);
        let limits = self.limits();
        let uniform_limit = limits
            .max_uniform_buffer_binding_size
            .min(limits.max_buffer_size);
        if parameter_size > uniform_limit {
            return Err(HephaestusError::AllocationFailed {
                message: format!(
                    "{} parameter buffer requires {parameter_size} bytes; enabled uniform buffer limit is {uniform_limit}",
                    K::LABEL
                ),
            });
        }
        let workgroup_limit = limits.max_compute_workgroups_per_dimension;
        let dimensions = [grid.x, grid.y, grid.z];
        if !dimensions.contains(&0) && dimensions.into_iter().any(|n| n > workgroup_limit) {
            return Err(HephaestusError::DispatchFailed {
                message: format!(
                    "{} dispatch {dimensions:?} exceeds max_compute_workgroups_per_dimension={workgroup_limit}",
                    K::LABEL
                ),
            });
        }

        let parameters = self.scoped_operation(K::LABEL, || {
            let buffer = self.inner().create_buffer(&wgpu::BufferDescriptor {
                label: Some(K::LABEL),
                size: parameter_size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Self::with_padded_host_bytes(core::slice::from_ref(params), |contents| {
                if !contents.is_empty() {
                    self.queue().write_buffer(&buffer, 0, contents);
                }
                Ok(())
            })?;
            Ok(buffer)
        })?;

        let bind_group = {
            let mut entries = BindGroupEntries::with_capacity(bindings.len() + 1);
            push_storage_bind_group_entries(K::LABEL, &mut entries, bindings)?;
            entries.push(wgpu::BindGroupEntry {
                binding: prepared.parameter_binding,
                resource: parameters.as_entire_binding(),
            });
            self.scoped_operation(K::LABEL, || {
                checked_bind_group(self, &prepared.pipeline, prepared.label, &entries)
            })?
        };

        Ok(WgpuBoundDispatch {
            owner: device_owner(self),
            pipeline: prepared.pipeline.clone(),
            bind_group,
            _parameters: parameters,
            grid,
        })
    }
}
