//! Leto as a [`hephaestus_core::CatOps`] implementor: the CPU reference pair
//! (ADR 0046) for the device-neutral concatenation seam.
//!
//! Reuses Leto for both direct writes and the snapshot fallback.

use crate::shape_join::write_join;
use crate::{HostBuffer, HostDevice};
use eunomia::Pod;
use hephaestus_core::{CatOps, Result, StridedView};

/// Leto-backed concatenation for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostCatOps;

impl<T> CatOps<HostDevice, T> for HostCatOps
where
    T: Pod + Clone,
{
    fn cat_into<const N: usize>(
        &self,
        _device: &HostDevice,
        inputs: &[StridedView<'_, HostBuffer<T>, N>],
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, N>,
    ) -> Result<()> {
        let shapes: Vec<[usize; N]> = inputs.iter().map(|view| view.layout.shape()).collect();
        hephaestus_core::validate_cat_shape(&shapes, axis, output.layout.shape())?;
        // The Leto strided direct path scans the input list per element.
        // Retain its linear snapshot route when any operand is strided.
        let direct = output.layout.is_c_contiguous()
            && inputs.iter().all(|view| view.layout.is_c_contiguous());
        write_join(
            inputs,
            output,
            "cat",
            direct,
            |views, destination| leto::concat_into(views, axis, destination),
            |views| leto::concat(views, axis),
        )
    }
}
