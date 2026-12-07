//! Leto as a [`hephaestus_core::StackOps`] implementor: the CPU reference pair
//! (ADR 0046) for the device-neutral stacking seam.
//!
//! Reuses Leto for both direct writes and the snapshot fallback.

use crate::shape_join::write_join;
use crate::{HostBuffer, HostDevice};
use eunomia::Pod;
use hephaestus_core::{Result, StackOps, StridedView};

/// Leto-backed stacking for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostStackOps;

impl<T> StackOps<HostDevice, T> for HostStackOps
where
    T: Pod + Clone,
{
    fn stack_into<const N: usize, const M: usize>(
        &self,
        _device: &HostDevice,
        inputs: &[StridedView<'_, HostBuffer<T>, N>],
        axis: usize,
        output: StridedView<'_, HostBuffer<T>, M>,
    ) -> Result<()>
    where
        leto::RankMarker<N>: leto::InsertAxis<N, LargerShape = [usize; M]>,
    {
        let shapes: Vec<[usize; N]> = inputs.iter().map(|view| view.layout.shape()).collect();
        hephaestus_core::validate_stack_shape(&shapes, axis, output.layout.shape())?;
        write_join(
            inputs,
            output,
            "stack",
            true,
            |views, destination| leto::stack_into(views, axis, destination),
            |views| leto::stack(views, axis),
        )
    }
}
