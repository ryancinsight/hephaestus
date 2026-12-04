//! Leto as a [`hephaestus_core::PadOps`] implementor: the CPU reference pair
//! (ADR 0046) for the device-neutral padding seam.
//!
//! Delegates straight to [`leto::pad`] rather than re-deriving the pad
//! geometry. The direct path writes into the caller's view with Leto's
//! caller-owned-output API. A snapshot preserves overlapping-buffer behavior
//! and keeps a contended destination from blocking under an input read lock.

use eunomia::Pod;
use hephaestus_core::{PadOps, PadWidth, Result, StridedView};
use leto::{ArrayView, ArrayViewMut};

use crate::{HostBuffer, HostDevice, map_leto_error};

/// Leto-backed padding for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostPadOps;

impl<T> PadOps<HostDevice, T> for HostPadOps
where
    T: Pod + Clone,
{
    fn pad_into<const N: usize>(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, N>,
        width: PadWidth<N>,
        fill: T,
        output: StridedView<'_, HostBuffer<T>, N>,
    ) -> Result<()> {
        hephaestus_core::validate_pad_shape(input.layout.shape(), width, output.layout.shape())?;

        let cells = input.buffer.read();
        let view = ArrayView::<T, N>::try_new(*input.layout, &cells).map_err(map_leto_error)?;
        let out_layout = output.layout;
        if out_layout.is_injective().unwrap_or(false)
            && let Some(mut out_cells) = output.buffer.try_write()
        {
            let mut out_view =
                ArrayViewMut::try_new(*out_layout, &mut out_cells).map_err(map_leto_error)?;
            return leto::pad_into(&view, width, fill, &mut out_view).map_err(map_leto_error);
        }

        // Snapshot before releasing the read guard. This handles aliased
        // buffers and keeps opposite-direction pads from waiting on each other.
        let padded = leto::pad(&view, width, fill).map_err(map_leto_error)?;
        drop(cells);

        let mut out_cells = output.buffer.write();
        out_layout
            .validate_storage_len(out_cells.len())
            .map_err(map_leto_error)?;
        for (index, value) in padded.indexed_iter() {
            let offset = out_layout.offset_of(index).map_err(map_leto_error)?;
            out_cells[offset] = *value;
        }
        Ok(())
    }
}
