//! Direct-loop n-D circular shift for the host reference device.
//!
//! There is no `leto::roll` to delegate to, so this implementation folds
//! the `(shift, dim)` pairs into one effective per-axis displacement and
//! reads the strided input through [`leto::ArrayView`] directly: for every
//! logical index of the output it moves each rolled lane back by its
//! effective shift modulo the extent and copies the addressed input cell.
//! Rolls along distinct dims commute and rolls along one dim add, so the
//! fold matches sequential application exactly, including duplicate dims.
//! The shared conformance clauses pin these value semantics with
//! hand-computed fixtures every accelerator's differential test must
//! match.

use eunomia::Pod;
use hephaestus_core::{Result, RollOps, StridedView, plan_roll_shifts};
use leto::ArrayView;

use crate::{HostBuffer, HostDevice, map_leto_error};

/// Direct-loop circular shift for the host reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostRollOps;

impl<T> RollOps<HostDevice, T> for HostRollOps
where
    T: Pod + Copy,
{
    fn roll_into<const N: usize>(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, N>,
        shifts: &[isize],
        dims: &[usize],
        output: StridedView<'_, HostBuffer<T>, N>,
    ) -> Result<()> {
        let in_shape = input.layout.shape();
        let back = plan_roll_shifts(in_shape, shifts, dims, output.layout.shape())?;
        if output.buffer.aliases(input.buffer) {
            return Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "roll output buffer must not alias the input buffer".to_string(),
            });
        }

        let in_cells = input.buffer.read();
        let in_view =
            ArrayView::<T, N>::try_new(*input.layout, &in_cells).map_err(map_leto_error)?;

        let mut out_cells = output.buffer.write();
        output
            .layout
            .validate_storage_len(out_cells.len())
            .map_err(map_leto_error)?;
        // Input and output share shape, so the input's index domain is the
        // output's. A zero extent yields no indices.
        for (index, _) in in_view.indexed_iter() {
            let mut src = index;
            for (d, &b) in back.iter().enumerate() {
                let coordinate = index[d];
                src[d] = if coordinate >= b {
                    coordinate - b
                } else {
                    in_shape[d] - (b - coordinate)
                };
            }
            let offset = output.layout.offset_of(index).map_err(map_leto_error)?;
            out_cells[offset] = in_view[src];
        }
        Ok(())
    }
}
