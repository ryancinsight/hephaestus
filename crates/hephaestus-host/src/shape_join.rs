use std::collections::HashMap;

use eunomia::Pod;
use hephaestus_core::{DeviceBuffer, HephaestusError, Result, StridedView};
use leto::{Array, ArrayView, ArrayViewMut, VecStorage};

use crate::{HostBuffer, map_leto_error};

pub(crate) fn write_join<T, const N: usize, const M: usize>(
    inputs: &[StridedView<'_, HostBuffer<T>, N>],
    output: StridedView<'_, HostBuffer<T>, M>,
    operation: &str,
    direct: bool,
    write: impl FnOnce(&[ArrayView<'_, T, N>], &mut ArrayViewMut<'_, T, M>) -> leto::Result<()>,
    snapshot: impl FnOnce(&[ArrayView<'_, T, N>]) -> leto::Result<Array<T, VecStorage<T>, M>>,
) -> Result<()>
where
    T: Pod,
{
    if inputs.iter().any(|view| output.buffer.aliases(view.buffer)) {
        return Err(HephaestusError::DispatchFailed {
            message: format!("{operation} output buffer must not alias any input buffer"),
        });
    }
    output
        .layout
        .validate_storage_len(output.buffer.len())
        .map_err(map_leto_error)?;

    // Multiple views can name the same allocation. Reuse its read guard
    // instead of reacquiring it behind a pending writer.
    let mut guards = HashMap::with_capacity(inputs.len());
    for input in inputs {
        guards
            .entry(input.buffer.allocation_identity())
            .or_insert_with(|| input.buffer.read());
    }
    let views = inputs
        .iter()
        .map(|view| {
            let cells = &guards[&view.buffer.allocation_identity()];
            ArrayView::try_new(*view.layout, cells).map_err(map_leto_error)
        })
        .collect::<Result<Vec<_>>>()?;

    if direct
        && output.layout.is_injective().unwrap_or(false)
        && let Some(mut cells) = output.buffer.try_write()
    {
        let mut destination =
            ArrayViewMut::try_new(*output.layout, &mut cells).map_err(map_leto_error)?;
        return write(&views, &mut destination).map_err(map_leto_error);
    }

    // A contended writer must wait without input read guards. The snapshot
    // also preserves row-major overwrites for legacy overlapping destinations.
    let snapshot = snapshot(&views).map_err(map_leto_error)?;
    drop(guards);
    let mut cells = output.buffer.write();
    for (index, value) in snapshot.indexed_iter() {
        let offset = output.layout.offset_of(index).map_err(map_leto_error)?;
        cells[offset] = *value;
    }
    Ok(())
}
