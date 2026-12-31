//! Host reference implementor of [`hephaestus_core::InterpolationOps`].
//!
//! Walks the two-dimensional index space directly and computes the mapped
//! source coordinate's fractional weight entirely in `T`'s native precision
//! via `eunomia::TryFromCount::try_from_count` — no widen-compute-narrow cast (HARD
//! per `integrity`: fake generics; `numerical_discipline`: concrete
//! precision contract).

use eunomia::Pod;
use hephaestus_core::{
    InterpolationMode, InterpolationOps, Result, StridedView, validate_interpolation_shape,
};
use leto_ops::Scalar;

use crate::{HostBuffer, HostDevice, element_count, map_leto_error};

/// Host-backed rank-2 axis resampling for the reference device.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostInterpolationOps;

/// Map output index `out_idx` (of `out_len`) onto a source coordinate over
/// `[0, in_len - 1]` under the align-corners convention, returning the lower
/// bracketing index and the fractional weight toward the upper one.
///
/// # Errors
///
/// [`HephaestusError::InvalidConfiguration`](hephaestus_core::HephaestusError)
/// when an index or length does not fit the element type `T`.
fn source_coordinate<T: Scalar>(
    out_idx: usize,
    out_len: usize,
    in_len: usize,
) -> Result<(usize, T)> {
    if in_len == 1 || out_len == 1 || out_idx == 0 {
        return Ok((0, T::ZERO));
    }
    if out_idx >= out_len - 1 {
        return Ok((in_len - 1, T::ZERO));
    }
    // Exact integer quotient & remainder avoids both f16 overflow and f32
    // rounding of `out_idx * (in_len - 1)` above 2^24.
    let num = (out_idx as u128) * ((in_len - 1) as u128);
    let den = (out_len - 1) as u128;
    let lower = usize::try_from(num / den)
        .unwrap_or(in_len - 1)
        .min(in_len - 1);
    let rem = usize::try_from(num % den).unwrap_or(0);
    let frac = element_count::<T>(rem)? / element_count::<T>(out_len - 1)?;
    Ok((lower, frac))
}

impl<T> InterpolationOps<HostDevice, T> for HostInterpolationOps
where
    T: Pod + Scalar,
{
    fn interpolate_axis_into(
        &self,
        _device: &HostDevice,
        input: StridedView<'_, HostBuffer<T>, 2>,
        axis: usize,
        mode: InterpolationMode,
        output: StridedView<'_, HostBuffer<T>, 2>,
    ) -> Result<()> {
        let (lanes, in_len, out_len) =
            validate_interpolation_shape(axis, input.layout.shape(), output.layout.shape())?;
        let other = 1 - axis;

        if input.buffer.aliases(output.buffer) {
            return Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "interpolate output buffer must not alias the input buffer".to_string(),
            });
        }
        if output.layout.has_zero_stride_aliasing() {
            return Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "interpolate output layout must not contain zero-stride aliasing"
                    .to_string(),
            });
        }

        let half = element_count::<T>(1)? / element_count::<T>(2)?;
        let in_cells = input.buffer.read();
        let mut out_cells = output.buffer.write();
        input
            .layout
            .validate_storage_len(in_cells.len())
            .map_err(map_leto_error)?;
        output
            .layout
            .validate_storage_len(out_cells.len())
            .map_err(map_leto_error)?;
        for lane in 0..lanes {
            let mut in_coord = [0usize; 2];
            in_coord[other] = lane;
            let mut out_coord = [0usize; 2];
            out_coord[other] = lane;

            for out_idx in 0..out_len {
                let (lower, frac) = source_coordinate::<T>(out_idx, out_len, in_len)?;

                in_coord[axis] = lower;
                let lower_offset = input.layout.offset_of(in_coord).map_err(map_leto_error)?;
                let lower_val = in_cells[lower_offset];

                let value = match mode {
                    InterpolationMode::Nearest => {
                        // Round-half-down: `frac < 0.5` keeps `lower`,
                        // `frac >= 0.5` advances to `lower + 1` (clamped).
                        if frac < half {
                            lower_val
                        } else {
                            let upper = (lower + 1).min(in_len - 1);
                            in_coord[axis] = upper;
                            let upper_offset =
                                input.layout.offset_of(in_coord).map_err(map_leto_error)?;
                            in_cells[upper_offset]
                        }
                    }
                    InterpolationMode::Linear => {
                        let upper = (lower + 1).min(in_len - 1);
                        in_coord[axis] = upper;
                        let upper_offset =
                            input.layout.offset_of(in_coord).map_err(map_leto_error)?;
                        let upper_val = in_cells[upper_offset];
                        lower_val + (upper_val - lower_val) * frac
                    }
                };

                out_coord[axis] = out_idx;
                let out_offset = output.layout.offset_of(out_coord).map_err(map_leto_error)?;
                out_cells[out_offset] = value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::source_coordinate;

    #[test]
    fn source_coordinate_preserves_precision_on_large_axes() {
        let (lower, frac) = source_coordinate::<f32>(20_000, 30_000, 20_000).expect("coords");
        let expected_num = 20_000u128 * 19_999u128;
        let expected_den = 29_999u128;
        assert_eq!(
            lower,
            usize::try_from(expected_num / expected_den).expect("fits usize")
        );
        let expected_frac = ((expected_num % expected_den) as f32) / (expected_den as f32);
        assert!(
            (frac - expected_frac).abs() < 1e-6,
            "frac {frac} drifted from {expected_frac}"
        );

        let (last_lower, last_frac) =
            source_coordinate::<f32>(29_999, 30_000, 20_000).expect("last coords");
        assert_eq!(last_lower, 19_999);
        assert_eq!(last_frac, 0.0);
    }
}
