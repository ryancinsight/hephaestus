//! Shared validation and packed argument layout for accelerator roll.

use eunomia::{Pod, Zeroable};

use super::validate_roll_shape;
use crate::{
    DeviceBuffer, HephaestusError, MAX_STRIDED_RANK, Result, StridedView, map_layout_err, to_u32,
};

/// Packed roll metadata shared by C-family and WGSL kernels.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RollDispatch {
    /// Input origin, output origin, logical cell count, and padding.
    pub offsets: [u32; 4],
    /// Extent, input stride bits, output stride bits, and back-shift per axis.
    pub axes: [[u32; 4]; MAX_STRIDED_RANK],
}

const _: () = assert!(core::mem::size_of::<RollDispatch>() == 144);

/// Validate and pack a GPU roll, returning no launch for an empty output.
///
/// # Errors
///
/// Returns a typed error for invalid geometry, layouts, aliasing, or device
/// index bounds.
pub fn plan_roll<T, B: DeviceBuffer<T>, const N: usize>(
    input: &StridedView<'_, B, N>,
    shifts: &[isize],
    dims: &[usize],
    output: &StridedView<'_, B, N>,
    aliases: bool,
) -> Result<Option<RollDispatch>> {
    const { assert!(N <= MAX_STRIDED_RANK, "roll dispatch supports rank <= 8") };
    let shape = input.layout.shape();
    validate_roll_shape(shape, shifts, dims, output.layout.shape())?;
    input
        .layout
        .validate_storage_len(input.buffer.len())
        .map_err(map_layout_err)?;
    output
        .layout
        .validate_storage_len(output.buffer.len())
        .map_err(map_layout_err)?;
    if !output.layout.is_injective().map_err(map_layout_err)? {
        return Err(HephaestusError::DispatchFailed {
            message: "roll output layout must be non-overlapping".to_string(),
        });
    }
    if aliases {
        return Err(HephaestusError::DispatchFailed {
            message: "roll output buffer must not alias the input buffer".to_string(),
        });
    }
    let count = output.layout.checked_size().map_err(map_layout_err)?;
    if count == 0 {
        return Ok(None);
    }

    // Addresses are accumulated modulo 2^32 in the shaders. The validated
    // final physical offsets all fit in that width, so the modular result
    // is exact even for negative strides or wrapped intermediate terms.
    for (layout, label) in [(input.layout, "input"), (output.layout, "output")] {
        let (_, max) = layout.checked_min_max_offsets().map_err(map_layout_err)?;
        if u32::try_from(max).is_err() {
            return Err(HephaestusError::DispatchFailed {
                message: format!("roll {label} address {max} exceeds u32 range"),
            });
        }
    }
    let offsets = [
        to_u32(input.layout.offset(), "input offset")?,
        to_u32(output.layout.offset(), "output offset")?,
        to_u32(count, "dispatch size")?,
        0,
    ];

    // The number of slice entries and each shift fit in an isize, so the
    // sum fits in i128. Fold duplicate dimensions before taking any modulo.
    let mut totals = [0_i128; N];
    for (&shift, &dim) in shifts.iter().zip(dims) {
        totals[dim] += shift as i128;
    }
    let mut axes = [[0; 4]; MAX_STRIDED_RANK];
    let pack_stride = |stride: isize| {
        i32::try_from(stride)
            .map(|value| u32::from_ne_bytes(value.to_ne_bytes()))
            .map_err(|_| HephaestusError::DispatchFailed {
                message: format!("roll stride {stride} exceeds i32 range"),
            })
    };
    for (d, &extent) in shape.iter().enumerate() {
        let extent = to_u32(extent, "dimension")?;
        let reduced = totals[d].rem_euclid(i128::from(extent));
        axes[d] = [
            extent,
            pack_stride(input.layout.strides()[d])?,
            pack_stride(output.layout.strides()[d])?,
            u32::try_from(reduced).expect("normalized shift fits its u32 extent"),
        ];
    }
    Ok(Some(RollDispatch { offsets, axes }))
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use leto::Layout;

    struct Buffer(usize);
    impl DeviceBuffer<u32> for Buffer {
        fn len(&self) -> usize {
            self.0
        }

        fn tier(&self) -> themis::MemoryTier {
            themis::MemoryTier::Dram
        }
    }

    #[test]
    fn roll_dispatch_checks_final_addresses_and_packs_negative_strides() {
        let limit = usize::try_from(u32::MAX).expect("u32 fits");
        let input = Buffer(limit + 2);
        let output = Buffer(2);
        let dense = Layout::c_contiguous([2]).expect("dense output");
        let reversed = Layout::try_new([2], [-1], limit).expect("reversed input");
        let out = StridedView::new(&output, &dense);
        let plan = plan_roll(
            &StridedView::new(&input, &reversed),
            &[1],
            &[0],
            &out,
            false,
        )
        .expect("valid unsigned addresses")
        .expect("nonempty");
        assert_eq!(plan.offsets, [u32::MAX, 0, 2, 0]);
        assert_eq!(plan.axes[0], [2, u32::MAX, 1, 1]);
        assert_eq!(plan.offsets[0].wrapping_add(plan.axes[0][1]), u32::MAX - 1);

        let too_high = Layout::try_new([2], [1], limit).expect("valid host layout");
        assert!(matches!(
            plan_roll(&StridedView::new(&input, &too_high), &[1], &[0], &out, false),
            Err(HephaestusError::DispatchFailed { message }) if message.contains("address")
        ));
    }
}
