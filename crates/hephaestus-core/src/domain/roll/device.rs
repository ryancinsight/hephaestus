//! Address planning shared by the rank-eight GPU roll kernels.

use leto::Layout;

use crate::{HephaestusError, MAX_STRIDED_RANK, Result, map_layout_err, pad_shape, to_u32};

/// Packed input to the GPU roll kernels. Physical indices are unsigned
/// element offsets from the beginning of each bound buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, eunomia::Pod, eunomia::Zeroable)]
pub struct RollDeviceMeta {
    shape: [u32; MAX_STRIDED_RANK],
    input_strides: [u32; MAX_STRIDED_RANK],
    output_strides: [u32; MAX_STRIDED_RANK],
    back_shifts: [u32; MAX_STRIDED_RANK],
    // Input minimum, output minimum, dispatch length, reversed-axis masks.
    // Input reversal occupies bits 0..8 and output reversal bits 8..16.
    offsets: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<RollDeviceMeta>() == 144);

impl RollDeviceMeta {
    /// Pack a roll's layouts and shifts for dispatch. Returns `None` for an
    /// empty view. The caller still validates buffer storage and output aliasing.
    ///
    /// # Errors
    ///
    /// Returns a geometry error for invalid shifts, dimensions, or shapes, or a
    /// dispatch error when a layout or logical length exceeds the device's
    /// unsigned 32-bit index range.
    pub fn plan<const N: usize>(
        input: &Layout<N>,
        output: &Layout<N>,
        shifts: &[isize],
        dims: &[usize],
    ) -> Result<Option<Self>> {
        const { assert!(N <= MAX_STRIDED_RANK, "roll dispatch supports rank <= 8") }

        let shape = output.shape();
        let shifts = super::plan_roll_shifts(input.shape(), shifts, dims, shape)?;
        let len = output.checked_size().map_err(map_layout_err)?;
        if len == 0 {
            return Ok(None);
        }
        let dispatch_len = to_u32(len, "roll dispatch size")?;
        // Each axis contributes a nonnegative distance from the minimum in the
        // view. Reversing its coordinate accounts for a negative stride. The
        // maximum bounds every product and partial sum as well as the result.
        let (input_min, input_strides, input_reversed) = pack_layout(input, "input")?;
        let (output_min, output_strides, output_reversed) = pack_layout(output, "output")?;
        let mut back_shifts = [0; MAX_STRIDED_RANK];
        for (axis, shift) in shifts.into_iter().enumerate() {
            back_shifts[MAX_STRIDED_RANK - N + axis] = to_u32(shift, "roll back-shift")?;
        }
        Ok(Some(Self {
            shape: pad_shape(shape)?,
            input_strides,
            output_strides,
            back_shifts,
            offsets: [
                input_min,
                output_min,
                dispatch_len,
                input_reversed | (output_reversed << MAX_STRIDED_RANK),
            ],
        }))
    }

    /// Number of logical output elements to dispatch.
    #[must_use]
    pub const fn dispatch_len(&self) -> u32 {
        self.offsets[2]
    }
}

fn pack_layout<const N: usize>(
    layout: &Layout<N>,
    operand: &str,
) -> Result<(u32, [u32; MAX_STRIDED_RANK], u32)> {
    let (min, max) = layout.checked_min_max_offsets().map_err(map_layout_err)?;
    if u32::try_from(max).is_err() {
        return Err(HephaestusError::DispatchFailed {
            message: format!("roll {operand} maximum offset {max} exceeds u32 range"),
        });
    }
    let mut strides = [0; MAX_STRIDED_RANK];
    let mut reversed = 0;
    for (axis, (extent, stride)) in layout.shape().into_iter().zip(layout.strides()).enumerate() {
        if extent == 1 {
            continue;
        }
        let lane = MAX_STRIDED_RANK - N + axis;
        strides[lane] = to_u32(stride.unsigned_abs(), "roll stride magnitude")?;
        reversed |= u32::from(stride < 0) << lane;
    }
    Ok((to_u32(min, "roll minimum offset")?, strides, reversed))
}

/// Generate the CUDA and HIP roll kernel from the common C-family source.
#[must_use]
pub fn roll_c_source(prelude: &str, ty: &str) -> String {
    format!(
        r#"{prelude}struct RollDeviceMeta {{
    unsigned int shape[8];
    unsigned int input_strides[8];
    unsigned int output_strides[8];
    unsigned int back_shifts[8];
    unsigned int offsets[4];
}};

extern "C" __global__ void roll_kernel(
    RollDeviceMeta meta,
    const {ty}* input,
    {ty}* out
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.offsets[2]) {{
        return;
    }}
    unsigned int rem = i;
    unsigned int in_off = meta.offsets[0];
    unsigned int out_off = meta.offsets[1];
    unsigned int reversed = meta.offsets[3];
    for (int p = 7; p >= 0; --p) {{
        unsigned int extent = meta.shape[p];
        unsigned int c = rem % extent;
        rem = rem / extent;
        unsigned int back = meta.back_shifts[p];
        unsigned int src = c >= back ? c - back : extent - (back - c);
        unsigned int in_c = (reversed & (1u << p)) ? extent - 1u - src : src;
        unsigned int out_c = (reversed & (1u << (p + 8))) ? extent - 1u - c : c;
        in_off += in_c * meta.input_strides[p];
        out_off += out_c * meta.output_strides[p];
    }}
    out[out_off] = input[in_off];
}}
"#,
    )
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    #[test]
    fn roll_accepts_the_last_u32_address_and_ignores_singleton_strides() {
        let last = u32::MAX as usize;
        let input = Layout::try_new([1, 2], [isize::MIN, -(last as isize)], last)
            .expect("reversed input with singleton axis");
        let output = Layout::try_new([1, 2], [isize::MAX, 1], last - 1)
            .expect("padded output with singleton axis");
        let meta = RollDeviceMeta::plan(&input, &output, &[1], &[1])
            .expect("u32 layouts")
            .expect("nonempty roll");
        assert_eq!(meta.offsets, [0, u32::MAX - 1, 2, 1 << 7]);
        assert_eq!(meta.input_strides, [0, 0, 0, 0, 0, 0, 0, u32::MAX]);
        assert_eq!(meta.output_strides, [0, 0, 0, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn roll_rejects_either_layout_whose_last_address_exceeds_u32() {
        let over = Layout::try_new([2], [1], u32::MAX as usize).expect("wide host layout");
        let dense = Layout::try_new([2], [1], 0).expect("dense layout");
        for (input, output, operand) in [(&over, &dense, "input"), (&dense, &over, "output")] {
            let err = RollDeviceMeta::plan(input, output, &[], &[])
                .expect_err("reject address beyond u32::MAX");
            assert!(matches!(err, HephaestusError::DispatchFailed { message }
                if message == format!("roll {operand} maximum offset 4294967296 exceeds u32 range")));
        }
    }

    #[test]
    fn roll_rejects_dispatch_length_beyond_u32_even_when_addresses_fit() {
        let input = Layout::try_new([65_536, 65_536], [0, 0], 0).expect("broadcast input");
        let output = Layout::try_new([65_536, 65_536], [65_536, 1], 0)
            .expect("dense output ending at u32::MAX");
        let err = RollDeviceMeta::plan(&input, &output, &[], &[])
            .expect_err("dispatch length is u32::MAX + 1");
        assert!(matches!(err, HephaestusError::DispatchFailed { .. }));
    }
}
