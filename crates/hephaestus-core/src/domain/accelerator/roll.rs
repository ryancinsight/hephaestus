//! CUDA/HIP specialization of the shared roll launch plan.

use core::any::TypeId;

use eunomia::Pod;

use super::device_api::{DeviceApi, LaunchGeometry};
use crate::domain::roll::device::plan_roll;
use crate::{BlockWidth, DialectScalar, KernelDialect, Result, StridedView};

const ENTRY: &str = "roll_kernel";

/// Cache identity of one rank and scalar specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RollKey {
    /// Scalar type of the input and output.
    pub scalar: TypeId,
    /// Number of logical axes.
    pub rank: usize,
}

/// Launch circular shift on a C-family device.
///
/// # Errors
///
/// Returns a typed validation, compilation, or launch error.
pub fn roll_into<D, T, const N: usize>(
    device: &D,
    input: StridedView<'_, D::Buffer<T>, N>,
    shifts: &[isize],
    dims: &[usize],
    output: StridedView<'_, D::Buffer<T>, N>,
) -> Result<()>
where
    D: DeviceApi,
    D::CacheKey: From<RollKey>,
    T: DialectScalar<D::Dialect> + Pod,
{
    let Some(plan) = plan_roll(
        &input,
        shifts,
        dims,
        &output,
        D::buffers_alias(input.buffer, output.buffer),
    )?
    else {
        return Ok(());
    };
    let key = RollKey {
        scalar: TypeId::of::<T>(),
        rank: N,
    };
    let kernel = device.compile_cached(key.into(), ENTRY, roll_source::<D::Dialect, T, N>)?;
    let width = BlockWidth::DEFAULT;
    let geometry = LaunchGeometry::linear(plan.offsets[2].div_ceil(width.get()), width);
    device.launch(
        &kernel,
        geometry,
        &plan,
        &[D::device_ptr(input.buffer), D::device_ptr(output.buffer)],
    )
}

fn roll_source<L: KernelDialect, T: DialectScalar<L>, const N: usize>() -> String {
    let mut axes = String::new();
    // The most significant coordinate equals the quotient left after the
    // inner axes have been decoded. Rank one therefore needs no division.
    for d in (0..N).rev() {
        let coord = if d == 0 {
            "unsigned int c = rem;"
        } else {
            "unsigned int q = rem / axis[0];\n        unsigned int c = rem - q * axis[0];\n        rem = q;"
        };
        use core::fmt::Write;
        write!(
            axes,
            r"    {{
        const unsigned int* axis = meta.axes[{d}];
        {coord}
        unsigned int back = axis[3];
        unsigned int src = c >= back ? c - back : axis[0] - (back - c);
        input_offset += src * axis[1];
        output_offset += c * axis[2];
    }}
"
        )
        .expect("writing to a string");
    }
    let remainder = if N == 0 { "" } else { "unsigned int rem = i;" };
    format!(
        r#"{prelude}struct RollMeta {{
    unsigned int offsets[4];
    unsigned int axes[{slots}][4];
}};

extern "C" __global__ void {ENTRY}(RollMeta meta, const {ty}* input, {ty}* output) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= meta.offsets[2]) {{
        return;
    }}
    {remainder}
    unsigned int input_offset = meta.offsets[0];
    unsigned int output_offset = meta.offsets[1];
{axes}    output[output_offset] = input[input_offset];
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        slots = N.max(1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaC, HipC};

    #[test]
    fn roll_shapes_specialize_scalar_storage_and_coordinate_work() {
        let rank_one = roll_source::<CudaC, f64, 1>();
        assert_eq!(rank_one, roll_source::<HipC, f64, 1>());
        assert!(rank_one.contains("const double* input"));
        assert!(rank_one.contains("axes[1][4]"));
        assert!(!rank_one.contains("rem /"));
        let rank_three = roll_source::<HipC, f64, 3>();
        assert!(rank_three.contains("axes[3][4]"));
        assert_eq!(rank_three.matches("rem /").count(), 2);
        assert!(!rank_three.contains(" % "));
    }
}
