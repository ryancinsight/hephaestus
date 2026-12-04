//! CUDA adapter to the shared C-family roll launch.

use eunomia::Pod;
use hephaestus_core::domain::accelerator::roll::roll_into;
use hephaestus_core::{CudaC, DialectScalar, Result, RollOps, StridedView};

use crate::{CudaBuffer, CudaDevice};

/// CUDA device marker implementing [`RollOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaRollOps;

impl<T: DialectScalar<CudaC> + Pod> RollOps<CudaDevice, T> for CudaRollOps {
    fn roll_into<const N: usize>(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, N>,
        shifts: &[isize],
        dims: &[usize],
        output: StridedView<'_, CudaBuffer<T>, N>,
    ) -> Result<()> {
        roll_into(device, input, shifts, dims, output)
    }
}
