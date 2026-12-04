//! ROCm adapter to the shared C-family roll launch.

use eunomia::Pod;
use hephaestus_core::domain::accelerator::roll::roll_into;
use hephaestus_core::{DialectScalar, HipC, Result, RollOps, StridedView};

use crate::{RocmBuffer, RocmDevice};

/// ROCm device marker implementing [`RollOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmRollOps;

impl<T: DialectScalar<HipC> + Pod> RollOps<RocmDevice, T> for RocmRollOps {
    fn roll_into<const N: usize>(
        &self,
        device: &RocmDevice,
        input: StridedView<'_, RocmBuffer<T>, N>,
        shifts: &[isize],
        dims: &[usize],
        output: StridedView<'_, RocmBuffer<T>, N>,
    ) -> Result<()> {
        roll_into(device, input, shifts, dims, output)
    }
}
