use core::any::TypeId;
use std::sync::{Arc, Mutex};

use eunomia::Pod;
use hephaestus_core::{
    BlockWidth, CombineExpr, ComputeDevice, CudaC, HephaestusError, IdentityToken, Result, SumOp,
};

use crate::CudaDevice;
use crate::application::pipeline::{
    LaunchConfig, PipelineKey, SafeCachedKernel, cached_kernel, launch_kernel,
};
use crate::application::strided::StridedOperand;
use crate::infrastructure::buffer::CudaBuffer;

use super::axis_shader;
use super::plan::{AxisPlan, PassPlan, axis_len, reject_empty_axis, validate_axis};

pub(crate) fn prepare_axis_program<Op, T>(
    device: &CudaDevice,
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
    mean: bool,
) -> Result<Option<AxisProgram<T>>>
where
    Op: CombineExpr<CudaC>,
    T: Pod + IdentityToken<Op, CudaC>,
{
    if mean {
        reject_empty_axis(axis_len(input, axis)?, "mean_axis", axis)?;
    }
    let Some(dispatch) = validate_axis(input, axis, output, width)? else {
        return Ok(None);
    };

    // Preserve evaluation order for custom combines, extrema, products and
    // reduced-precision accumulators. The tree changes sums' rounding order.
    let parallel = TypeId::of::<Op>() == TypeId::of::<SumOp>()
        && [TypeId::of::<f32>(), TypeId::of::<f64>()].contains(&TypeId::of::<T>());
    let plan = AxisPlan::new(dispatch, axis, width, parallel);
    let output = AxisPass::prepare::<Op, T>(device, plan.output, mean)?;
    let partials = plan
        .partials
        .map(|pass| -> Result<_> {
            Ok(PartialPass {
                kernel: AxisPass::prepare::<Op, T>(device, pass, false)?,
                buffer: device.alloc_uninitialized::<T>(pass.groups as usize)?,
                submission: Mutex::new(()),
            })
        })
        .transpose()?;
    Ok(Some(AxisProgram {
        width,
        output,
        partials,
    }))
}

struct AxisPass {
    plan: PassPlan,
    kernel: Arc<SafeCachedKernel>,
}

impl AxisPass {
    fn prepare<Op: CombineExpr<CudaC>, T: IdentityToken<Op, CudaC>>(
        device: &CudaDevice,
        plan: PassPlan,
        mean: bool,
    ) -> Result<Self> {
        let key = PipelineKey::AxisReduction {
            op: TypeId::of::<Op>(),
            scalar: TypeId::of::<T>(),
            block_width: plan.block_width,
            mean,
        };
        let kernel = cached_kernel(device, key, "axis_reduction_kernel", || {
            axis_shader::source::<Op, T>(plan.block_width, mean)
        })?;
        Ok(Self { plan, kernel })
    }

    fn dispatch<T>(
        &self,
        device: &CudaDevice,
        width: BlockWidth,
        input: &CudaBuffer<T>,
        output: &CudaBuffer<T>,
    ) -> Result<()> {
        let mut meta = self.plan.meta;
        let mut input = input.raw();
        let mut output = output.raw();
        let mut args = [
            core::ptr::from_mut(&mut meta).cast(),
            core::ptr::from_mut(&mut input).cast(),
            core::ptr::from_mut(&mut output).cast(),
        ];
        launch_kernel(
            device,
            &self.kernel,
            LaunchConfig::linear(self.plan.groups, width),
            &mut args,
        )
    }
}

struct PartialPass<T> {
    kernel: AxisPass,
    buffer: CudaBuffer<T>,
    submission: Mutex<()>,
}

pub(crate) struct AxisProgram<T> {
    width: BlockWidth,
    output: AxisPass,
    partials: Option<PartialPass<T>>,
}

impl<T> AxisProgram<T> {
    pub(crate) fn dispatch(
        &self,
        device: &CudaDevice,
        input: &CudaBuffer<T>,
        output: &CudaBuffer<T>,
    ) -> Result<()> {
        let Some(partials) = &self.partials else {
            return self.output.dispatch(device, self.width, input, output);
        };
        // The driver orders execution on the legacy null stream. Keep the
        // two submissions together when callers share a prepared plan.
        let _guard = partials
            .submission
            .lock()
            .map_err(|_| HephaestusError::DispatchFailed {
                message: "CUDA axis reduction submission lock poisoned".to_owned(),
            })?;
        partials
            .kernel
            .dispatch(device, self.width, input, &partials.buffer)?;
        self.output
            .dispatch(device, self.width, &partials.buffer, output)
    }
}
