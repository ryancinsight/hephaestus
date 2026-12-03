use hephaestus_core::{
    AxisReductionDispatch, BlockWidth, DeviceBuffer, HephaestusError, Result, plan_axis_reduction,
};

use crate::application::strided::StridedOperand;

// Only split when the output count provides too few blocks to fill a GPU.
// Size the tiles to amortize synchronization over several values per lane.
const TARGET_BLOCKS: u32 = 512;
const ITEMS_PER_LANE: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AxisMeta {
    lanes: u32,
    outputs: u32,
    input_offset: u32,
    output_offset: u32,
    axis_stride: i32,
    input_stride: i32,
    output_stride: i32,
    tiles: u32,
    tile_len: u32,
    divisor: u32,
}

const _: () = assert!(core::mem::size_of::<AxisMeta>() == 40);

#[derive(Clone, Copy)]
pub(super) struct PassPlan {
    pub(super) meta: AxisMeta,
    pub(super) groups: u32,
    pub(super) block_width: Option<u32>,
}

pub(super) struct AxisPlan {
    pub(super) output: PassPlan,
    pub(super) partials: Option<PassPlan>,
}

pub(crate) fn axis_len<T>(input: StridedOperand<'_, T, 2>, axis: usize) -> Result<usize> {
    input
        .layout
        .shape()
        .get(axis)
        .copied()
        .ok_or_else(|| HephaestusError::DispatchFailed {
            message: format!("axis {axis} is out of bounds for rank-2 reduction"),
        })
}

pub(crate) fn reject_empty_axis(axis_len: usize, op_name: &'static str, axis: usize) -> Result<()> {
    if axis_len == 0 {
        return Err(HephaestusError::DispatchFailed {
            message: format!("{op_name} is undefined for empty axis {axis}"),
        });
    }
    Ok(())
}

pub(super) fn validate_axis<T>(
    input: StridedOperand<'_, T, 2>,
    axis: usize,
    output: StridedOperand<'_, T, 2>,
    width: BlockWidth,
) -> Result<Option<AxisReductionDispatch>> {
    plan_axis_reduction(
        input.layout,
        input.buffer.len(),
        output.layout,
        output.buffer.len(),
        axis,
        width,
        input.buffer.aliases(output.buffer),
    )
}

impl AxisPlan {
    pub(super) fn new(
        dispatch: AxisReductionDispatch,
        axis: usize,
        width: BlockWidth,
        parallel: bool,
    ) -> Self {
        let source = dispatch.meta;
        let other = 1 - axis;
        let lanes = source.input_shape[axis];
        let outputs = source.offsets[3];
        let block = width.get();
        let axis_stride = source.input_strides[axis];
        let mut meta = AxisMeta {
            lanes,
            outputs,
            input_offset: source.offsets[0],
            output_offset: source.offsets[1],
            axis_stride,
            input_stride: source.input_strides[other],
            output_stride: source.output_strides[other],
            tiles: 1,
            tile_len: lanes,
            divisor: lanes,
        };

        // For shorter axes with a wide reduced stride, serial threads can
        // coalesce across outputs without a block-wide synchronization.
        let use_block = parallel
            && (32..=1024).contains(&block)
            && lanes >= block
            && (axis_stride.unsigned_abs() == 1
                || outputs < block
                || lanes >= block * ITEMS_PER_LANE)
            && outputs <= 0x7fff_ffff;
        let mut output = PassPlan {
            meta,
            groups: if use_block { outputs } else { dispatch.groups },
            block_width: use_block.then_some(block),
        };
        if !use_block {
            return Self {
                output,
                partials: None,
            };
        }

        let target_tiles = TARGET_BLOCKS
            .div_ceil(outputs)
            .min(lanes.div_ceil(block * ITEMS_PER_LANE));
        if target_tiles == 1 {
            return Self {
                output,
                partials: None,
            };
        }

        let tile_len = lanes.div_ceil(target_tiles);
        let tiles = lanes.div_ceil(tile_len);
        // At most 1022 partials across all outputs: splitting requires fewer
        // than TARGET_BLOCKS outputs, and uses ceil(TARGET_BLOCKS / outputs).
        let scratch_stride = i32::try_from(tiles).expect("tile count is bounded by TARGET_BLOCKS");
        meta.tile_len = tile_len;
        meta.tiles = tiles;
        meta.output_offset = 0;
        meta.output_stride = scratch_stride;
        let partials = PassPlan {
            meta,
            groups: outputs * tiles,
            block_width: Some(block),
        };
        output.meta.lanes = tiles;
        output.meta.tile_len = tiles;
        output.meta.input_offset = 0;
        output.meta.axis_stride = 1;
        output.meta.input_stride = scratch_stride;
        Self {
            output,
            partials: Some(partials),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Layout;

    fn plan(lanes: usize, outputs: usize, parallel: bool) -> AxisPlan {
        let width = BlockWidth::DEFAULT;
        let input = Layout::c_contiguous([outputs, lanes]).expect("input");
        let output = Layout::try_new([outputs, 1], [3, 0], 2).expect("output");
        let dispatch = plan_axis_reduction(
            &input,
            lanes * outputs,
            &output,
            outputs * 3,
            1,
            width,
            false,
        )
        .expect("valid reduction")
        .expect("nonempty output");
        AxisPlan::new(dispatch, 1, width, parallel)
    }

    #[test]
    fn short_or_order_sensitive_operations_keep_one_thread_per_output() {
        for serial in [
            plan(17, 8, true),
            plan(1_048_579, 1, false),
            plan(0, 2, true),
        ] {
            assert!(serial.partials.is_none());
            assert!(serial.output.block_width.is_none());
            assert_eq!(serial.output.groups, 1);
        }
    }

    #[test]
    fn long_reductions_bound_scratch_and_retain_the_original_divisor_and_output() {
        for outputs in [1, 3, 511, 512] {
            let lanes = 1_048_579;
            let plan = plan(lanes, outputs, true);
            assert_eq!(plan.output.groups as usize, outputs);
            assert_eq!(plan.output.block_width, Some(256));
            assert_eq!(plan.output.meta.divisor as usize, lanes);
            assert_eq!(plan.output.meta.output_offset, 2);
            assert_eq!(plan.output.meta.output_stride, 3);
            if let Some(partials) = plan.partials {
                assert!(partials.groups <= 1022);
                assert_eq!(
                    partials.groups as usize,
                    outputs * partials.meta.tiles as usize
                );
                assert_eq!(plan.output.meta.lanes, partials.meta.tiles);
                assert_eq!(plan.output.meta.input_stride, partials.meta.output_stride);
                assert!(partials.meta.tiles * partials.meta.tile_len >= lanes as u32);
                assert!((partials.meta.tiles - 1) * partials.meta.tile_len < lanes as u32);
            } else {
                assert_eq!(outputs, 512);
                assert_eq!(plan.output.meta.lanes as usize, lanes);
            }
        }
    }
}
