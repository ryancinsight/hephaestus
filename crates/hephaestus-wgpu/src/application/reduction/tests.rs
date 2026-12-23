use hephaestus_core::BlockWidth;

use super::shaders::{
    axis_reduction_axis0_tiled_shader_source, axis_reduction_parallel_shader_source,
    axis_reduction3_parallel_shader_source, axis_reduction3_tiled_shader_source, axis0_tile_shape,
    final_reduction_shader_source, mean_axis_parallel_shader_source,
    mean_axis0_tiled_shader_source, mean_axis3_parallel_shader_source,
    mean_axis3_tiled_shader_source, shader_source,
};

#[test]
fn axis_zero_tile_preserves_the_requested_workgroup_width() {
    assert_eq!(axis0_tile_shape(BlockWidth::DEFAULT), (64, 4));
    assert_eq!(
        axis0_tile_shape(BlockWidth::new(32).expect("non-zero width")),
        (32, 1)
    );
}

#[test]
fn f16_reduction_shaders_carry_the_enable_prelude() {
    use hephaestus_core::{MaxOp, MinOp, SumOp};

    let width = BlockWidth::DEFAULT;
    for source in [
        shader_source::<SumOp, eunomia::F16>(width),
        final_reduction_shader_source::<SumOp, eunomia::F16>(width),
        axis_reduction_parallel_shader_source::<SumOp, eunomia::F16>(width, false),
        axis_reduction_parallel_shader_source::<MaxOp, eunomia::F16>(width, true),
        mean_axis_parallel_shader_source::<eunomia::F16>(width),
        axis_reduction_axis0_tiled_shader_source::<SumOp, eunomia::F16>(width, false),
        axis_reduction_axis0_tiled_shader_source::<MinOp, eunomia::F16>(width, true),
        mean_axis0_tiled_shader_source::<eunomia::F16>(width),
        axis_reduction3_parallel_shader_source::<SumOp, eunomia::F16>(width, false),
        axis_reduction3_parallel_shader_source::<MaxOp, eunomia::F16>(width, true),
        axis_reduction3_tiled_shader_source::<SumOp, eunomia::F16>(width, false),
        axis_reduction3_tiled_shader_source::<MinOp, eunomia::F16>(width, true),
        mean_axis3_parallel_shader_source::<eunomia::F16>(width),
        mean_axis3_tiled_shader_source::<eunomia::F16>(width),
    ] {
        assert!(
            source.starts_with("enable f16;"),
            "F16 shader must open with the enable directive"
        );
    }
    // Extremum shaders must emit valid-lane initialization to preserve +/-inf.
    assert!(
        axis_reduction3_parallel_shader_source::<MaxOp, f32>(width, true)
            .contains("var<workgroup> valid: array<u32,")
    );
    assert!(
        axis_reduction3_tiled_shader_source::<MinOp, f32>(width, true)
            .contains("var<workgroup> valid: array<u32,")
    );
    assert!(
        axis_reduction3_tiled_shader_source::<SumOp, f32>(width, false)
            .contains("if (tile_idx >= max_tiles)")
    );
    assert!(mean_axis3_tiled_shader_source::<f32>(width).contains("if (tile_idx >= max_tiles)"));
    // Empty prelude for f32: shader begins directly with the metadata struct, no enable directive.
    assert!(
        shader_source::<SumOp, f32>(width).starts_with("struct ReductionMeta"),
        "f32 shader must not gain a prelude"
    );
}
