pub use hephaestus_core::{MaxOp, MinOp, ProdOp, SumOp};

mod axis;
mod full;
mod mean;
mod named;
mod plan;
mod shaders;

#[cfg(test)]
pub(crate) use axis::is_dense_scalar_layout;
pub use axis::{reduce_axis, reduce_axis_into};
pub use full::{reduction, reduction_with_width};
pub use mean::{mean_axis, mean_axis_into};
pub use named::{
    max_axis, max_axis_into, min_axis, min_axis_into, prod_axis, prod_axis_into, sum_axis,
    sum_axis_into,
};
pub(crate) use plan::{
    axis_len, axis3_len, launch_axis_dispatch, launch_axis3_dispatch, plan_axis_reduction_dispatch,
    plan_axis_reduction3_dispatch, reject_empty_axis,
};
pub(crate) use shaders::{
    axis_reduction_shader_source, axis_reduction3_shader_source, mean_axis_shader_source,
    mean_axis3_shader_source, shader_source,
};

#[cfg(test)]
mod tests;
