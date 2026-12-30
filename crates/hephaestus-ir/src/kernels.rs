//! Reusable production compute kernels constructed with [`ComputeBuilder`].
//!
//! Each kernel compiles directly through [`crate::SpirvTarget`],
//! [`crate::WgslIrTarget`], [`crate::MslTarget`], [`crate::HlslTarget`], and
//! [`crate::PtxTarget`] without any `naga` dependency.

use crate::error::Result;
use crate::ir::{
    BinaryOp, BufferAccess, BuiltinId, CompareOp, ComputeBuilder, ComputeModule, LogicalOp,
    UnaryOp, WorkgroupSize,
};
use crate::scalar::{IrType, ScalarType};

/// Build a typed `f32` SAXPY kernel: `y[i] = fma(alpha, x[i], beta * y[i])`.
///
/// Bindings (`@group(0)`):
/// - `binding(0)`: `x: array<f32>` (`ReadOnly`)
/// - `binding(1)`: `y: array<f32>` (`ReadWrite`)
/// - `binding(2)`: `params: uniform { len: u32, alpha: f32, beta: f32, pad0: u32 }` (16 bytes)
///
/// # Errors
/// Returns [`crate::IrError`] if `workgroup_x` is invalid (`0` or `> 1024`).
pub fn build_saxpy_f32_kernel(workgroup_x: u32) -> Result<ComputeModule> {
    let mut b = ComputeBuilder::new("saxpy_f32", WorkgroupSize::new_1d(workgroup_x));
    let buf_x = b.storage_buffer::<f32>("x", 0, 0, BufferAccess::ReadOnly);
    let buf_y = b.storage_buffer::<f32>("y", 0, 1, BufferAccess::ReadWrite);
    let params = b.uniform_buffer(
        "params",
        0,
        2,
        &[
            ("len", IrType::Scalar(ScalarType::U32)),
            ("alpha", IrType::Scalar(ScalarType::F32)),
            ("beta", IrType::Scalar(ScalarType::F32)),
            ("pad0", IrType::Scalar(ScalarType::U32)),
        ],
    );

    let gid = b.builtin(BuiltinId::GlobalIdX);
    let len = b.load_uniform::<u32>(params, 0);
    let oob = b.compare(CompareOp::Ge, gid, len);
    b.if_then(oob, |b| {
        b.ret();
    });

    let alpha = b.load_uniform::<f32>(params, 1);
    let beta = b.load_uniform::<f32>(params, 2);
    let xv = b.load_storage::<f32>(buf_x, gid);
    let yv = b.load_storage::<f32>(buf_y, gid);
    let scaled_y = b.mul(beta, yv);
    let out = b.fma(alpha, xv, scaled_y);
    b.store_storage(buf_y, gid, out);
    b.build()
}

/// Build a typed `f32` unary map kernel: `dst[i] = op(src[i])`.
///
/// Bindings (`@group(0)`):
/// - `binding(0)`: `src: array<f32>` (`ReadOnly`)
/// - `binding(1)`: `dst: array<f32>` (`ReadWrite`)
/// - `binding(2)`: `params: uniform { len: u32, pad0: u32, pad1: u32, pad2: u32 }` (16 bytes)
///
/// # Errors
/// Returns [`crate::IrError`] if `entry_point` or `workgroup_x` is invalid or `op` does not accept `f32`.
pub fn build_unary_map_f32_kernel(
    entry_point: &str,
    op: UnaryOp,
    workgroup_x: u32,
) -> Result<ComputeModule> {
    let mut b = ComputeBuilder::new(entry_point, WorkgroupSize::new_1d(workgroup_x));
    let src = b.storage_buffer::<f32>("src", 0, 0, BufferAccess::ReadOnly);
    let dst = b.storage_buffer::<f32>("dst", 0, 1, BufferAccess::ReadWrite);
    let params = b.uniform_buffer(
        "params",
        0,
        2,
        &[
            ("len", IrType::Scalar(ScalarType::U32)),
            ("pad0", IrType::Scalar(ScalarType::U32)),
            ("pad1", IrType::Scalar(ScalarType::U32)),
            ("pad2", IrType::Scalar(ScalarType::U32)),
        ],
    );

    let gid = b.builtin(BuiltinId::GlobalIdX);
    let len = b.load_uniform::<u32>(params, 0);
    let oob = b.compare(CompareOp::Ge, gid, len);
    b.if_then(oob, |b| {
        b.ret();
    });

    let val = b.load_storage::<f32>(src, gid);
    let res = b.unary(op, val);
    b.store_storage(dst, gid, res);
    b.build()
}

/// Build a tiled workgroup shared-memory parallel tree-reduction sum kernel (`f32`).
///
/// Each workgroup of `workgroup_x` threads (power of two, e.g. 64 or 256) sums its
/// slice of `src` in shared memory using `workgroupBarrier` and writes one partial
/// sum to `partials[workgroup_id.x]`.
///
/// Bindings (`@group(0)`):
/// - `binding(0)`: `src: array<f32>` (`ReadOnly`)
/// - `binding(1)`: `partials: array<f32>` (`ReadWrite`)
/// - `binding(2)`: `params: uniform { len: u32, pad0: u32, pad1: u32, pad2: u32 }` (16 bytes)
///
/// # Errors
/// Returns [`crate::IrError`] if `workgroup_x` is not a power of two in `1..=1024`.
pub fn build_workgroup_reduce_sum_f32_kernel(workgroup_x: u32) -> Result<ComputeModule> {
    if workgroup_x == 0 || !workgroup_x.is_power_of_two() || workgroup_x > 1024 {
        return Err(crate::IrError::InvalidWorkgroupSize {
            x: workgroup_x,
            y: 1,
            z: 1,
            reason: "reduction workgroup_x must be a power of two in 1..=1024",
        });
    }

    let mut b = ComputeBuilder::new("reduce_sum_f32", WorkgroupSize::new_1d(workgroup_x));
    let src = b.storage_buffer::<f32>("src", 0, 0, BufferAccess::ReadOnly);
    let partials = b.storage_buffer::<f32>("partials", 0, 1, BufferAccess::ReadWrite);
    let params = b.uniform_buffer(
        "params",
        0,
        2,
        &[
            ("len", IrType::Scalar(ScalarType::U32)),
            ("pad0", IrType::Scalar(ScalarType::U32)),
            ("pad1", IrType::Scalar(ScalarType::U32)),
            ("pad2", IrType::Scalar(ScalarType::U32)),
        ],
    );
    let smem = b.shared_array::<f32>("smem", workgroup_x);

    let gid = b.builtin(BuiltinId::GlobalIdX);
    let lid = b.builtin(BuiltinId::LocalIdX);
    let wid = b.builtin(BuiltinId::WorkgroupIdX);
    let len = b.load_uniform::<u32>(params, 0);

    let zero_f = b.const_f32(0.0);
    let acc_var = b.declare_var(zero_f);
    let in_bounds = b.compare(CompareOp::Lt, gid, len);
    b.if_then(in_bounds, |b| {
        let v = b.load_storage::<f32>(src, gid);
        b.store_var(acc_var, v);
    });
    let init_val = b.load_var::<f32>(acc_var);
    b.store_shared(smem, lid, init_val);
    b.workgroup_barrier();

    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let init_stride = b.const_u32(workgroup_x / 2);
    let stride_var = b.declare_var(init_stride);

    b.loop_block(|b| {
        let stride = b.load_var::<u32>(stride_var);
        let done = b.compare(CompareOp::Eq, stride, zero_u);
        b.break_if(done);

        let active = b.compare(CompareOp::Lt, lid, stride);
        b.if_then(active, |b| {
            let partner_idx = b.add(lid, stride);
            let lhs = b.load_shared::<f32>(smem, lid);
            let rhs = b.load_shared::<f32>(smem, partner_idx);
            let sum = b.add(lhs, rhs);
            b.store_shared(smem, lid, sum);
        });
        b.workgroup_barrier();

        let next_stride = b.binary(BinaryOp::Shr, stride, one_u);
        b.store_var(stride_var, next_stride);
    });

    let is_leader = b.compare(CompareOp::Eq, lid, zero_u);
    b.if_then(is_leader, |b| {
        let total = b.load_shared::<f32>(smem, zero_u);
        b.store_storage(partials, wid, total);
    });

    b.build()
}

/// Build a 2-D clamped-border box filter kernel over a grayscale `f32` image.
///
/// Directly usable for photogrammetry / vision preprocessing (image pyramids,
/// cost-volume smoothing, depth-map filtering) across all five IR targets.
///
/// Bindings (`@group(0)`):
/// - `binding(0)`: `src: array<f32>` (`ReadOnly`, row-major `width * height`)
/// - `binding(1)`: `dst: array<f32>` (`ReadWrite`, row-major `width * height`)
/// - `binding(2)`: `params: uniform { width: u32, height: u32, radius: i32, pad0: u32 }` (16 bytes)
///
/// # Errors
/// Returns [`crate::IrError`] if workgroup dimensions are invalid.
pub fn build_box_filter_2d_f32_kernel(workgroup_x: u32, workgroup_y: u32) -> Result<ComputeModule> {
    let mut b = ComputeBuilder::new(
        "box_filter_2d_f32",
        WorkgroupSize::new_2d(workgroup_x, workgroup_y),
    );
    let src = b.storage_buffer::<f32>("src", 0, 0, BufferAccess::ReadOnly);
    let dst = b.storage_buffer::<f32>("dst", 0, 1, BufferAccess::ReadWrite);
    let params = b.uniform_buffer(
        "params",
        0,
        2,
        &[
            ("width", IrType::Scalar(ScalarType::U32)),
            ("height", IrType::Scalar(ScalarType::U32)),
            ("radius", IrType::Scalar(ScalarType::I32)),
            ("pad0", IrType::Scalar(ScalarType::U32)),
        ],
    );

    let gx = b.builtin(BuiltinId::GlobalIdX);
    let gy = b.builtin(BuiltinId::GlobalIdY);
    let width = b.load_uniform::<u32>(params, 0);
    let height = b.load_uniform::<u32>(params, 1);
    let radius = b.load_uniform::<i32>(params, 2);

    let oob_x = b.compare(CompareOp::Ge, gx, width);
    let oob_y = b.compare(CompareOp::Ge, gy, height);
    let oob = b.logical(LogicalOp::Or, oob_x, oob_y);
    b.if_then(oob, |b| {
        b.ret();
    });

    let zero_i = b.const_i32(0);
    let one_i = b.const_i32(1);
    let neg_r = b.unary(UnaryOp::Neg, radius);
    let end_r = b.add(radius, one_i);

    let width_i = b.cast::<u32, i32>(width);
    let height_i = b.cast::<u32, i32>(height);
    let max_x = b.sub(width_i, one_i);
    let max_y = b.sub(height_i, one_i);
    let gx_i = b.cast::<u32, i32>(gx);
    let gy_i = b.cast::<u32, i32>(gy);

    let zero_f = b.const_f32(0.0);
    let one_f = b.const_f32(1.0);
    let sum_var = b.declare_var(zero_f);
    let cnt_var = b.declare_var(zero_f);

    b.for_range(neg_r, end_r, one_i, |b, dy| {
        let sy_raw = b.add(gy_i, dy);
        let sy = b.clamp(sy_raw, zero_i, max_y);
        let sy_u = b.cast::<i32, u32>(sy);
        let row_off = b.mul(sy_u, width);

        b.for_range(neg_r, end_r, one_i, |b, dx| {
            let sx_raw = b.add(gx_i, dx);
            let sx = b.clamp(sx_raw, zero_i, max_x);
            let sx_u = b.cast::<i32, u32>(sx);
            let idx = b.add(row_off, sx_u);
            let pix = b.load_storage::<f32>(src, idx);
            let cur_sum = b.load_var::<f32>(sum_var);
            let next_sum = b.add(cur_sum, pix);
            b.store_var(sum_var, next_sum);
            let cur_cnt = b.load_var::<f32>(cnt_var);
            let next_cnt = b.add(cur_cnt, one_f);
            b.store_var(cnt_var, next_cnt);
        });
    });

    let total_sum = b.load_var::<f32>(sum_var);
    let total_cnt = b.load_var::<f32>(cnt_var);
    let mean = b.div(total_sum, total_cnt);
    let out_row = b.mul(gy, width);
    let out_idx = b.add(out_row, gx);
    b.store_storage(dst, out_idx, mean);

    b.build()
}
