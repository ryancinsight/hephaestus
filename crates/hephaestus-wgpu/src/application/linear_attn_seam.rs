//! WGPU implementation of [`hephaestus_core::LinearAttentionOps`].
//!
//! Computes batched unit lower-triangular matrix inversion (`T = L^{-1}`) in a
//! single fused compute dispatch using per-column forward substitution in
//! `f32` for both `f32` and `eunomia::F16`.
//!
//! - Uses `DynamicLayoutKind::ElemUnary` (`[dyn_uniform, ro, rw]`) so repeated
//!   batched dispatches hit `BindGroupCache`.
//! - Uses zero `var<workgroup>` shared memory (well under Metal's 16,352-byte
//!   limit) and two workgroup/register specializations (`n_cap = 32` and `64`).
//! - Dispatches batch indices via `workgroups_2d` so `batch > 65,535` works
//!   within WebGPU's per-dimension workgroup limit.

use std::any::TypeId;

use eunomia::{F16, Pod, Zeroable};
use hephaestus_core::{
    DeviceBuffer, DeviceFeature, DialectScalar, HephaestusError, LinearAttentionOps, Result, Wgsl,
    validate_unit_lower_tri_shape,
};

use crate::application::pipeline::{cached_pipeline_with_layout, workgroups_2d};
use crate::application::strided::to_u32;
use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UnitLowerTriMeta {
    batch: u32,
    n: u32,
    grid_x: u32,
    _pad: u32,
}

const _: () = assert!(core::mem::size_of::<UnitLowerTriMeta>() == 16);

struct UnitLowerTriKernel;

/// WGPU device marker implementing [`LinearAttentionOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuLinearAttentionOps;

fn invert_unit_lower_tri_shader<T: DialectScalar<Wgsl>>(n_cap: usize) -> String {
    let ty = T::TYPE_TOKEN;
    let prelude = T::PRELUDE;
    format!(
        r#"{prelude}struct UnitLowerTriMeta {{
    batch: u32,
    n: u32,
    grid_x: u32,
    _pad: u32,
}}

@group(0) @binding(0) var<uniform> params: UnitLowerTriMeta;
@group(0) @binding(1) var<storage, read> a: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({n_cap})
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let b = wid.y * params.grid_x + wid.x;
    let col = lid.x;
    if (b >= params.batch || col >= params.n) {{
        return;
    }}

    let n = params.n;
    let base = b * n * n;
    var col_vals: array<f32, {n_cap}>;

    for (var r: u32 = 0u; r < col; r = r + 1u) {{
        col_vals[r] = 0.0;
    }}
    col_vals[col] = 1.0;

    for (var r: u32 = col + 1u; r < n; r = r + 1u) {{
        var acc: f32 = 0.0;
        let row_base = base + r * n;
        for (var k: u32 = col; k < r; k = k + 1u) {{
            acc = acc + f32(a[row_base + k]) * col_vals[k];
        }}
        col_vals[r] = -acc;
    }}

    for (var r: u32 = 0u; r < n; r = r + 1u) {{
        out[base + r * n + col] = {ty}(col_vals[r]);
    }}
}}
"#
    )
}

fn unit_lower_tri_pipeline<T: DialectScalar<Wgsl>>(
    device: &WgpuDevice,
    n_cap: usize,
) -> wgpu::ComputePipeline {
    let n_cap_u32 = u32::try_from(n_cap).expect("n_cap fits u32");
    let bgl = device.dynamic_bind_group_layout(DynamicLayoutKind::ElemUnary);
    cached_pipeline_with_layout(
        device,
        (
            TypeId::of::<UnitLowerTriKernel>(),
            TypeId::of::<T>(),
            n_cap_u32,
        ),
        "hephaestus-invert-unit-lower-tri",
        bgl,
        || invert_unit_lower_tri_shader::<T>(n_cap),
    )
}

fn dispatch_invert_unit_lower_tri<T: DialectScalar<Wgsl> + Pod>(
    device: &WgpuDevice,
    a: &WgpuBuffer<T>,
    out: &WgpuBuffer<T>,
    batch: usize,
    n: usize,
) -> Result<()> {
    // Reject aliasing before any zero-dimension early return.
    if out.aliases(a) {
        return Err(HephaestusError::InvalidConfiguration {
            message: "invert_unit_lower_tri output buffer must not alias input".to_string(),
        });
    }
    validate_unit_lower_tri_shape(a.len(), out.len(), batch, n)?;
    if batch == 0 || n == 0 {
        return Ok(());
    }
    if TypeId::of::<T>() == TypeId::of::<F16>()
        && !device.supports_device_feature(DeviceFeature::ShaderF16)
    {
        return Err(HephaestusError::Unsupported {
            message: "invert_unit_lower_tri F16 requires DeviceFeature::ShaderF16".to_string(),
        });
    }
    let _ = to_u32(a.len(), "invert_unit_lower_tri a.len")?;
    let batch_u32 = to_u32(batch, "invert_unit_lower_tri batch")?;
    let n_u32 = to_u32(n, "invert_unit_lower_tri n")?;
    let (grid_x, grid_y) = workgroups_2d(batch_u32)?;
    let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
    if grid_x > max_wg || grid_y > max_wg {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "invert_unit_lower_tri dispatch grid ({grid_x}, {grid_y}, 1) exceeds max_compute_workgroups_per_dimension={max_wg}"
            ),
        });
    }
    let n_cap = if n <= 32 { 32 } else { 64 };

    let meta = UnitLowerTriMeta {
        batch: batch_u32,
        n: n_u32,
        grid_x,
        _pad: 0,
    };

    let pipeline = unit_lower_tri_pipeline::<T>(device, n_cap);
    let meta_binding = device.stage_uniform(eunomia::layout::bytes_of(&meta))?;
    let (u_buf, u_size, u_off, cacheable) = meta_binding.dynamic_binding();
    let bg = device.cached_dynamic_bind_group(
        DynamicLayoutKind::ElemUnary,
        "hephaestus-invert-unit-lower-tri",
        &[(u_buf, u_size), (&a.buffer, None), (&out.buffer, None)],
        cacheable,
    );

    device.submit_pass_or_batch_retained(
        "hephaestus-invert-unit-lower-tri",
        meta_binding.into_retained(),
        |pass| {
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[u_off]);
            pass.dispatch_workgroups(grid_x, grid_y, 1);
        },
    )
}

macro_rules! impl_wgpu_linear_attn {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl LinearAttentionOps<WgpuDevice, $ty> for WgpuLinearAttentionOps {
                fn invert_unit_lower_tri_into(
                    &self,
                    device: &WgpuDevice,
                    a: &WgpuBuffer<$ty>,
                    out: &WgpuBuffer<$ty>,
                    batch: usize,
                    n: usize,
                ) -> Result<()> {
                    dispatch_invert_unit_lower_tri(device, a, out, batch, n)
                }
            }
        )+
    };
}

impl_wgpu_linear_attn!(f32, F16);

#[cfg(test)]
mod tests {
    use super::*;
    use hephaestus_core::ComputeDevice;

    #[test]
    fn unit_lower_tri_shader_emits_f16_prelude_and_no_workgroup_mem() {
        for n_cap in [32_usize, 64] {
            let src_f16 = invert_unit_lower_tri_shader::<F16>(n_cap);
            assert!(src_f16.starts_with("enable f16;"), "{src_f16}");
            assert!(!src_f16.contains("var<workgroup>"), "{src_f16}");
            assert!(
                src_f16.contains(&format!("@workgroup_size({n_cap})")),
                "{src_f16}"
            );
            assert!(
                src_f16.contains(&format!("var col_vals: array<f32, {n_cap}>;")),
                "{src_f16}"
            );
        }
    }

    #[test]
    fn unit_lower_tri_rejects_aliasing_even_on_zero_dim() {
        let Ok(device) = WgpuDevice::try_default_with_limits(
            "hephaestus-trinv-alias-test",
            wgpu::Limits::default(),
        ) else {
            return;
        };
        let buf = device.upload(&[1.0_f32; 4]).expect("buf");
        let err = WgpuLinearAttentionOps
            .invert_unit_lower_tri_into(&device, &buf, &buf, 1, 2)
            .expect_err("aliasing must fail");
        assert!(matches!(err, HephaestusError::InvalidConfiguration { .. }));

        let err_zero = WgpuLinearAttentionOps
            .invert_unit_lower_tri_into(&device, &buf, &buf, 0, 2)
            .expect_err("aliasing on zero-dim must fail");
        assert!(matches!(
            err_zero,
            HephaestusError::InvalidConfiguration { .. }
        ));
    }
}
