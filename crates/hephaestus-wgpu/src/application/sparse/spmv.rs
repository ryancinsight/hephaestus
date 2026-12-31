//! Sparse matrix-vector product `y = A * x` on WGPU CSR buffers.

use super::GpuCsrMatrix;
use crate::application::linalg::MatmulZero;
use crate::application::pipeline::{cached_pipeline, validate_workgroups_1d, workgroups};
use crate::application::strided::to_u32;
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use crate::infrastructure::pool::PooledBuffer;
use core::marker::PhantomData;
use eunomia::{Pod, Zeroable};
use hephaestus_core::{
    BlockWidth, ComputeDevice, DeviceBuffer, DialectScalar, HephaestusError, Result, Wgsl,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpmvMeta {
    offsets: [u32; 4],
}

struct SparseSpmvKernel<T>(PhantomData<T>);

/// Prepared WGPU CSR matrix-vector product for repeated dispatch.
pub struct PreparedSpmv<T> {
    device: WgpuDevice,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    groups: u32,
    _meta_buffer: PooledBuffer,
    _dummy_buffers: Vec<wgpu::Buffer>,
    marker: PhantomData<T>,
}

impl<T> PreparedSpmv<T> {
    pub(crate) fn device(&self) -> &WgpuDevice {
        &self.device
    }

    pub(crate) fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.groups == 0 {
            return;
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("hephaestus-spmv-prepared"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
    }

    /// Dispatch the prepared sparse matrix-vector product.
    pub fn dispatch(&self) {
        if self.groups == 0 {
            return;
        }

        let mut encoder =
            self.device
                .inner()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("hephaestus-spmv-prepared"),
                });
        self.encode(&mut encoder);
        let _flush_result = self.device.flush_batch();
        self.device.queue().submit(Some(encoder.finish()));
    }
}

fn spmv_shader_source<T: DialectScalar<Wgsl> + MatmulZero>(width: BlockWidth) -> String {
    format!(
        r#"{prelude}
struct SpmvMeta {{
    offsets: vec4<u32>,
}}

@group(0) @binding(0) var<uniform> sparse_meta: SpmvMeta;
@group(0) @binding(1) var<storage, read> values: array<{ty}>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> x: array<{ty}>;
@group(0) @binding(4) var<storage, read_write> y: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let row = gid.x;
    if (row >= sparse_meta.offsets.y) {{
        return;
    }}

    let row_ptr = sparse_meta.offsets.x;
    let begin = indices[row_ptr + row];
    let end = indices[row_ptr + row + 1u];
    var acc = {ty}({zero});
    for (var idx = begin; idx < end; idx = idx + 1u) {{
        acc = acc + values[idx] * x[indices[idx]];
    }}
    y[row] = acc;
}}
"#,
        prelude = T::PRELUDE,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
        zero = T::WGSL_ZERO,
    )
}

fn dummy_storage_buffer(device: &WgpuDevice, label: &'static str) -> wgpu::Buffer {
    device.inner().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

/// Prepare `y = A · x` for repeated dispatch into a fixed output buffer.
pub fn prepare_spmv<T: DialectScalar<Wgsl> + MatmulZero + Pod>(
    device: &WgpuDevice,
    a: &GpuCsrMatrix<T>,
    x: &WgpuBuffer<T>,
    y: &WgpuBuffer<T>,
) -> Result<PreparedSpmv<T>> {
    if !a.values().belongs_to(&device.pipeline_cache)
        || !a.indices().belongs_to(&device.pipeline_cache)
        || !x.belongs_to(&device.pipeline_cache)
        || !y.belongs_to(&device.pipeline_cache)
    {
        return Err(HephaestusError::DispatchFailed {
            message: "spmv operands must belong to the dispatch device".to_string(),
        });
    }
    if y.aliases(x) || y.aliases(a.values()) {
        return Err(HephaestusError::DispatchFailed {
            message: "spmv output buffer must not alias input or matrix values".to_string(),
        });
    }
    let (nrows, ncols) = a.shape();
    if x.len() != ncols {
        return Err(HephaestusError::LengthMismatch {
            host_len: ncols,
            device_len: x.len(),
        });
    }
    if y.len() != nrows {
        return Err(HephaestusError::LengthMismatch {
            host_len: nrows,
            device_len: y.len(),
        });
    }

    let width = BlockWidth::DEFAULT;
    let groups = validate_workgroups_1d(device, workgroups(nrows, width)?, "hephaestus-spmv")?;
    let meta = SpmvMeta {
        offsets: [
            to_u32(a.row_ptr_offset(), "CSR row pointer offset")?,
            to_u32(nrows, "CSR row count")?,
            0,
            0,
        ],
    };
    let pipeline = cached_pipeline(
        device,
        (
            std::any::TypeId::of::<SparseSpmvKernel<T>>(),
            std::any::TypeId::of::<T>(),
            width.get(),
        ),
        "hephaestus-spmv",
        || spmv_shader_source::<T>(width),
    );
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<SpmvMeta>(1)?)?;

    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(&meta));
    let mut dummy_buffers = Vec::new();
    let values_binding = if a.values().buffer.size() == 0 {
        let buf = dummy_storage_buffer(device, "hephaestus-spmv-dummy-values");
        let idx = dummy_buffers.len();
        dummy_buffers.push(buf);
        (true, idx)
    } else {
        (false, 0)
    };
    let x_binding = if x.buffer.size() == 0 {
        let buf = dummy_storage_buffer(device, "hephaestus-spmv-dummy-x");
        let idx = dummy_buffers.len();
        dummy_buffers.push(buf);
        (true, idx)
    } else {
        (false, 0)
    };
    let y_binding = if y.buffer.size() == 0 {
        let buf = dummy_storage_buffer(device, "hephaestus-spmv-dummy-y");
        let idx = dummy_buffers.len();
        dummy_buffers.push(buf);
        (true, idx)
    } else {
        (false, 0)
    };
    let values_res = if values_binding.0 {
        dummy_buffers[values_binding.1].as_entire_binding()
    } else {
        a.values().buffer.as_entire_binding()
    };
    let x_res = if x_binding.0 {
        dummy_buffers[x_binding.1].as_entire_binding()
    } else {
        x.buffer.as_entire_binding()
    };
    let y_res = if y_binding.0 {
        dummy_buffers[y_binding.1].as_entire_binding()
    } else {
        y.logical_binding()
    };
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-spmv-prepared"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: values_res,
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a.indices().buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: x_res,
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: y_res,
                },
            ],
        });

    Ok(PreparedSpmv {
        device: device.clone(),
        pipeline,
        bind_group,
        groups,
        _meta_buffer: meta_buffer,
        _dummy_buffers: dummy_buffers,
        marker: PhantomData,
    })
}

/// Compute `y = A · x` into a pre-allocated output buffer `y` (length `nrows`).
pub fn spmv_into<T: DialectScalar<Wgsl> + MatmulZero + Pod>(
    device: &WgpuDevice,
    a: &GpuCsrMatrix<T>,
    x: &WgpuBuffer<T>,
    y: &mut WgpuBuffer<T>,
) -> Result<()> {
    let (nrows, ncols) = a.shape();
    if x.len() != ncols {
        return Err(HephaestusError::LengthMismatch {
            host_len: ncols,
            device_len: x.len(),
        });
    }
    if y.len() != nrows {
        return Err(HephaestusError::LengthMismatch {
            host_len: nrows,
            device_len: y.len(),
        });
    }
    if nrows == 0 {
        return Ok(());
    }

    prepare_spmv(device, a, x, y)?.dispatch();
    Ok(())
}

/// Compute `y = A · x`, allocating the result buffer.
pub fn spmv<T: DialectScalar<Wgsl> + MatmulZero + Pod>(
    device: &WgpuDevice,
    a: &GpuCsrMatrix<T>,
    x: &WgpuBuffer<T>,
) -> Result<WgpuBuffer<T>> {
    let (nrows, _) = a.shape();
    let mut y = device.alloc_uninitialized::<T>(nrows)?;
    spmv_into(device, a, x, &mut y)?;
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spmv_f16_shader_emits_prelude_and_uses_uniform_row_bound() {
        let src = spmv_shader_source::<eunomia::F16>(BlockWidth::DEFAULT);
        assert!(src.starts_with("enable f16;"));
        assert!(src.contains("if (row >= sparse_meta.offsets.y)"));
        assert!(!src.contains("arrayLength(&y)"));
    }

    #[test]
    fn spmv_handles_all_zero_csr_empty_cols_and_rejects_alias() {
        let Ok(device) = WgpuDevice::try_default("r5-spmv-test") else {
            return;
        };
        let a = GpuCsrMatrix::from_parts(&device, &[] as &[f32], &[], &[0, 0, 0, 0], 3, 4)
            .expect("all-zero csr");
        let x = device.upload(&[1.0_f32, 2.0, 3.0, 4.0]).expect("x");
        let y = spmv(&device, &a, &x).expect("all-zero spmv");
        assert_eq!(
            device.download_owned(&y).expect("dl"),
            vec![0.0_f32, 0.0, 0.0]
        );

        let a_empty_cols = GpuCsrMatrix::from_parts(&device, &[] as &[f32], &[], &[0, 0, 0], 2, 0)
            .expect("ncols=0 csr");
        let x_empty = device.alloc_uninitialized::<f32>(0).expect("x_empty");
        let y_empty = spmv(&device, &a_empty_cols, &x_empty).expect("ncols=0 spmv");
        assert_eq!(
            device.download_owned(&y_empty).expect("dl"),
            vec![0.0_f32, 0.0]
        );

        let a_sq =
            GpuCsrMatrix::from_parts(&device, &[1.0_f32], &[0], &[0, 1, 1], 2, 2).expect("sq csr");
        let aliased = device.upload(&[1.0_f32, 2.0]).expect("aliased");
        assert!(prepare_spmv(&device, &a_sq, &aliased, &aliased).is_err());
    }
}
