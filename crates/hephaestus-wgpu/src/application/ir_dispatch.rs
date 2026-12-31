//! Zero-copy `hephaestus-ir` compute pipeline compilation and dispatch over [`WgpuDevice`](crate::WgpuDevice).
//!
//! Lowers typed [`ComputeModule`](hephaestus_ir::ComputeModule) graphs directly
//! through `hephaestus-ir`'s `mnemosyne-arena` [`EmitWorkspace`](hephaestus_ir::EmitWorkspace)
//! and `moirai_sync`-backed [`CompiledKernelCache`](hephaestus_ir::CompiledKernelCache),
//! constructing a [`wgpu::ComputePipeline`] with explicit bind-group layout
//! derived directly from the IR resource declarations.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use hephaestus_core::{HephaestusError, Result};
use hephaestus_ir::{
    BindingKind, BufferAccess, CompiledKernelCache, ComputeModule, EmitWorkspace, IrModuleHash,
    WgslIrTarget, WorkgroupSize,
};

use crate::WgpuDevice;

/// Default maximum cached [`WgpuIrPipeline`] objects retained per [`WgpuDevice`].
pub const DEFAULT_IR_PIPELINE_CACHE_CAPACITY: usize = 256;

/// Bounded, device-scoped cache mapping [`IrModuleHash`] to compiled [`WgpuIrPipeline`].
#[derive(Debug)]
pub struct WgpuIrPipelineCache {
    entries: moirai_sync::sync::ConcurrentHashMap<IrModuleHash, WgpuIrPipeline>,
    order: Mutex<VecDeque<IrModuleHash>>,
    max_entries: usize,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Default for WgpuIrPipelineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl WgpuIrPipelineCache {
    /// Create a pipeline cache bounded to [`DEFAULT_IR_PIPELINE_CACHE_CAPACITY`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_IR_PIPELINE_CACHE_CAPACITY)
    }

    /// Create a pipeline cache bounded to at least 1 entry.
    #[must_use]
    pub fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: moirai_sync::sync::ConcurrentHashMap::new(),
            order: Mutex::new(VecDeque::with_capacity(cap.min(512))),
            max_entries: cap,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Look up a compiled pipeline by IR content hash.
    #[must_use]
    pub fn get(&self, hash: IrModuleHash) -> Option<WgpuIrPipeline> {
        let hit = self.entries.get(&hash).ok().flatten();
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    /// Insert a compiled pipeline with bounded FIFO eviction.
    pub fn insert(&self, hash: IrModuleHash, pipeline: WgpuIrPipeline) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(self.entries.get(&hash), Ok(Some(_))) {
            let _ = self.entries.insert(hash, pipeline);
            return;
        }
        while order.len() >= self.max_entries {
            if let Some(oldest) = order.pop_front() {
                let _ = self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        if let Ok(None) = self.entries.insert(hash, pipeline) {
            order.push_back(hash);
        }
    }

    /// Cumulative cache hits recorded on this device.
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Cumulative cache misses recorded on this device.
    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Clear all cached pipelines on this device.
    pub fn clear(&self) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in order.drain(..) {
            let _ = self.entries.remove(&key);
        }
    }
}

/// A compiled `wgpu` compute pipeline lowered directly from a [`ComputeModule`].
#[derive(Clone)]
pub struct WgpuIrPipeline {
    owner: crate::infrastructure::device::PipelineCache,
    pipeline: Arc<wgpu::ComputePipeline>,
    bind_group_layout: Arc<wgpu::BindGroupLayout>,
    workgroup_size: WorkgroupSize,
    content_hash: IrModuleHash,
    binding_slots: Arc<[u32]>,
}

impl core::fmt::Debug for WgpuIrPipeline {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WgpuIrPipeline")
            .field("workgroup_size", &self.workgroup_size)
            .field("content_hash", &self.content_hash)
            .field("binding_count", &self.binding_slots.len())
            .finish_non_exhaustive()
    }
}

impl WgpuIrPipeline {
    /// Compiled `wgpu::ComputePipeline`.
    #[inline]
    #[must_use]
    pub fn pipeline(&self) -> &wgpu::ComputePipeline {
        &self.pipeline
    }

    /// Group-0 `wgpu::BindGroupLayout` derived from the IR bindings.
    #[inline]
    #[must_use]
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Workgroup dimensions `(x, y, z)` baked into this pipeline.
    #[inline]
    #[must_use]
    pub const fn workgroup_size(&self) -> WorkgroupSize {
        self.workgroup_size
    }

    /// 128-bit IR content hash of the source [`ComputeModule`].
    #[inline]
    #[must_use]
    pub const fn content_hash(&self) -> IrModuleHash {
        self.content_hash
    }

    /// Dispatch this pipeline synchronously on `device` with `buffers` matching the
    /// declared group-0 IR bindings in declaration order.
    ///
    /// # Errors
    /// Returns [`HephaestusError::InvalidConfiguration`] if `buffers.len()` does not match
    /// the kernel's binding count.
    pub fn dispatch_sync(
        &self,
        device: &WgpuDevice,
        buffers: &[&wgpu::Buffer],
        workgroups: [u32; 3],
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.owner, &device.pipeline_cache) {
            return Err(HephaestusError::DispatchFailed {
                message: "WgpuIrPipeline belongs to a different WGPU device".to_string(),
            });
        }
        if buffers.len() != self.binding_slots.len() {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "expected {} buffer bindings for IR pipeline, got {}",
                    self.binding_slots.len(),
                    buffers.len()
                ),
            });
        }
        if workgroups.contains(&0) {
            return Ok(());
        }
        let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
        if workgroups.iter().any(|&w| w > max_wg) {
            return Err(HephaestusError::DispatchFailed {
                message: format!(
                    "IR pipeline workgroups {workgroups:?} exceed device limit {max_wg}"
                ),
            });
        }
        device.flush_batch()?;
        let submission = device.scoped_operation("hephaestus-ir-dispatch", || {
            let bind_group = if buffers.is_empty() {
                device
                    .inner()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hephaestus-ir-bg"),
                        layout: &self.bind_group_layout,
                        entries: &[],
                    })
            } else if buffers.len() <= 16 {
                let entries: [wgpu::BindGroupEntry<'_>; 16] = core::array::from_fn(|i| {
                    let idx = i.min(buffers.len() - 1);
                    wgpu::BindGroupEntry {
                        binding: self.binding_slots[idx],
                        resource: buffers[idx].as_entire_binding(),
                    }
                });
                device
                    .inner()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hephaestus-ir-bg"),
                        layout: &self.bind_group_layout,
                        entries: &entries[..buffers.len()],
                    })
            } else {
                let entries: Vec<wgpu::BindGroupEntry<'_>> = self
                    .binding_slots
                    .iter()
                    .zip(buffers.iter())
                    .map(|(&slot, buf)| wgpu::BindGroupEntry {
                        binding: slot,
                        resource: buf.as_entire_binding(),
                    })
                    .collect();
                device
                    .inner()
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("hephaestus-ir-bg"),
                        layout: &self.bind_group_layout,
                        entries: &entries,
                    })
            };
            let mut encoder =
                device
                    .inner()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("hephaestus-ir-encoder"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hephaestus-ir-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
            }
            Ok(device.queue().submit(Some(encoder.finish())))
        })?;
        let _ = device.inner().poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        });
        Ok(())
    }

    /// Encode this pipeline dispatch into the device's active command batch (or
    /// submit immediately if no batch guard is open), avoiding per-dispatch
    /// queue-submit and poll overhead across multi-kernel pipelines.
    ///
    /// # Errors
    /// Returns [`HephaestusError::InvalidConfiguration`] if `buffers.len()` does
    /// not match the kernel's binding count or [`HephaestusError::DispatchFailed`]
    /// if the pipeline belongs to another device or exceeds workgroup limits.
    pub fn dispatch_batched(
        &self,
        device: &WgpuDevice,
        buffers: &[&wgpu::Buffer],
        workgroups: [u32; 3],
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.owner, &device.pipeline_cache) {
            return Err(HephaestusError::DispatchFailed {
                message: "WgpuIrPipeline belongs to a different WGPU device".to_owned(),
            });
        }
        if buffers.len() != self.binding_slots.len() {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "expected {} buffer bindings for IR pipeline, got {}",
                    self.binding_slots.len(),
                    buffers.len()
                ),
            });
        }
        if workgroups.contains(&0) {
            return Ok(());
        }
        let max_wg = device.cached_limits().max_compute_workgroups_per_dimension;
        if workgroups.iter().any(|&w| w > max_wg) {
            return Err(HephaestusError::DispatchFailed {
                message: format!(
                    "IR pipeline workgroups {workgroups:?} exceed device limit {max_wg}"
                ),
            });
        }
        let bind_group = if buffers.is_empty() {
            device
                .inner()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hephaestus-ir-bg"),
                    layout: &self.bind_group_layout,
                    entries: &[],
                })
        } else if buffers.len() <= 16 {
            let entries: [wgpu::BindGroupEntry<'_>; 16] = core::array::from_fn(|i| {
                let idx = i.min(buffers.len() - 1);
                wgpu::BindGroupEntry {
                    binding: self.binding_slots[idx],
                    resource: buffers[idx].as_entire_binding(),
                }
            });
            device
                .inner()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hephaestus-ir-bg"),
                    layout: &self.bind_group_layout,
                    entries: &entries[..buffers.len()],
                })
        } else {
            let entries: Vec<wgpu::BindGroupEntry<'_>> = self
                .binding_slots
                .iter()
                .zip(buffers.iter())
                .map(|(&slot, buf)| wgpu::BindGroupEntry {
                    binding: slot,
                    resource: buf.as_entire_binding(),
                })
                .collect();
            device
                .inner()
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hephaestus-ir-bg"),
                    layout: &self.bind_group_layout,
                    entries: &entries,
                })
        };
        device.submit_pass_or_batch("hephaestus-ir-pass", [], |pass| {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
        })
    }
}

/// Reusable, `moirai_sync`-cached compiler lowering [`ComputeModule`] graphs into
/// [`WgpuIrPipeline`] objects over a single `mnemosyne-arena` [`EmitWorkspace`].
#[derive(Debug)]
pub struct WgpuIrCompiler {
    workspace: EmitWorkspace,
    cache: CompiledKernelCache,
    layout_entries: Vec<wgpu::BindGroupLayoutEntry>,
}

impl Default for WgpuIrCompiler {
    fn default() -> Self {
        Self::new()
    }
}

impl WgpuIrCompiler {
    /// Create a fresh compiler with a reusable `mnemosyne-arena` workspace and
    /// lock-sharded [`CompiledKernelCache`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            workspace: EmitWorkspace::with_capacity(512, 4096),
            cache: CompiledKernelCache::new(),
            layout_entries: Vec::with_capacity(8),
        }
    }

    /// Access the shared [`CompiledKernelCache`] statistics and entries.
    #[inline]
    #[must_use]
    pub fn cache(&self) -> &CompiledKernelCache {
        &self.cache
    }

    /// Cumulative GPU pipeline cache hits recorded on `device`.
    #[inline]
    #[must_use]
    pub fn pipeline_cache_hits(&self, device: &WgpuDevice) -> u64 {
        device.ir_pipeline_cache.hits()
    }

    /// Lower `module` (hitting the lock-sharded cache when already lowered) and build
    /// or reuse a cached [`WgpuIrPipeline`] on `device`.
    ///
    /// # Errors
    /// Returns [`HephaestusError::InvalidConfiguration`] if `module` uses bind groups
    /// other than group 0 or fails WGSL emission.
    pub fn compile(
        &mut self,
        device: &WgpuDevice,
        module: &ComputeModule,
    ) -> Result<WgpuIrPipeline> {
        if module.capabilities().uses_f16()
            && !device.supports_device_feature(hephaestus_core::DeviceFeature::ShaderF16)
        {
            return Err(HephaestusError::InvalidConfiguration {
                message: "IR module requires DeviceFeature::ShaderF16".to_owned(),
            });
        }
        let content_hash = module.content_hash();
        if let Some(cached) = device.ir_pipeline_cache.get(content_hash) {
            return Ok(cached);
        }

        let artifact = self
            .cache
            .compile_cached::<WgslIrTarget>(module, &mut self.workspace)
            .map_err(|e| HephaestusError::InvalidConfiguration {
                message: format!("hephaestus-ir WGSL lowering failed: {e}"),
            })?;
        let wgsl_src = artifact
            .as_text()
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "WgslIrTarget returned non-text artifact".to_owned(),
            })?;

        self.layout_entries.clear();
        self.layout_entries.reserve(module.bindings().len());
        let mut binding_slots = Vec::with_capacity(module.bindings().len());
        for b in module.bindings() {
            if b.group != 0 {
                return Err(HephaestusError::InvalidConfiguration {
                    message: format!(
                        "WgpuIrPipeline supports bind group 0, got group {}",
                        b.group
                    ),
                });
            }
            let ty = match b.kind {
                BindingKind::Storage { access, .. } => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: access == BufferAccess::ReadOnly,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                BindingKind::Uniform { .. } => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            };
            self.layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: b.binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty,
                count: None,
            });
            binding_slots.push(b.binding);
        }

        let (bind_group_layout, shader, pipeline) =
            device.scoped_operation("hephaestus-ir-compile", || {
                let bind_group_layout = Arc::new(device.inner().create_bind_group_layout(
                    &wgpu::BindGroupLayoutDescriptor {
                        label: Some(module.entry_point()),
                        entries: &self.layout_entries,
                    },
                ));
                let pipeline_layout =
                    device
                        .inner()
                        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                            label: Some(module.entry_point()),
                            bind_group_layouts: &[Some(&bind_group_layout)],
                            immediate_size: 0,
                        });
                let shader = device
                    .inner()
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(module.entry_point()),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl_src)),
                    });
                let pipeline = Arc::new(device.inner().create_compute_pipeline(
                    &wgpu::ComputePipelineDescriptor {
                        label: Some(module.entry_point()),
                        layout: Some(&pipeline_layout),
                        module: &shader,
                        entry_point: Some(module.entry_point()),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    },
                ));
                Ok((bind_group_layout, shader, pipeline))
            })?;
        let _ = shader;

        let built = WgpuIrPipeline {
            owner: device.pipeline_cache.clone(),
            pipeline,
            bind_group_layout,
            workgroup_size: module.workgroup_size(),
            content_hash,
            binding_slots: Arc::from(binding_slots),
        };
        device.ir_pipeline_cache.insert(content_hash, built.clone());
        Ok(built)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "integration tests assert GPU and SPIR-V invariants directly"
)]
mod tests {
    use super::*;
    use eunomia::{Pod, Zeroable};
    use hephaestus_core::ComputeDevice;
    use hephaestus_ir::{
        BuiltinId, CompareOp, ComputeBuilder, IrTarget, IrType, ScalarType, SpirvTarget, UnaryOp,
        build_box_filter_2d_f32_kernel, build_saxpy_f32_kernel, build_unary_map_f32_kernel,
        build_workgroup_reduce_sum_f32_kernel,
    };

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct SaxpyParams {
        len: u32,
        alpha: f32,
        beta: f32,
        pad0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct LenParams {
        len: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct BoxFilterParams {
        width: u32,
        height: u32,
        radius: i32,
        pad0: u32,
    }

    fn create_uniform_buf<T: Pod>(device: &WgpuDevice, value: &T) -> wgpu::Buffer {
        let bytes: &[u8] = eunomia::layout::cast_slice(core::slice::from_ref(value));
        let buf = device.inner().create_buffer(&wgpu::BufferDescriptor {
            label: Some("ir-uniform"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        device.queue().write_buffer(&buf, 0, bytes);
        buf
    }

    #[test]
    fn direct_spirv_binary_passes_independent_naga_spv_frontend_and_validator() {
        let mut custom = ComputeBuilder::new("vec_select_bitcast", WorkgroupSize::new_1d(32));
        let src = custom.storage_buffer::<f32>("src", 0, 0, BufferAccess::ReadOnly);
        let dst = custom.storage_buffer::<f32>("dst", 0, 1, BufferAccess::ReadWrite);
        let gid = custom.builtin(BuiltinId::GlobalIdX);
        let x = custom.load_storage::<f32>(src, gid);
        let zero = custom.const_f32(0.0);
        let neg = custom.unary(UnaryOp::Neg, x);
        let gt = custom.compare(CompareOp::Gt, x, zero);
        let chosen = custom.select(gt, x, neg);
        let v2 = custom.vec_construct(IrType::Vec2(ScalarType::F32), &[chosen.raw(), zero.raw()]);
        let lane0 = custom.vec_extract(v2, 0);
        let bits = custom.bitcast::<f32, u32>(hephaestus_ir::TypedValue::from_raw(lane0));
        let back = custom.bitcast::<u32, f32>(bits);
        custom.store_storage(dst, gid, back);
        let custom_mod = custom.build().unwrap();

        let kernels = [
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("tanh_f32", UnaryOp::Tanh, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
            custom_mod,
        ];

        let mut ws = EmitWorkspace::new();
        let mut validator = ::naga::valid::Validator::new(
            ::naga::valid::ValidationFlags::all(),
            ::naga::valid::Capabilities::all(),
        );

        for kernel in &kernels {
            let words = SpirvTarget::emit(kernel, &mut ws).unwrap();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let spv_opts = ::naga::front::spv::Options {
                adjust_coordinate_space: false,
                strict_capabilities: true,
                block_ctx_dump_prefix: None,
            };
            let parsed =
                ::naga::front::spv::parse_u8_slice(&bytes, &spv_opts).unwrap_or_else(|e| {
                    panic!(
                        "naga spv-in rejected hephaestus-ir SPIR-V for '{}': {e:?}",
                        kernel.entry_point()
                    )
                });
            validator.reset();
            let _info = validator.validate(&parsed).unwrap_or_else(|e| {
                panic!(
                    "naga validator rejected hephaestus-ir SPIR-V for '{}': {e:?}",
                    kernel.entry_point()
                )
            });
        }
    }

    #[test]
    fn emitted_wgsl_passes_hephaestus_shader_validation_ssot() {
        use crate::{ShaderCapabilities, ShaderValidationWorkspace, WgslTarget};

        let kernels = [
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("exp_f32", UnaryOp::Exp, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
        ];
        let mut ir_ws = EmitWorkspace::new();
        let mut val_ws = ShaderValidationWorkspace::new();

        for kernel in &kernels {
            let wgsl = WgslIrTarget::emit(kernel, &mut ir_ws).unwrap();
            let report = val_ws
                .validate::<WgslTarget>(kernel.entry_point(), wgsl, ShaderCapabilities::baseline())
                .unwrap_or_else(|e| {
                    panic!(
                        "ShaderValidationWorkspace rejected WGSL for '{}': {e}\n{wgsl}",
                        kernel.entry_point()
                    )
                });
            assert_eq!(report.entry_points, 1);
        }
    }

    #[test]
    fn live_gpu_executes_saxpy_reduction_and_2d_box_filter_from_hephaestus_ir() {
        let Ok(device) = WgpuDevice::try_default("hephaestus-ir-live-test") else {
            eprintln!("skipping live GPU hephaestus-ir test: no WGPU adapter available");
            return;
        };
        let mut compiler = WgpuIrCompiler::new();

        // 1. SAXPY: y = fma(2.5, x, -0.5 * y) on 1024 elements
        {
            let n = 1024usize;
            let x_host: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 10.0).collect();
            let y_host: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.5).collect();
            let expected: Vec<f32> = x_host
                .iter()
                .zip(&y_host)
                .map(|(&x, &y)| 2.5f32.mul_add(x, -0.5 * y))
                .collect();

            let x_buf = device.upload(&x_host).unwrap();
            let y_buf = device.upload(&y_host).unwrap();
            let u_buf = create_uniform_buf(
                &device,
                &SaxpyParams {
                    len: n as u32,
                    alpha: 2.5,
                    beta: -0.5,
                    pad0: 0,
                },
            );

            let module = build_saxpy_f32_kernel(64).unwrap();
            let pipe = compiler.compile(&device, &module).unwrap();
            pipe.dispatch_sync(
                &device,
                &[x_buf.raw(), y_buf.raw(), &u_buf],
                [(n as u32).div_ceil(64), 1, 1],
            )
            .unwrap();

            let got = device.download_owned(&y_buf).unwrap();
            for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "SAXPY mismatch at {i}: got {g}, expected {e}"
                );
            }
        }

        // 2. Tiled Shared-Memory Workgroup Parallel Tree Reduction on 1000 non-pow2 elements
        {
            let n = 1000usize;
            let wg = 64u32;
            let groups = (n as u32).div_ceil(wg);
            let src_host: Vec<f32> = (0..n).map(|i| ((i % 23) as f32) - 5.0).collect();
            let expected_sum: f32 = src_host.iter().sum();

            let src_buf = device.upload(&src_host).unwrap();
            let partials_buf = device.alloc_zeroed::<f32>(groups as usize).unwrap();
            let u_buf = create_uniform_buf(
                &device,
                &LenParams {
                    len: n as u32,
                    pad0: 0,
                    pad1: 0,
                    pad2: 0,
                },
            );

            let module = build_workgroup_reduce_sum_f32_kernel(wg).unwrap();
            let pipe = compiler.compile(&device, &module).unwrap();
            pipe.dispatch_sync(
                &device,
                &[src_buf.raw(), partials_buf.raw(), &u_buf],
                [groups, 1, 1],
            )
            .unwrap();

            let partials = device.download_owned(&partials_buf).unwrap();
            let gpu_sum: f32 = partials.iter().sum();
            assert!(
                (gpu_sum - expected_sum).abs() < 1e-2,
                "Workgroup reduce mismatch: gpu={gpu_sum}, expected={expected_sum}"
            );
        }

        // 3. 2D Clamped-Border Box Filter on 24x19 image (radius 2)
        {
            let w = 24usize;
            let h = 19usize;
            let r = 2i32;
            let src_host: Vec<f32> = (0..w * h)
                .map(|i| ((i * 37 + 11) % 256) as f32 / 255.0)
                .collect();
            let mut expected = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dy in -r..=r {
                        let sy = (y as i32 + dy).clamp(0, (h - 1) as i32) as usize;
                        for dx in -r..=r {
                            let sx = (x as i32 + dx).clamp(0, (w - 1) as i32) as usize;
                            sum += src_host[sy * w + sx];
                            cnt += 1.0;
                        }
                    }
                    expected[y * w + x] = sum / cnt;
                }
            }

            let src_buf = device.upload(&src_host).unwrap();
            let dst_buf = device.alloc_zeroed::<f32>(w * h).unwrap();
            let u_buf = create_uniform_buf(
                &device,
                &BoxFilterParams {
                    width: w as u32,
                    height: h as u32,
                    radius: r,
                    pad0: 0,
                },
            );

            let module = build_box_filter_2d_f32_kernel(8, 8).unwrap();
            let pipe = compiler.compile(&device, &module).unwrap();
            pipe.dispatch_sync(
                &device,
                &[src_buf.raw(), dst_buf.raw(), &u_buf],
                [(w as u32).div_ceil(8), (h as u32).div_ceil(8), 1],
            )
            .unwrap();

            let got = device.download_owned(&dst_buf).unwrap();
            for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() < 1e-5,
                    "2D box filter mismatch at pixel {i}: got {g}, expected {e}"
                );
            }
        }

        // 4. Verify device pipeline cache hit on second compile of SAXPY (skipping WGSL re-compile)
        let module = build_saxpy_f32_kernel(64).unwrap();
        let _ = compiler.compile(&device, &module).unwrap();
        assert_eq!(compiler.pipeline_cache_hits(&device), 1);
        assert_eq!(compiler.cache().stats().entries, 3);
    }

    #[cfg(feature = "shader-validation")]
    #[test]
    #[ignore = "release performance benchmark comparing hephaestus-ir vs naga lowering"]
    fn bench_hephaestus_ir_vs_naga_lowering() {
        use crate::{PortableComputeTargets, ShaderCapabilities, ShaderValidationWorkspace};
        use hephaestus_ir::{CompiledKernelCache, SpirvTarget, compile_all_targets};
        use std::time::Instant;

        let kernels = [
            build_saxpy_f32_kernel(64).unwrap(),
            build_unary_map_f32_kernel("tanh_f32", UnaryOp::Tanh, 64).unwrap(),
            build_workgroup_reduce_sum_f32_kernel(64).unwrap(),
            build_box_filter_2d_f32_kernel(8, 8).unwrap(),
        ];

        let mut ir_ws = EmitWorkspace::with_capacity(1024, 8192);
        let wgsl_sources: Vec<String> = kernels
            .iter()
            .map(|k| WgslIrTarget::emit(k, &mut ir_ws).unwrap().to_owned())
            .collect();

        // Warmup
        let mut naga_ws = ShaderValidationWorkspace::new();
        for (k, src) in kernels.iter().zip(&wgsl_sources) {
            let _ = compile_all_targets(k, &mut ir_ws).unwrap();
            let _ = naga_ws
                .validate::<PortableComputeTargets>(
                    k.entry_point(),
                    src,
                    ShaderCapabilities::baseline(),
                )
                .unwrap();
        }

        let iters = 200usize;
        let t0 = Instant::now();
        let mut ir_bytes = 0usize;
        for _ in 0..iters {
            for k in &kernels {
                let rep = compile_all_targets(k, &mut ir_ws).unwrap();
                ir_bytes += rep.spirv_words * 4
                    + rep.wgsl_bytes
                    + rep.msl_bytes
                    + rep.hlsl_bytes
                    + rep.ptx_bytes;
            }
        }
        let ir_us = t0.elapsed().as_secs_f64() * 1e6 / (iters * kernels.len()) as f64;

        let cache = CompiledKernelCache::new();
        for k in &kernels {
            let _ = cache.compile_cached::<SpirvTarget>(k, &mut ir_ws).unwrap();
        }
        let t_cache = Instant::now();
        let mut cache_hits = 0usize;
        for _ in 0..iters {
            for k in &kernels {
                let a = cache.compile_cached::<SpirvTarget>(k, &mut ir_ws).unwrap();
                cache_hits += a.byte_len();
            }
        }
        let cache_ns = t_cache.elapsed().as_secs_f64() * 1e9 / (iters * kernels.len()) as f64;

        let t1 = Instant::now();
        let mut naga_bytes = 0usize;
        for _ in 0..iters {
            for (k, src) in kernels.iter().zip(&wgsl_sources) {
                let rep = naga_ws
                    .validate::<PortableComputeTargets>(
                        k.entry_point(),
                        src,
                        ShaderCapabilities::baseline(),
                    )
                    .unwrap();
                naga_bytes +=
                    rep.spirv_words * 4 + rep.hlsl_sm51_bytes + rep.hlsl_sm60_bytes + rep.msl_bytes;
            }
        }
        let naga_us = t1.elapsed().as_secs_f64() * 1e6 / (iters * kernels.len()) as f64;

        println!(
            "[hephaestus-ir vs naga] ir(5 targets: SPIR-V+WGSL+MSL+HLSL+PTX)={ir_us:.2}us/kernel | naga(WGSL->SPIR-V+HLSL+MSL)={naga_us:.2}us/kernel | speedup={:.1}x | cached_hit={cache_ns:.1}ns | checksum=({ir_bytes},{naga_bytes},{cache_hits})",
            naga_us / ir_us.max(1e-6)
        );
    }

    #[test]
    fn edge_cases_pass_naga_spv_and_wgsl_validators_and_live_gpu() {
        use hephaestus_ir::{BinaryOp, Inst, TypedValue, ValueId};

        // 1. i32 shifts + i32::MIN + bool equality + f32 remainder + dead nested If with Else
        let mut b = ComputeBuilder::new("edge_case_ops", WorkgroupSize::new_1d(32));
        let dst_i = b.storage_buffer::<i32>("dst_i", 0, 0, BufferAccess::ReadWrite);
        let dst_f = b.storage_buffer::<f32>("dst_f", 0, 1, BufferAccess::ReadWrite);
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let thirty_two = b.const_u32(32);
        let oob = b.compare(CompareOp::Ge, gid, thirty_two);
        let never = b.const_bool(false);
        b.if_else(
            oob,
            |b| {
                b.ret();
                // Dead nested If after Return must not corrupt outer Else in SPIR-V
                b.if_then(never, |b| {
                    let _ = b.const_u32(999);
                });
            },
            |b| {
                let min_i = b.const_i32(i32::MIN);
                let two_i = b.const_i32(2);
                let shifted = b.binary(BinaryOp::Shr, min_i, two_i); // -536870912
                let shl = b.binary(BinaryOp::Shl, two_i, two_i); // 8
                let sum_i = b.add(shifted, shl); // -536870904
                let t = b.const_bool(true);
                let eq_b = b.compare(CompareOp::Eq, t, t);
                let chosen_i = b.select(eq_b, sum_i, min_i);
                b.store_storage(dst_i, gid, chosen_i);

                let a_f = b.const_f32(7.5);
                let b_f = b.const_f32(2.0);
                let rem_f = b.binary(BinaryOp::Rem, a_f, b_f); // 1.5
                b.store_storage(dst_f, gid, rem_f);
            },
        );
        let edge_mod = b.build().unwrap();

        // 2. Vector Select (Vec2<f32>) in SPIR-V 1.3 + WGSL (uses splatted vec2<bool> in SPIR-V 1.3)
        let mut vb = ComputeBuilder::new("vec2_select", WorkgroupSize::new_1d(32));
        let vdst = vb.storage_buffer_ty(
            "dst",
            0,
            0,
            IrType::Vec2(ScalarType::F32),
            BufferAccess::ReadWrite,
        );
        let vgid = vb.builtin(BuiltinId::GlobalIdX);
        let z = vb.const_f32(0.0);
        let o = vb.const_f32(1.0);
        let v1 = vb.vec_construct(IrType::Vec2(ScalarType::F32), &[z.raw(), o.raw()]);
        let v2 = vb.vec_construct(IrType::Vec2(ScalarType::F32), &[o.raw(), z.raw()]);
        let c = vb.const_bool(true);
        let vsel = vb.select_raw(c.raw(), v1, v2);
        vb.store_storage_raw(vdst, vgid.raw(), vsel);
        let vec_sel_mod = vb.build().unwrap();

        // 3. BreakIf inside If inside Loop (strict SPIR-V OpSelectionMerge + WGSL)
        let mut lb = ComputeBuilder::new("break_in_if_in_loop", WorkgroupSize::new_1d(32));
        let c1 = lb.const_bool(true);
        let c2 = lb.const_bool(true);
        lb.loop_block(|b| {
            b.if_then(c1, |b| {
                b.break_if(c2);
            });
        });
        let loop_mod = lb.build().unwrap();

        let mut ws = EmitWorkspace::new();
        let mut validator = ::naga::valid::Validator::new(
            ::naga::valid::ValidationFlags::all(),
            ::naga::valid::Capabilities::all(),
        );
        let spv_opts = ::naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        };

        for kernel in [&edge_mod, &vec_sel_mod, &loop_mod] {
            // Validate SPIR-V 1.3 through independent naga spv-in + validator
            let words = SpirvTarget::emit(kernel, &mut ws).unwrap();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let spv_nm =
                ::naga::front::spv::parse_u8_slice(&bytes, &spv_opts).unwrap_or_else(|e| {
                    panic!("naga spv-in rejected '{}': {e:?}", kernel.entry_point())
                });
            validator.reset();
            validator.validate(&spv_nm).unwrap_or_else(|e| {
                panic!(
                    "naga SPV validator rejected '{}': {e:?}",
                    kernel.entry_point()
                )
            });

            // Validate WGSL through independent naga wgsl-in + validator
            let wgsl = WgslIrTarget::emit(kernel, &mut ws).unwrap();
            let wgsl_nm = ::naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
                panic!(
                    "naga wgsl-in rejected '{}': {e:?}\n{wgsl}",
                    kernel.entry_point()
                )
            });
            validator.reset();
            validator.validate(&wgsl_nm).unwrap_or_else(|e| {
                panic!(
                    "naga WGSL validator rejected '{}': {e:?}\n{wgsl}",
                    kernel.entry_point()
                )
            });
        }

        // Execute `edge_mod` live on GPU to verify i32::MIN, signed Shr/Shl, bool Eq, f32 Rem, dead nested If
        if let Ok(device) = WgpuDevice::try_default("hephaestus-ir-edge-live") {
            let mut compiler = WgpuIrCompiler::new();
            let pipe = compiler.compile(&device, &edge_mod).unwrap();
            let buf_i = device.alloc_zeroed::<i32>(32).unwrap();
            let buf_f = device.alloc_zeroed::<f32>(32).unwrap();
            pipe.dispatch_sync(&device, &[buf_i.raw(), buf_f.raw()], [1, 1, 1])
                .unwrap();
            let got_i = device.download_owned(&buf_i).unwrap();
            let got_f = device.download_owned(&buf_f).unwrap();
            let expected_i = (i32::MIN >> 2) + (2 << 2);
            for (idx, (&gi, &gf)) in got_i.iter().zip(&got_f).enumerate() {
                assert_eq!(gi, expected_i, "edge_case_ops i32 mismatch at {idx}");
                assert!(
                    (gf - 1.5).abs() < 1e-6,
                    "edge_case_ops f32 rem mismatch at {idx}: got {gf}"
                );
            }
        }
        let _ = (Inst::Return, TypedValue::<f32>::from_raw(ValueId(0)));
    }

    #[test]
    fn zero_init_vars_and_mixed_uniforms_pass_naga_and_live_gpu() {
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct MixedUniform {
            a: f32,
            _pad0: u32,
            b: [f32; 2],
            c: [f32; 3],
            d: f32,
        }

        let mut b = ComputeBuilder::new("zero_init_and_mixed_u", WorkgroupSize::new_1d(32));
        let dst = b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let u = b.uniform_buffer(
            "u",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F32)), // offset 0
                ("b", IrType::Vec2(ScalarType::F32)),   // offset 8
                ("c", IrType::Vec3(ScalarType::F32)),   // offset 16
                ("d", IrType::Scalar(ScalarType::F32)), // offset 28
            ],
        );
        let gid = b.builtin(BuiltinId::GlobalIdX);

        // Allocate local variables WITHOUT writing them first -> must read exact zeros
        let v_bool = b.alloc_var_ty(IrType::Scalar(ScalarType::Bool));
        let v_f32 = b.alloc_var_ty(IrType::Scalar(ScalarType::F32));
        let v_vec3 = b.alloc_var_ty(IrType::Vec3(ScalarType::F32));

        let rb = b.load_var::<bool>(v_bool);
        let rf = b.load_var::<f32>(v_f32);
        let rv = b.load_var_raw(v_vec3);
        let rv_y = b.vec_extract(rv, 1);

        let ua = b.load_uniform::<f32>(u, 0);
        let ub = b.load_uniform_raw(u, 1);
        let ub_x = b.vec_extract(ub, 0);
        let ub_y = b.vec_extract(ub, 1);
        let uc = b.load_uniform_raw(u, 2);
        let uc_z = b.vec_extract(uc, 2);
        let ud = b.load_uniform::<f32>(u, 3);

        // Expected: (ua + ub.x + ub.y + uc.z + ud) + rf + rv.y, guarded by !rb (rb == false)
        let s0 = b.binary_raw(hephaestus_ir::BinaryOp::Add, ua.raw(), ub_x);
        let s1 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s0, ub_y);
        let s2 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s1, uc_z);
        let s3 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s2, ud.raw());
        let s4 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s3, rf.raw());
        let s5 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s4, rv_y);
        let bad = b.const_f32(-999.0);
        let out = b.select_raw(rb.raw(), bad.raw(), s5);
        b.store_storage_raw(dst, gid.raw(), out);
        let module = b.build().unwrap();

        let mut ws = EmitWorkspace::new();
        let mut validator = ::naga::valid::Validator::new(
            ::naga::valid::ValidationFlags::all(),
            ::naga::valid::Capabilities::all(),
        );
        let spv_opts = ::naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        };

        // 1. Validate direct SPIR-V 1.3 (including OpConstantNull local var initializers)
        let words = SpirvTarget::emit(&module, &mut ws).unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let spv_nm = ::naga::front::spv::parse_u8_slice(&bytes, &spv_opts).unwrap();
        validator.validate(&spv_nm).unwrap();

        // 2. Validate emitted WGSL
        let wgsl = WgslIrTarget::emit(&module, &mut ws).unwrap();
        let wgsl_nm = ::naga::front::wgsl::parse_str(wgsl).unwrap();
        validator.reset();
        validator.validate(&wgsl_nm).unwrap();

        // 3. Execute live on GPU and verify exact uniform layout + deterministic zero-init
        if let Ok(device) = WgpuDevice::try_default("hephaestus-ir-zero-init-live") {
            let mut compiler = WgpuIrCompiler::new();
            let pipe = compiler.compile(&device, &module).unwrap();
            let dst_buf = device.alloc_zeroed::<f32>(32).unwrap();
            let u_buf = create_uniform_buf(
                &device,
                &MixedUniform {
                    a: 1.5,
                    _pad0: 0,
                    b: [2.25, 3.75],
                    c: [10.0, 20.0, 4.5],
                    d: 6.0,
                },
            );
            pipe.dispatch_sync(&device, &[dst_buf.raw(), &u_buf], [1, 1, 1])
                .unwrap();
            let got = device.download_owned(&dst_buf).unwrap();
            let expected = 1.5 + 2.25 + 3.75 + 4.5 + 6.0; // 18.0
            for (idx, &v) in got.iter().enumerate() {
                assert!(
                    (v - expected).abs() < 1e-5,
                    "zero_init_and_mixed_u mismatch at {idx}: got {v}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn f16_uniform_layout_matches_compute_builder_in_naga_wgsl_and_spirv() {
        let mut b = ComputeBuilder::new("f16_uniform_parity", WorkgroupSize::new_1d(32));
        let dst = b.storage_buffer::<f32>("dst", 0, 0, BufferAccess::ReadWrite);
        let u = b.uniform_buffer(
            "u",
            0,
            1,
            &[
                ("a", IrType::Scalar(ScalarType::F16)),
                ("b", IrType::Scalar(ScalarType::F16)),
                ("c", IrType::Vec3(ScalarType::F16)),
                ("d", IrType::Scalar(ScalarType::F16)),
            ],
        );
        let gid = b.builtin(BuiltinId::GlobalIdX);
        let vh = b.alloc_var_ty(IrType::Scalar(ScalarType::F16));
        let vh3 = b.alloc_var_ty(IrType::Vec3(ScalarType::F16));
        let zh = b.load_var_raw(vh);
        let zh3 = b.load_var_raw(vh3);
        let zh3_y = b.vec_extract(zh3, 1);
        let ua = b.load_uniform_raw(u, 0);
        let ub = b.load_uniform_raw(u, 1);
        let uc = b.load_uniform_raw(u, 2);
        let ud = b.load_uniform_raw(u, 3);
        let uc_z = b.vec_extract(uc, 2);
        let fa = b.cast_raw(ua, ScalarType::F32);
        let fb = b.cast_raw(ub, ScalarType::F32);
        let fc = b.cast_raw(uc_z, ScalarType::F32);
        let fd = b.cast_raw(ud, ScalarType::F32);
        let fzh = b.cast_raw(zh, ScalarType::F32);
        let fzh3 = b.cast_raw(zh3_y, ScalarType::F32);
        let s0 = b.binary_raw(hephaestus_ir::BinaryOp::Add, fa, fb);
        let s1 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s0, fc);
        let s2 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s1, fd);
        let s3 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s2, fzh);
        let s4 = b.binary_raw(hephaestus_ir::BinaryOp::Add, s3, fzh3);
        b.store_storage_raw(dst, gid.raw(), s4);
        let module = b.build().unwrap();

        let expected_offsets: Vec<u32> =
            module.uniform_fields(u).iter().map(|f| f.offset).collect();
        assert_eq!(expected_offsets, vec![0, 4, 8, 16]);

        let mut ws = EmitWorkspace::new();
        let mut validator = ::naga::valid::Validator::new(
            ::naga::valid::ValidationFlags::all(),
            ::naga::valid::Capabilities::all(),
        );
        let spv_opts = ::naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        };

        // 1. Validate SPIR-V 1.3 and verify exact member offsets
        let words = SpirvTarget::emit(&module, &mut ws).unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let spv_nm = ::naga::front::spv::parse_u8_slice(&bytes, &spv_opts).unwrap_or_else(|e| {
            panic!("naga spv-in rejected f16 uniform kernel: {e:?}");
        });
        validator.validate(&spv_nm).unwrap_or_else(|e| {
            panic!("naga SPV validator rejected f16 uniform kernel: {e:?}");
        });
        let spv_offsets: Vec<u32> = spv_nm
            .types
            .iter()
            .find_map(|(_, ty)| match &ty.inner {
                ::naga::TypeInner::Struct { members, .. } if members.len() == 4 => {
                    Some(members.iter().map(|m| m.offset).collect())
                }
                _ => None,
            })
            .expect("SPIR-V uniform struct with 4 members");
        assert_eq!(
            spv_offsets, expected_offsets,
            "SPIR-V f16 uniform offsets mismatch"
        );

        // 2. Validate WGSL and verify exact member offsets match ComputeBuilder & SPIR-V
        let wgsl = WgslIrTarget::emit(&module, &mut ws).unwrap();
        let wgsl_nm = ::naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
            panic!("naga wgsl-in rejected f16 uniform kernel: {e:?}\n{wgsl}");
        });
        validator.reset();
        validator.validate(&wgsl_nm).unwrap_or_else(|e| {
            panic!("naga WGSL validator rejected f16 uniform kernel: {e:?}\n{wgsl}");
        });
        let wgsl_offsets: Vec<u32> = wgsl_nm
            .types
            .iter()
            .find_map(|(_, ty)| match &ty.inner {
                ::naga::TypeInner::Struct { members, .. } if members.len() == 4 => {
                    Some(members.iter().map(|m| m.offset).collect())
                }
                _ => None,
            })
            .expect("WGSL uniform struct with 4 members");
        assert_eq!(
            wgsl_offsets, expected_offsets,
            "WGSL f16 uniform offsets mismatch\n--- WGSL ---\n{wgsl}"
        );
    }

    #[test]
    fn ir_pipeline_cache_reuses_compiled_gpu_pipeline() {
        let Ok(device) = WgpuDevice::try_default("hephaestus-ir-pipe-cache-test") else {
            eprintln!("skipping live GPU ir pipeline cache test: no WGPU adapter available");
            return;
        };
        let mut compiler = WgpuIrCompiler::new();
        let module = build_saxpy_f32_kernel(64).unwrap();
        let p1 = compiler.compile(&device, &module).unwrap();
        assert_eq!(compiler.pipeline_cache_hits(&device), 0);
        let p2 = compiler.compile(&device, &module).unwrap();
        assert_eq!(compiler.pipeline_cache_hits(&device), 1);
        assert!(Arc::ptr_eq(&p1.pipeline, &p2.pipeline));
        assert!(Arc::ptr_eq(&p1.bind_group_layout, &p2.bind_group_layout));
    }
}
