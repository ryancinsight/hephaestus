//! Closed-loop adaptive `hephaestus-ir` execution over [`WgpuDevice`](crate::WgpuDevice).
//!
//! Combines:
//! - **Themis** (`DeviceProfile` / `GpuTopology`) for warp-aligned workgroup
//!   geometry and shared-memory budgets,
//! - **Mnemosyne** (`MemoryRegulator` / `MemoryPressure`) for pressure-driven
//!   fusion aggressiveness and resident footprint caps,
//! - **Moirai** (`AdaptiveKernelTuner`, `DispatchRegulator`, `DispatchTelemetry`,
//!   and lock-sharded `ConcurrentHashMap` pipeline caches) for runtime candidate
//!   exploration, EWMA throughput convergence, and failure cooldown, and
//! - **`hephaestus-ir::fusion`** for automatic single-pass synthesis of novel
//!   monomorphized (`IrExpr<T>`) and dynamic CSE/FMA-contracting
//!   (`FusedExprGraph<T>`) kernels.

use std::any::TypeId;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use eunomia::Pod;
use hephaestus_core::{
    ComputeDevice, DeviceBuffer, DeviceProfile, DispatchRegulator, HephaestusError,
    MemoryRegulator, Result,
};
use hephaestus_ir::{
    AdaptiveKernelTuner, ComputeModule, ExprNodeId, FusedExprGraph, IrExpr, IrModuleHash, IrScalar,
    KernelShapeHint, KernelSpecialization, ReduceOp, synthesize_fused_elementwise,
    synthesize_fused_graph_elementwise, synthesize_fused_graph_map_reduce,
    synthesize_fused_map_reduce,
};

use crate::application::ir_dispatch::{WgpuIrCompiler, WgpuIrPipeline, WgpuIrPipelineCache};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;
use crate::infrastructure::pool::PooledBuffer;

const DEFAULT_SPEC_MAP_CAPACITY: usize = 256;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv_mix(mut hash: u64, value: u64) -> u64 {
    let bytes = value.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    hash
}

fn device_profile_with_limits(device: &WgpuDevice) -> hephaestus_core::DeviceProfile {
    let mut profile = device.device_profile();
    profile.limits = Some(device.device_limits());
    profile
}

fn kernel_signature<T: IrScalar>(
    family: u64,
    expr_fp: u64,
    num_inputs: u16,
    num_params: u16,
    extra: u64,
) -> u64 {
    let mut h = fnv_mix(FNV_OFFSET, family);
    h = fnv_mix(h, expr_fp);
    h = fnv_mix(h, T::SCALAR_TYPE as u64);
    h = fnv_mix(h, u64::from(num_inputs));
    h = fnv_mix(h, u64::from(num_params));
    h = fnv_mix(h, extra);
    let _ = TypeId::of::<T>();
    h
}

/// Bounded map from `(kernel_sig, tuning_hash)` to [`IrModuleHash`] so warm
/// dispatches bypass IR synthesis, WGSL lowering, and pipeline lookup.
#[derive(Debug)]
struct SpecHashCache {
    entries: moirai_sync::sync::ConcurrentHashMap<(u64, u64), IrModuleHash>,
    order: Mutex<VecDeque<(u64, u64)>>,
    max_entries: usize,
}

impl SpecHashCache {
    fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: moirai_sync::sync::ConcurrentHashMap::new(),
            order: Mutex::new(VecDeque::with_capacity(cap.min(512))),
            max_entries: cap,
        }
    }

    fn get(&self, key: (u64, u64)) -> Option<IrModuleHash> {
        self.entries.get(&key).ok().flatten()
    }

    fn insert(&self, key: (u64, u64), hash: IrModuleHash) {
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(self.entries.get(&key), Ok(Some(_))) {
            let _ = self.entries.insert(key, hash);
            return;
        }
        while order.len() >= self.max_entries {
            if let Some(oldest) = order.pop_front() {
                let _ = self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        if let Ok(None) = self.entries.insert(key, hash) {
            order.push_back(key);
        }
    }
}

/// Adaptive, closed-loop executor that automatically synthesizes, caches, tunes,
/// and dispatches novel fused `hephaestus-ir` compute kernels over [`WgpuDevice`].
pub struct WgpuAdaptiveIrExecutor {
    compiler: WgpuIrCompiler,
    tuner: AdaptiveKernelTuner,
    spec_hashes: SpecHashCache,
    cached_profile: Option<(Weak<WgpuIrPipelineCache>, DeviceProfile)>,
    memory: Option<Arc<dyn MemoryRegulator>>,
    dispatch: Option<Arc<dyn DispatchRegulator>>,
    device_index: usize,
}

impl core::fmt::Debug for WgpuAdaptiveIrExecutor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WgpuAdaptiveIrExecutor")
            .field("tuner_stats", &self.tuner.stats())
            .field("has_memory_regulator", &self.memory.is_some())
            .field("has_dispatch_regulator", &self.dispatch.is_some())
            .field("device_index", &self.device_index)
            .finish_non_exhaustive()
    }
}

impl Default for WgpuAdaptiveIrExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl WgpuAdaptiveIrExecutor {
    /// Create a fresh executor using live Themis topology and default local autotuning.
    #[must_use]
    pub fn new() -> Self {
        Self {
            compiler: WgpuIrCompiler::new(),
            tuner: AdaptiveKernelTuner::new(),
            spec_hashes: SpecHashCache::new(DEFAULT_SPEC_MAP_CAPACITY),
            cached_profile: None,
            memory: None,
            dispatch: None,
            device_index: 0,
        }
    }

    /// Create an executor wired to external Mnemosyne [`MemoryRegulator`] and
    /// Moirai [`DispatchRegulator`] instances for closed-loop system feedback.
    #[must_use]
    pub fn with_regulators(
        memory: Option<Arc<dyn MemoryRegulator>>,
        dispatch: Option<Arc<dyn DispatchRegulator>>,
        device_index: usize,
    ) -> Self {
        Self {
            compiler: WgpuIrCompiler::new(),
            tuner: AdaptiveKernelTuner::new(),
            spec_hashes: SpecHashCache::new(DEFAULT_SPEC_MAP_CAPACITY),
            cached_profile: None,
            memory,
            dispatch,
            device_index,
        }
    }

    fn refresh_cached_profile<'a>(
        slot: &'a mut Option<(Weak<WgpuIrPipelineCache>, DeviceProfile)>,
        device: &WgpuDevice,
    ) -> &'a DeviceProfile {
        let hit = slot.as_ref().is_some_and(|(weak, _)| {
            weak.upgrade()
                .is_some_and(|arc| Arc::ptr_eq(&arc, &device.ir_pipeline_cache))
        });
        if !hit {
            *slot = Some((
                Arc::downgrade(&device.ir_pipeline_cache),
                device_profile_with_limits(device),
            ));
        }
        // `slot` was just populated if empty.
        &slot.as_ref().expect("cached profile populated").1
    }

    /// Access the underlying [`WgpuIrCompiler`].
    #[inline]
    #[must_use]
    pub fn compiler(&self) -> &WgpuIrCompiler {
        &self.compiler
    }

    /// Access the closed-loop [`AdaptiveKernelTuner`].
    #[inline]
    #[must_use]
    pub fn tuner(&self) -> &AdaptiveKernelTuner {
        &self.tuner
    }

    fn resolve_pipeline_with(
        compiler: &mut WgpuIrCompiler,
        spec_hashes: &SpecHashCache,
        device: &WgpuDevice,
        sig: u64,
        spec: KernelSpecialization,
        synthesize: impl FnOnce() -> Result<ComputeModule>,
    ) -> Result<WgpuIrPipeline> {
        let key = (sig, spec.tuning_hash());
        if let Some(hash) = spec_hashes.get(key)
            && let Some(pipeline) = device.ir_pipeline_cache.get(hash)
        {
            return Ok(pipeline);
        }
        let module = synthesize()?;
        let hash = module.content_hash();
        let pipeline = compiler.compile(device, &module)?;
        spec_hashes.insert(key, hash);
        Ok(pipeline)
    }

    fn param_count<T: IrScalar>(params_extra: &[u8]) -> Result<u16> {
        let scalar_bytes = T::SCALAR_TYPE.byte_size() as usize;
        if scalar_bytes == 0 || !params_extra.len().is_multiple_of(scalar_bytes) {
            return Err(HephaestusError::InvalidConfiguration {
                message: format!(
                    "adaptive IR params byte length {} is not a multiple of {} scalar size {scalar_bytes}",
                    params_extra.len(),
                    T::SCALAR_TYPE.wgsl_token()
                ),
            });
        }
        u16::try_from(params_extra.len() / scalar_bytes).map_err(|_| {
            HephaestusError::InvalidConfiguration {
                message: "adaptive IR param count exceeds u16::MAX".to_owned(),
            }
        })
    }

    fn upload_params<T: IrScalar>(
        device: &WgpuDevice,
        len: usize,
        params_extra: &[u8],
    ) -> Result<PooledBuffer> {
        let len_u32 = u32::try_from(len).map_err(|_| HephaestusError::InvalidConfiguration {
            message: format!("adaptive IR length {len} exceeds u32::MAX"),
        })?;
        let scalar_bytes = T::SCALAR_TYPE.byte_size() as usize;
        let num_params = usize::from(Self::param_count::<T>(params_extra)?);
        // Mirror `ComputeBuilder::uniform_buffer` std140/WGSL field layout:
        // field 0 is `len: u32` at byte offset 0; each scalar param aligns to
        // `max(T::SCALAR_TYPE.alignment(), 4)` (e.g. f64 starts at 8, f16 steps by 4).
        let field_align = (T::SCALAR_TYPE.alignment().max(4)) as usize;
        let mut total_len = 4_usize;
        for _ in 0..num_params {
            let aligned = total_len
                .checked_add(field_align - 1)
                .map(|v| v & !(field_align - 1))
                .ok_or_else(|| HephaestusError::InvalidConfiguration {
                    message: "adaptive IR uniform parameter size overflows usize".to_owned(),
                })?;
            total_len = aligned.checked_add(scalar_bytes).ok_or_else(|| {
                HephaestusError::InvalidConfiguration {
                    message: "adaptive IR uniform parameter size overflows usize".to_owned(),
                }
            })?;
        }
        let padded_len = (total_len.max(16) + 15) & !15;

        let write_layout = |dst: &mut [u8]| {
            dst[..4].copy_from_slice(&len_u32.to_le_bytes());
            let mut offset = 4_usize;
            for idx in 0..num_params {
                offset = (offset + field_align - 1) & !(field_align - 1);
                let src_start = idx * scalar_bytes;
                dst[offset..offset + scalar_bytes]
                    .copy_from_slice(&params_extra[src_start..src_start + scalar_bytes]);
                offset += scalar_bytes;
            }
        };

        let buf = device.get_uniform_buffer(padded_len as u64)?;
        if padded_len <= 64 {
            let mut stack = [0_u8; 64];
            write_layout(&mut stack[..padded_len]);
            device.queue().write_buffer(&buf, 0, &stack[..padded_len]);
        } else {
            let mut heap = vec![0_u8; padded_len];
            write_layout(&mut heap);
            device.queue().write_buffer(&buf, 0, &heap);
        }
        Ok(buf)
    }

    fn validate_elementwise_buffers<T: Pod>(
        device: &WgpuDevice,
        inputs: &[&WgpuBuffer<T>],
        output: &WgpuBuffer<T>,
    ) -> Result<()> {
        if !device.owns_buffer(output) {
            return Err(HephaestusError::DispatchFailed {
                message: "adaptive IR output buffer belongs to a different WGPU device".to_owned(),
            });
        }
        for input in inputs {
            if !device.owns_buffer(input) {
                return Err(HephaestusError::DispatchFailed {
                    message: "adaptive IR input buffer belongs to a different WGPU device"
                        .to_owned(),
                });
            }
            if input.aliases(output) {
                return Err(HephaestusError::DispatchFailed {
                    message: "adaptive IR output buffer must not alias an input buffer".to_owned(),
                });
            }
            if input.len() != output.len() {
                return Err(HephaestusError::LengthMismatch {
                    host_len: input.len(),
                    device_len: output.len(),
                });
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch helper passes buffers, grid, and closed-loop telemetry context together"
    )]
    fn dispatch_with_feedback<T: Pod>(
        tuner: &AdaptiveKernelTuner,
        memory: Option<&dyn MemoryRegulator>,
        dispatch: Option<&dyn DispatchRegulator>,
        device_index: usize,
        device: &WgpuDevice,
        pipeline: &WgpuIrPipeline,
        inputs: &[&WgpuBuffer<T>],
        output: &WgpuBuffer<T>,
        params_buf: PooledBuffer,
        workgroups: [u32; 3],
        sig: u64,
        profile: &DeviceProfile,
        hint: KernelShapeHint,
        cand_idx: usize,
        batched: bool,
    ) -> Result<()> {
        let total = inputs.len() + 2;
        let t0 = Instant::now();
        let invoke = |bufs: &[&wgpu::Buffer], retained: PooledBuffer| {
            if batched {
                pipeline.dispatch_batched_retaining(device, bufs, [retained], workgroups)
            } else {
                pipeline.dispatch_sync(device, bufs, workgroups)
            }
        };
        let raw_params: wgpu::Buffer = (*params_buf).clone();
        let result = if total <= 16 {
            let mut raw_bufs: [&wgpu::Buffer; 16] = [output.raw(); 16];
            for (i, inp) in inputs.iter().enumerate() {
                raw_bufs[i] = inp.raw();
            }
            raw_bufs[inputs.len()] = output.raw();
            raw_bufs[inputs.len() + 1] = &raw_params;
            invoke(&raw_bufs[..total], params_buf)
        } else {
            let mut raw_bufs: Vec<&wgpu::Buffer> = Vec::with_capacity(total);
            for inp in inputs {
                raw_bufs.push(inp.raw());
            }
            raw_bufs.push(output.raw());
            raw_bufs.push(&raw_params);
            invoke(&raw_bufs, params_buf)
        };
        // Avoid recording skewed zero-wait host encode latency into EWMA throughput for batched runs.
        if !batched || result.is_err() {
            let elapsed_nanos = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let disp_ref = dispatch.map(|d| (d, device_index));
            tuner.record_outcome(
                sig,
                Some(profile),
                memory,
                hint,
                cand_idx,
                elapsed_nanos,
                result.is_err(),
                disp_ref,
            );
        }
        result
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal monomorphized helper unifies ZST and dynamic DAG elementwise launches"
    )]
    fn execute_elementwise_impl<T: IrScalar + Pod>(
        &mut self,
        device: &WgpuDevice,
        family: u64,
        expr_fp: u64,
        inputs: &[&WgpuBuffer<T>],
        output: &WgpuBuffer<T>,
        params_extra: &[u8],
        batched: bool,
        synthesize: impl FnOnce(u16, u16, KernelSpecialization) -> Result<ComputeModule>,
    ) -> Result<KernelSpecialization> {
        Self::validate_elementwise_buffers(device, inputs, output)?;
        let len = output.len();
        if len == 0 {
            return Ok(KernelSpecialization::default());
        }
        let num_inputs =
            u16::try_from(inputs.len()).map_err(|_| HephaestusError::InvalidConfiguration {
                message: "adaptive IR input count exceeds u16::MAX".to_owned(),
            })?;
        let num_params = Self::param_count::<T>(params_extra)?;
        let sig = kernel_signature::<T>(family, expr_fp, num_inputs, num_params, 0);
        let profile = Self::refresh_cached_profile(&mut self.cached_profile, device);
        let hint = KernelShapeHint::elementwise(len)
            .with_input_count(num_inputs)
            .with_scalar_bytes(T::SCALAR_TYPE.byte_size() as u8);
        let (cand_idx, spec) = self
            .tuner
            .select(sig, Some(profile), self.memory.as_deref(), hint);
        let pipeline = Self::resolve_pipeline_with(
            &mut self.compiler,
            &self.spec_hashes,
            device,
            sig,
            spec,
            || synthesize(num_inputs, num_params, spec),
        )?;
        let groups =
            spec.covering_workgroups_1d(len)
                .ok_or_else(|| HephaestusError::DispatchFailed {
                    message: format!(
                        "fused elementwise dispatch size {len} overflows u32 workgroups"
                    ),
                })?;
        let params_buf = Self::upload_params::<T>(device, len, params_extra)?;
        Self::dispatch_with_feedback(
            &self.tuner,
            self.memory.as_deref(),
            self.dispatch.as_deref(),
            self.device_index,
            device,
            &pipeline,
            inputs,
            output,
            params_buf,
            [groups, 1, 1],
            sig,
            profile,
            hint,
            cand_idx,
            batched,
        )?;
        Ok(spec)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal monomorphized helper unifies ZST and dynamic DAG map-reduce launches"
    )]
    fn execute_map_reduce_impl<T: IrScalar + Pod>(
        &mut self,
        device: &WgpuDevice,
        family: u64,
        expr_fp: u64,
        op: ReduceOp,
        inputs: &[&WgpuBuffer<T>],
        partials_out: &WgpuBuffer<T>,
        params_extra: &[u8],
        synthesize: impl FnOnce(u16, u16, KernelSpecialization) -> Result<ComputeModule>,
    ) -> Result<(KernelSpecialization, u32)> {
        if inputs.is_empty() {
            return Err(HephaestusError::InvalidConfiguration {
                message: "fused map-reduce requires at least one input buffer".to_owned(),
            });
        }
        if !device.owns_buffer(partials_out) {
            return Err(HephaestusError::DispatchFailed {
                message: "fused map-reduce partials buffer belongs to a different WGPU device"
                    .to_owned(),
            });
        }
        let len = inputs[0].len();
        for input in inputs {
            if !device.owns_buffer(input) {
                return Err(HephaestusError::DispatchFailed {
                    message: "fused map-reduce input buffer belongs to a different WGPU device"
                        .to_owned(),
                });
            }
            if input.aliases(partials_out) {
                return Err(HephaestusError::DispatchFailed {
                    message: "fused map-reduce partials buffer must not alias an input".to_owned(),
                });
            }
            if input.len() != len {
                return Err(HephaestusError::LengthMismatch {
                    host_len: input.len(),
                    device_len: len,
                });
            }
        }
        if len == 0 {
            return Ok((KernelSpecialization::default(), 0));
        }
        let num_inputs =
            u16::try_from(inputs.len()).map_err(|_| HephaestusError::InvalidConfiguration {
                message: "adaptive IR input count exceeds u16::MAX".to_owned(),
            })?;
        let num_params = Self::param_count::<T>(params_extra)?;
        let sig = kernel_signature::<T>(family, expr_fp, num_inputs, num_params, op as u64);
        let profile = Self::refresh_cached_profile(&mut self.cached_profile, device);
        let hint = KernelShapeHint::map_reduce(len, T::SCALAR_TYPE.byte_size() as u8)
            .with_input_count(num_inputs);
        let (cand_idx, spec) = self
            .tuner
            .select(sig, Some(profile), self.memory.as_deref(), hint);
        let groups =
            spec.covering_workgroups_1d(len)
                .ok_or_else(|| HephaestusError::DispatchFailed {
                    message: format!(
                        "fused map-reduce dispatch size {len} overflows u32 workgroups"
                    ),
                })?;
        if partials_out.len() < groups as usize {
            return Err(HephaestusError::LengthMismatch {
                host_len: partials_out.len(),
                device_len: groups as usize,
            });
        }
        let pipeline = Self::resolve_pipeline_with(
            &mut self.compiler,
            &self.spec_hashes,
            device,
            sig,
            spec,
            || synthesize(num_inputs, num_params, spec),
        )?;
        let params_buf = Self::upload_params::<T>(device, len, params_extra)?;
        Self::dispatch_with_feedback(
            &self.tuner,
            self.memory.as_deref(),
            self.dispatch.as_deref(),
            self.device_index,
            device,
            &pipeline,
            inputs,
            partials_out,
            params_buf,
            [groups, 1, 1],
            sig,
            profile,
            hint,
            cand_idx,
            false,
        )?;
        Ok((spec, groups))
    }

    /// Synthesize, cache, tune, and execute a single-pass fused elementwise kernel
    /// built from a zero-sized monomorphized [`IrExpr<T>`] tree.
    ///
    /// # Errors
    /// Returns [`HephaestusError`] on invalid buffers, synthesis/lowering failure, or GPU error.
    pub fn execute_fused_elementwise<T: IrScalar + Pod, E: IrExpr<T>>(
        &mut self,
        device: &WgpuDevice,
        entry_point: &str,
        expr: E,
        inputs: &[&WgpuBuffer<T>],
        output: &WgpuBuffer<T>,
        params_extra: &[u8],
    ) -> Result<KernelSpecialization> {
        self.execute_elementwise_impl(
            device,
            1,
            expr.fingerprint(),
            inputs,
            output,
            params_extra,
            false,
            |num_inputs, num_params, spec| {
                synthesize_fused_elementwise::<T, E>(
                    entry_point,
                    expr,
                    num_inputs,
                    num_params,
                    spec,
                )
                .map_err(|e| HephaestusError::InvalidConfiguration {
                    message: format!("fused elementwise synthesis failed: {e}"),
                })
            },
        )
    }

    /// Synthesize, cache, tune, and enqueue a single-pass fused elementwise kernel
    /// into `device`'s active [`BatchGuard`](crate::BatchGuard) scope (or submit
    /// immediately if no batch is open), keeping its pooled uniform parameter
    /// buffer retained until the batch flushes.
    ///
    /// # Errors
    /// Returns [`HephaestusError`] on invalid buffers, synthesis/lowering failure, or GPU error.
    pub fn execute_fused_elementwise_batched<T: IrScalar + Pod, E: IrExpr<T>>(
        &mut self,
        device: &WgpuDevice,
        entry_point: &str,
        expr: E,
        inputs: &[&WgpuBuffer<T>],
        output: &WgpuBuffer<T>,
        params_extra: &[u8],
    ) -> Result<KernelSpecialization> {
        self.execute_elementwise_impl(
            device,
            1,
            expr.fingerprint(),
            inputs,
            output,
            params_extra,
            true,
            |num_inputs, num_params, spec| {
                synthesize_fused_elementwise::<T, E>(
                    entry_point,
                    expr,
                    num_inputs,
                    num_params,
                    spec,
                )
                .map_err(|e| HephaestusError::InvalidConfiguration {
                    message: format!("fused elementwise synthesis failed: {e}"),
                })
            },
        )
    }

    /// Synthesize, cache, tune, and execute a single-pass fused elementwise kernel
    /// built from a dynamic arena-backed [`FusedExprGraph<T>`] (with CSE and auto-FMA).
    ///
    /// # Errors
    /// Returns [`HephaestusError`] on invalid buffers, synthesis/lowering failure, or GPU error.
    #[expect(
        clippy::too_many_arguments,
        reason = "public launch API accepts device, name, graph, root, inputs, output, and raw uniform tail"
    )]
    pub fn execute_fused_graph_elementwise<T: IrScalar + Pod>(
        &mut self,
        device: &WgpuDevice,
        entry_point: &str,
        graph: &FusedExprGraph<T>,
        root: ExprNodeId,
        inputs: &[&WgpuBuffer<T>],
        output: &WgpuBuffer<T>,
        params_extra: &[u8],
    ) -> Result<KernelSpecialization> {
        self.execute_elementwise_impl(
            device,
            2,
            graph.fingerprint(root),
            inputs,
            output,
            params_extra,
            false,
            |num_inputs, num_params, spec| {
                synthesize_fused_graph_elementwise::<T>(
                    entry_point,
                    graph,
                    root,
                    num_inputs,
                    num_params,
                    spec,
                )
                .map_err(|e| HephaestusError::InvalidConfiguration {
                    message: format!("fused graph synthesis failed: {e}"),
                })
            },
        )
    }

    /// Synthesize, cache, tune, and execute a single-pass fused map-reduce kernel
    /// with workgroup shared-memory parallel tree reduction.
    ///
    /// Returns `(chosen_specialization, num_workgroup_partials_written)`.
    ///
    /// # Errors
    /// Returns [`HephaestusError`] on invalid buffers, insufficient `partials_out`
    /// length, synthesis/lowering failure, or GPU error.
    #[expect(
        clippy::too_many_arguments,
        reason = "public launch API accepts device, name, expr, reduction op, inputs, partials, and raw uniform tail"
    )]
    pub fn execute_fused_map_reduce<T: IrScalar + Pod, E: IrExpr<T>>(
        &mut self,
        device: &WgpuDevice,
        entry_point: &str,
        expr: E,
        op: ReduceOp,
        inputs: &[&WgpuBuffer<T>],
        partials_out: &WgpuBuffer<T>,
        params_extra: &[u8],
    ) -> Result<(KernelSpecialization, u32)> {
        self.execute_map_reduce_impl(
            device,
            3,
            expr.fingerprint(),
            op,
            inputs,
            partials_out,
            params_extra,
            |num_inputs, num_params, spec| {
                synthesize_fused_map_reduce::<T, E>(
                    entry_point,
                    expr,
                    op,
                    num_inputs,
                    num_params,
                    spec,
                )
                .map_err(|e| HephaestusError::InvalidConfiguration {
                    message: format!("fused map-reduce synthesis failed: {e}"),
                })
            },
        )
    }

    /// Synthesize, cache, tune, and execute a single-pass fused map-reduce kernel
    /// built from a dynamic arena-backed [`FusedExprGraph<T>`] and workgroup
    /// shared-memory parallel tree reduction.
    ///
    /// Returns `(chosen_specialization, num_workgroup_partials_written)`.
    ///
    /// # Errors
    /// Returns [`HephaestusError`] on invalid buffers, insufficient `partials_out`
    /// length, synthesis/lowering failure, or GPU error.
    #[expect(
        clippy::too_many_arguments,
        reason = "public launch API accepts device, name, graph, root, reduction op, inputs, partials, and raw uniform tail"
    )]
    pub fn execute_fused_graph_map_reduce<T: IrScalar + Pod>(
        &mut self,
        device: &WgpuDevice,
        entry_point: &str,
        graph: &FusedExprGraph<T>,
        root: ExprNodeId,
        op: ReduceOp,
        inputs: &[&WgpuBuffer<T>],
        partials_out: &WgpuBuffer<T>,
        params_extra: &[u8],
    ) -> Result<(KernelSpecialization, u32)> {
        self.execute_map_reduce_impl(
            device,
            4,
            graph.fingerprint(root),
            op,
            inputs,
            partials_out,
            params_extra,
            |num_inputs, num_params, spec| {
                synthesize_fused_graph_map_reduce::<T>(
                    entry_point,
                    graph,
                    root,
                    op,
                    num_inputs,
                    num_params,
                    spec,
                )
                .map_err(|e| HephaestusError::InvalidConfiguration {
                    message: format!("fused graph map-reduce synthesis failed: {e}"),
                })
            },
        )
    }
}
