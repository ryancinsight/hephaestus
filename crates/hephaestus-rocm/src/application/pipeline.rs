use hephaestus_core::{BlockWidth, FusionPipelineKey, HephaestusError, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

mod key;

pub(crate) use key::PipelineKey;
#[cfg(feature = "decomposition")]
pub(crate) use key::{CholeskyStage, ColPivQrStage, FullPivLuStage, LuStage, QrStage};

/// Default maximum compiled runtime-fusion kernels retained per ROCm device.
#[cfg_attr(not(any(feature = "rocm", test)), allow(dead_code))]
pub(crate) const DEFAULT_ROCM_FUSION_CACHE_CAPACITY: usize = 256;

/// Occupancy and hit/miss counters for the bounded ROCm runtime-fusion cache.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RocmFusionCacheStats {
    pub(crate) entries: usize,
    pub(crate) max_entries: usize,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) evictions: u64,
}

type FusionCell<V> = Arc<OnceLock<Arc<V>>>;

/// Bounded, lock-sharded FIFO cache for runtime-generated ROCm fusion kernels.
///
/// Mirrors `hephaestus-cuda`'s `BoundedCudaFusionCache` using
/// `moirai_sync::sync::ConcurrentHashMap` for sharded lookups and a FIFO queue
/// for eviction so dynamic expression workloads cannot leak HIP module VRAM
/// without bound.
#[derive(Debug)]
#[cfg_attr(not(any(feature = "rocm", test)), allow(dead_code))]
pub(crate) struct BoundedRocmFusionCache<V> {
    entries: moirai_sync::sync::ConcurrentHashMap<FusionPipelineKey, FusionCell<V>>,
    order: Mutex<VecDeque<FusionPipelineKey>>,
    max_entries: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl<V> Default for BoundedRocmFusionCache<V> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(not(any(feature = "rocm", test)), allow(dead_code))]
impl<V> BoundedRocmFusionCache<V> {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_capacity(DEFAULT_ROCM_FUSION_CACHE_CAPACITY)
    }

    #[must_use]
    pub(crate) fn with_capacity(max_entries: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: moirai_sync::sync::ConcurrentHashMap::new(),
            order: Mutex::new(VecDeque::with_capacity(cap.min(512))),
            max_entries: cap,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    pub(crate) fn get_or_insert_cell(
        &self,
        key: FusionPipelineKey,
    ) -> std::result::Result<(FusionCell<V>, bool), String> {
        if let Ok(Some(cell)) = self.entries.get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((cell, true));
        }
        let mut order = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Ok(Some(cell)) = self.entries.get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok((cell, true));
        }
        while order.len() >= self.max_entries {
            if let Some(oldest) = order.pop_front() {
                let _ = self.entries.remove(&oldest);
                self.evictions.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
        let cell: FusionCell<V> = Arc::new(OnceLock::new());
        match self.entries.insert(key.clone(), Arc::clone(&cell)) {
            Ok(None) => {
                order.push_back(key);
                self.misses.fetch_add(1, Ordering::Relaxed);
                Ok((cell, false))
            }
            Ok(Some(existing)) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok((existing, true))
            }
            Err(error) => Err(format!("{error:?}")),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn stats(&self) -> RocmFusionCacheStats {
        let entries = self
            .order
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        RocmFusionCacheStats {
            entries,
            max_entries: self.max_entries,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

/// Grid/block launch configuration for a one-dimensional HIP kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaunchConfig {
    pub(crate) grid: (u32, u32, u32),
    pub(crate) block: (u32, u32, u32),
    pub(crate) shared_bytes: u32,
}

impl LaunchConfig {
    #[must_use]
    pub(crate) const fn linear(grid_x: u32, width: BlockWidth) -> Self {
        Self {
            grid: (grid_x, 1, 1),
            block: (width.get(), 1, 1),
            shared_bytes: 0,
        }
    }

    #[must_use]
    pub(crate) const fn linear_shared(grid_x: u32, width: BlockWidth, shared_bytes: u32) -> Self {
        Self {
            grid: (grid_x, 1, 1),
            block: (width.get(), 1, 1),
            shared_bytes,
        }
    }

    #[must_use]
    pub(crate) const fn planar(grid_x: u32, grid_y: u32, block_x: u32, block_y: u32) -> Self {
        Self {
            grid: (grid_x, grid_y, 1),
            block: (block_x, block_y, 1),
            shared_bytes: 0,
        }
    }

    #[must_use]
    pub(crate) const fn batched_planar(
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
    ) -> Self {
        Self {
            grid: (grid_x, grid_y, grid_z),
            block: (block_x, block_y, 1),
            shared_bytes: 0,
        }
    }
}

/// Calculate a checked one-dimensional grid size.
pub(crate) fn grid_size(work_items: usize, width: BlockWidth) -> Result<u32> {
    let work_items = u64::try_from(work_items).map_err(|_| HephaestusError::DispatchFailed {
        message: format!("ROCm work-item count {work_items} exceeds u64 range"),
    })?;
    width
        .checked_covering_blocks(work_items)
        .ok_or_else(|| HephaestusError::DispatchFailed {
            message: format!(
                "ROCm work-item count {work_items} exceeds the HIP grid limit at block width {}",
                width.get()
            ),
        })
}

#[cfg(feature = "rocm")]
mod native {
    use super::{BoundedRocmFusionCache, LaunchConfig, PipelineKey};
    use crate::RocmDevice;
    use crate::infrastructure::device::{
        CurrentHipDevice, RocmContext, check_status, status_message,
    };
    use crate::infrastructure::driver::{
        HIP_SUCCESS, HIPRTC_SUCCESS, HipDriver, HipRtcDriver, HipRtcResult,
    };
    use core::ffi::{c_char, c_void};
    use hephaestus_core::FusionPipelineKey;
    use std::ffi::{CStr, CString};
    use std::ptr;
    use std::sync::{Arc, OnceLock};

    type PipelineSlot = Arc<OnceLock<Arc<RocmKernel>>>;

    /// Sharded cache of kernels compiled for one HIP device context.
    ///
    /// Backed by `moirai_sync::sync::ConcurrentHashMap` for cache-line-aligned
    /// read-parallel shards matching `hephaestus-cuda` and `hephaestus-wgpu`.
    /// Compiling happens outside all shard locks via `Arc<OnceLock<Arc<RocmKernel>>>`.
    pub(crate) type PipelineCache = moirai_sync::sync::ConcurrentHashMap<PipelineKey, PipelineSlot>;

    pub(crate) fn new_cache() -> Arc<PipelineCache> {
        Arc::new(PipelineCache::new())
    }

    pub(crate) fn new_fusion_cache() -> Arc<BoundedRocmFusionCache<RocmKernel>> {
        Arc::new(BoundedRocmFusionCache::new())
    }

    /// A loaded HIP module and its entry point, owned by the device cache.
    pub(crate) struct RocmKernel {
        module: *mut c_void,
        function: *mut c_void,
        context: Arc<RocmContext>,
    }

    // SAFETY: HIP module and function handles are process-owned opaque
    // handles. Every operation binds `context` on the calling thread before
    // using them, and destruction performs the same rebinding and restores
    // the previous active device.
    unsafe impl Send for RocmKernel {}
    // SAFETY: Kernel launches use the thread-local HIP device binding and the
    // immutable handles are safe to share; cache mutation is guarded by its
    // surrounding `Mutex`.
    unsafe impl Sync for RocmKernel {}

    impl Drop for RocmKernel {
        fn drop(&mut self) {
            if self.module.is_null() {
                return;
            }
            let driver = self.context.driver();
            let previous = CurrentHipDevice::capture(driver);
            if self.context.set_current().is_err() {
                debug_assert!(false, "ROCm kernel drop: device selection failed");
                if let Some(prev) = previous {
                    prev.restore();
                }
                return;
            }
            // SAFETY: `self.module` was returned by `hipModuleLoadData` and is
            // owned by this cache entry exactly once.
            let status = unsafe { (driver.module_unload)(self.module) };
            debug_assert_eq!(
                status,
                HIP_SUCCESS,
                "hipModuleUnload failed: {}",
                status_message(driver, status, "hipModuleUnload")
            );
            if let Some(prev) = previous {
                prev.restore();
            }
        }
    }

    struct HipRtcProgram {
        handle: *mut c_void,
        rtc: &'static HipRtcDriver,
    }

    impl Drop for HipRtcProgram {
        fn drop(&mut self) {
            if self.handle.is_null() {
                return;
            }
            // SAFETY: the handle was created by `hiprtcCreateProgram` and is
            // destroyed exactly once when this guard leaves scope.
            let status = unsafe { (self.rtc.destroy_program)(&mut self.handle) };
            debug_assert_eq!(status, HIPRTC_SUCCESS, "hiprtcDestroyProgram failed");
        }
    }

    fn rtc_message(rtc: &HipRtcDriver, status: HipRtcResult, operation: &str) -> String {
        // SAFETY: hipRTC returns a process-lifetime null-terminated diagnostic
        // string for a result code, or a null pointer.
        let detail = unsafe {
            let ptr = (rtc.get_error_string)(status);
            if ptr.is_null() {
                None
            } else {
                Some(CStr::from_ptr(ptr).to_string_lossy().into_owned())
            }
        };
        match detail {
            Some(detail) => format!("{operation} -> {detail} (status {status})"),
            None => format!("{operation} -> unknown hipRTC status {status}"),
        }
    }

    fn rtc_failure(
        rtc: &HipRtcDriver,
        status: HipRtcResult,
        operation: &str,
    ) -> hephaestus_core::HephaestusError {
        hephaestus_core::HephaestusError::DispatchFailed {
            message: rtc_message(rtc, status, operation),
        }
    }

    fn compile_to_code(source: &str) -> hephaestus_core::Result<Vec<u8>> {
        let rtc = HipRtcDriver::get()?;
        let source = CString::new(source).map_err(|error| {
            hephaestus_core::HephaestusError::DispatchFailed {
                message: format!("ROCm kernel source contains NUL: {error}"),
            }
        })?;
        let name = CString::new("hephaestus_kernel").map_err(|error| {
            hephaestus_core::HephaestusError::DispatchFailed {
                message: format!("ROCm kernel name contains NUL: {error}"),
            }
        })?;
        let mut handle: *mut c_void = ptr::null_mut();
        // SAFETY: all pointers refer to live NUL-terminated strings or valid
        // out-pointers, and no headers/options are supplied.
        let status = unsafe {
            (rtc.create_program)(
                &mut handle,
                source.as_ptr(),
                name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            )
        };
        if status != HIPRTC_SUCCESS {
            return Err(rtc_failure(rtc, status, "hiprtcCreateProgram"));
        }
        let program = HipRtcProgram { handle, rtc };

        // SAFETY: `program.handle` is a live hipRTC program and no compile
        // options are passed.
        let status = unsafe { (rtc.compile_program)(program.handle, 0, ptr::null()) };
        if status != HIPRTC_SUCCESS {
            let mut log_size = 0_usize;
            // SAFETY: the program is live and `log_size` is a valid out-pointer.
            let log_status = unsafe { (rtc.get_program_log_size)(program.handle, &mut log_size) };
            let log = if log_status == HIPRTC_SUCCESS && log_size > 0 {
                let mut bytes = vec![0 as c_char; log_size + 1];
                // SAFETY: `bytes` has room for at least `log_size` bytes plus a
                // trailing NUL sentinel for safe CStr reading.
                let read_status =
                    unsafe { (rtc.get_program_log)(program.handle, bytes.as_mut_ptr()) };
                if read_status == HIPRTC_SUCCESS {
                    // SAFETY: `bytes` is explicitly NUL-terminated by the extra
                    // zero byte allocated above.
                    Some(
                        unsafe { CStr::from_ptr(bytes.as_ptr()) }
                            .to_string_lossy()
                            .into_owned(),
                    )
                } else {
                    None
                }
            } else {
                None
            };
            let message = match log {
                Some(log) => format!(
                    "{}; compiler log: {log}",
                    rtc_message(rtc, status, "hiprtcCompileProgram")
                ),
                None => rtc_message(rtc, status, "hiprtcCompileProgram"),
            };
            return Err(hephaestus_core::HephaestusError::DispatchFailed { message });
        }

        let mut code_size = 0_usize;
        // SAFETY: the program is live and `code_size` is a valid out-pointer.
        let status = unsafe { (rtc.get_code_size)(program.handle, &mut code_size) };
        if status != HIPRTC_SUCCESS {
            return Err(rtc_failure(rtc, status, "hiprtcGetCodeSize"));
        }
        let mut code = vec![0_u8; code_size];
        // SAFETY: `code` has the size reported by hipRTC and remains live for
        // the duration of the call.
        let status = unsafe { (rtc.get_code)(program.handle, code.as_mut_ptr().cast::<c_char>()) };
        if status != HIPRTC_SUCCESS {
            return Err(rtc_failure(rtc, status, "hiprtcGetCode"));
        }
        Ok(code)
    }

    fn cached_kernel_in_cell(
        device: &RocmDevice,
        cell: &PipelineSlot,
        func_name: &str,
        source: impl FnOnce() -> String,
    ) -> hephaestus_core::Result<Arc<RocmKernel>> {
        if let Some(kernel) = cell.get() {
            return Ok(kernel.clone());
        }

        device.context.set_current()?;
        let driver: &HipDriver = device.context.driver();
        let code = compile_to_code(&source())?;
        let func_name = CString::new(func_name).map_err(|error| {
            hephaestus_core::HephaestusError::DispatchFailed {
                message: format!("ROCm kernel name contains NUL: {error}"),
            }
        })?;
        let mut module: *mut c_void = ptr::null_mut();
        // SAFETY: the HIP device is current, `code` is a live code object, and
        // `module` is a valid out-pointer.
        let status =
            unsafe { (driver.module_load_data)(&mut module, code.as_ptr().cast::<c_void>()) };
        if status != HIP_SUCCESS {
            return Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: status_message(driver, status, "hipModuleLoadData"),
            });
        }
        let mut function: *mut c_void = ptr::null_mut();
        // SAFETY: `module` is live, `func_name` is NUL-terminated, and
        // `function` is a valid out-pointer.
        let status =
            unsafe { (driver.module_get_function)(&mut function, module, func_name.as_ptr()) };
        if status != HIP_SUCCESS {
            // SAFETY: `module` was successfully loaded above and has not been
            // transferred to a kernel owner on this error path.
            let unload_status = unsafe { (driver.module_unload)(module) };
            debug_assert_eq!(unload_status, HIP_SUCCESS);
            return Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: status_message(driver, status, "hipModuleGetFunction"),
            });
        }
        let compiled = Arc::new(RocmKernel {
            module,
            function,
            context: device.context.clone(),
        });
        Ok(cell.get_or_init(|| compiled).clone())
    }

    pub(crate) fn cached_kernel(
        device: &RocmDevice,
        key: PipelineKey,
        func_name: &str,
        source: impl FnOnce() -> String,
    ) -> hephaestus_core::Result<Arc<RocmKernel>> {
        let cell = device
            .pipeline_cache
            .get_or_insert_with(key, || Arc::new(OnceLock::new()))
            .map_err(|e| hephaestus_core::HephaestusError::DispatchFailed {
                message: format!("ROCm pipeline cache segment poisoned: {e}"),
            })?;
        cached_kernel_in_cell(device, &cell, func_name, source)
    }

    pub(crate) fn cached_fusion_kernel(
        device: &RocmDevice,
        key: FusionPipelineKey,
        func_name: &str,
        source: impl FnOnce() -> String,
    ) -> hephaestus_core::Result<Arc<RocmKernel>> {
        let (cell, _hit) = device
            .fusion_pipeline_cache
            .get_or_insert_cell(key)
            .map_err(|e| hephaestus_core::HephaestusError::DispatchFailed {
                message: format!("ROCm fusion pipeline cache segment poisoned: {e}"),
            })?;
        cached_kernel_in_cell(device, &cell, func_name, source)
    }

    pub(crate) fn launch_kernel(
        device: &RocmDevice,
        kernel: &RocmKernel,
        config: LaunchConfig,
        args: &mut [*mut c_void],
    ) -> hephaestus_core::Result<()> {
        if !Arc::ptr_eq(&kernel.context, &device.context) {
            return Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "ROCm kernel belongs to a different device context".to_owned(),
            });
        }
        device.context.set_current()?;
        let driver = device.context.driver();
        // SAFETY: the module entry point belongs to this current HIP context;
        // dimensions and argument storage are validated/owned by the caller,
        // and `args` remains live through the synchronous launch call.
        let status = unsafe {
            (driver.module_launch_kernel)(
                kernel.function,
                config.grid.0,
                config.grid.1,
                config.grid.2,
                config.block.0,
                config.block.1,
                config.block.2,
                config.shared_bytes,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        check_status(driver, status, "hipModuleLaunchKernel")
    }
}

#[cfg(feature = "rocm")]
pub(crate) use native::{
    PipelineCache, RocmKernel, cached_fusion_kernel, cached_kernel, launch_kernel, new_cache,
    new_fusion_cache,
};

#[cfg(not(feature = "rocm"))]
mod unavailable {
    use super::{FusionPipelineKey, LaunchConfig, PipelineKey};
    use crate::RocmDevice;
    use std::sync::Arc;

    pub(crate) fn cached_kernel(
        _device: &RocmDevice,
        _key: PipelineKey,
        _func_name: &str,
        source: impl FnOnce() -> String,
    ) -> hephaestus_core::Result<Arc<RocmKernel>> {
        let _ = (source,);
        Err(hephaestus_core::HephaestusError::AdapterUnavailable {
            message: "ROCm backend unavailable: enable the `rocm` feature with ROCm installed"
                .to_string(),
        })
    }

    pub(crate) fn cached_fusion_kernel(
        _device: &RocmDevice,
        _key: FusionPipelineKey,
        _func_name: &str,
        source: impl FnOnce() -> String,
    ) -> hephaestus_core::Result<Arc<RocmKernel>> {
        let _ = (source,);
        Err(hephaestus_core::HephaestusError::AdapterUnavailable {
            message: "ROCm backend unavailable: enable the `rocm` feature with ROCm installed"
                .to_string(),
        })
    }

    pub(crate) fn launch_kernel(
        _device: &RocmDevice,
        _kernel: &RocmKernel,
        _config: LaunchConfig,
        _args: &mut [*mut core::ffi::c_void],
    ) -> hephaestus_core::Result<()> {
        Err(hephaestus_core::HephaestusError::AdapterUnavailable {
            message: "ROCm backend unavailable: enable the `rocm` feature with ROCm installed"
                .to_string(),
        })
    }

    #[derive(Debug)]
    pub(crate) struct RocmKernel;
}

#[cfg(not(feature = "rocm"))]
pub(crate) use unavailable::{RocmKernel, cached_fusion_kernel, cached_kernel, launch_kernel};

#[cfg(test)]
mod tests {
    use super::*;
    use hephaestus_core::FusedReduction;
    use std::any::TypeId;

    fn key(expr: &str, reduction: Option<FusedReduction>) -> FusionPipelineKey {
        FusionPipelineKey {
            family: TypeId::of::<()>(),
            scalar: TypeId::of::<f32>(),
            rank: 1,
            input_count: 1,
            reduction,
            expression: Arc::from(expr),
        }
    }

    #[test]
    fn bounded_rocm_fusion_cache_enforces_fifo_capacity_and_tracks_stats() {
        let cache: BoundedRocmFusionCache<u32> = BoundedRocmFusionCache::with_capacity(2);
        let (c1, hit1) = cache.get_or_insert_cell(key("a", None)).expect("insert a");
        assert!(!hit1);
        let (c1_again, hit1_again) = cache.get_or_insert_cell(key("a", None)).expect("hit a");
        assert!(hit1_again);
        assert!(Arc::ptr_eq(&c1, &c1_again));

        let (_, hit2) = cache.get_or_insert_cell(key("b", None)).expect("insert b");
        assert!(!hit2);
        let (_, hit3) = cache.get_or_insert_cell(key("c", None)).expect("insert c");
        assert!(!hit3);

        let stats = cache.stats();
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.max_entries, 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.evictions, 1);

        let (_, hit_a_evicted) = cache
            .get_or_insert_cell(key("a", None))
            .expect("reinsert a");
        assert!(!hit_a_evicted);
    }

    #[test]
    fn bounded_rocm_fusion_cache_distinguishes_expressions_and_reductions() {
        let cache: BoundedRocmFusionCache<u32> = BoundedRocmFusionCache::with_capacity(8);
        let (expr_a, _) = cache
            .get_or_insert_cell(key("input_0 + 1.0", None))
            .expect("insert expr a");
        let (expr_b, hit_b) = cache
            .get_or_insert_cell(key("input_0 - 1.0", None))
            .expect("insert expr b");
        assert!(!hit_b);
        assert!(!Arc::ptr_eq(&expr_a, &expr_b));

        let (sum_cell, hit_sum) = cache
            .get_or_insert_cell(key("input_0 + 1.0", Some(FusedReduction::Sum)))
            .expect("insert sum");
        let (mean_cell, hit_mean) = cache
            .get_or_insert_cell(key("input_0 + 1.0", Some(FusedReduction::Mean)))
            .expect("insert mean");
        assert!(!hit_sum);
        assert!(!hit_mean);
        assert!(!Arc::ptr_eq(&expr_a, &sum_cell));
        assert!(!Arc::ptr_eq(&sum_cell, &mean_cell));
    }
}
