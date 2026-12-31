use hephaestus_core::{BlockWidth, HephaestusError, Result};

mod key;

pub(crate) use key::PipelineKey;
#[cfg(feature = "decomposition")]
pub(crate) use key::{CholeskyStage, ColPivQrStage, FullPivLuStage, LuStage, QrStage};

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
    use super::{LaunchConfig, PipelineKey};
    use crate::RocmDevice;
    use crate::infrastructure::device::{
        CurrentHipDevice, RocmContext, check_status, status_message,
    };
    use crate::infrastructure::driver::{
        HIP_SUCCESS, HIPRTC_SUCCESS, HipDriver, HipRtcDriver, HipRtcResult,
    };
    use core::ffi::{c_char, c_void};
    use std::collections::HashMap;
    use std::ffi::{CStr, CString};
    use std::hash::{Hash, Hasher};
    use std::ptr;
    use std::sync::{Arc, Mutex, OnceLock};

    const CACHE_SHARDS: usize = 16;

    type PipelineSlot = Arc<OnceLock<Arc<RocmKernel>>>;
    type PipelineShard = Mutex<HashMap<PipelineKey, PipelineSlot>>;

    /// Sharded cache of kernels compiled for one HIP device context.
    ///
    /// Compiling happens outside all shard locks, coordinated per key via
    /// `Arc<OnceLock<Arc<RocmKernel>>>`.
    pub(crate) struct PipelineCache {
        shards: [PipelineShard; CACHE_SHARDS],
    }

    impl PipelineCache {
        #[inline]
        fn shard_for(&self, key: &PipelineKey) -> &PipelineShard {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut hasher);
            let idx = (hasher.finish() as usize) & (CACHE_SHARDS - 1);
            &self.shards[idx]
        }
    }

    pub(crate) fn new_cache() -> Arc<PipelineCache> {
        Arc::new(PipelineCache {
            shards: std::array::from_fn(|_| Mutex::new(HashMap::new())),
        })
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

    pub(crate) fn cached_kernel(
        device: &RocmDevice,
        key: PipelineKey,
        func_name: &str,
        source: impl FnOnce() -> String,
    ) -> hephaestus_core::Result<Arc<RocmKernel>> {
        let cell = {
            let mut shard = device
                .pipeline_cache
                .shard_for(&key)
                .lock()
                .expect("ROCm pipeline cache shard mutex is not poisoned");
            shard
                .entry(key)
                .or_insert_with(|| Arc::new(OnceLock::new()))
                .clone()
        };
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
pub(crate) use native::{PipelineCache, RocmKernel, cached_kernel, launch_kernel, new_cache};

#[cfg(not(feature = "rocm"))]
mod unavailable {
    use super::{LaunchConfig, PipelineKey};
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
pub(crate) use unavailable::{RocmKernel, cached_kernel, launch_kernel};
