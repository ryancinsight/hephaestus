use std::ffi::CStr;
use std::sync::Arc;

use hephaestus_core::{ComputeDevice, DeviceInfo, DeviceLimits, HephaestusError, Result};

use super::driver::{
    HIP_ERROR_INVALID_DEVICE, HIP_ERROR_NO_DEVICE, HIP_SUCCESS, HipDriver, HipError,
};
use super::query::{
    RocmDeviceFeatures, query_device_features, query_device_info, query_device_limits,
    query_memory_info, query_topology,
};

/// A thread-bindable ROCm device identity backed by a process-owned [`HipDriver`].
///
/// HIP stores the current device in thread-local state. The context records
/// the ordinal and rebinds it before every runtime operation.
#[derive(Debug)]
pub(crate) struct RocmContext {
    ordinal: i32,
    driver: &'static HipDriver,
}

impl RocmContext {
    fn new(ordinal: i32, driver: &'static HipDriver) -> Self {
        Self { ordinal, driver }
    }

    pub(super) fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub(crate) fn driver(&self) -> &'static HipDriver {
        self.driver
    }

    pub(crate) fn set_current(&self) -> Result<()> {
        // SAFETY: `self.ordinal` was validated against `hipGetDeviceCount`
        // during acquisition and is passed unchanged to HIP's thread-local
        // device selector.
        let status = unsafe { (self.driver.set_device)(self.ordinal) };
        check_status(self.driver, status, "hipSetDevice")
    }
}

/// Captures the calling thread's active HIP device ordinal so drop-time buffer
/// and kernel cleanup never silently retarget another GPU on the same thread.
pub(crate) struct CurrentHipDevice {
    ordinal: i32,
    driver: &'static HipDriver,
}

impl CurrentHipDevice {
    pub(crate) fn capture(driver: &'static HipDriver) -> Option<Self> {
        let mut ordinal = 0;
        // SAFETY: `ordinal` is a valid out-pointer for `hipGetDevice`.
        let status = unsafe { (driver.get_device)(&mut ordinal) };
        if status == HIP_SUCCESS {
            Some(Self { ordinal, driver })
        } else {
            None
        }
    }

    pub(crate) fn restore(self) {
        // SAFETY: `self.ordinal` was returned by `hipGetDevice` on this thread.
        let status = unsafe { (self.driver.set_device)(self.ordinal) };
        if status != HIP_SUCCESS {
            tracing::error!(
                operation = "hipSetDevice",
                ordinal = self.ordinal,
                status,
                "ROCm drop-time device restoration failed"
            );
        }
    }
}

pub(crate) fn status_message(driver: &HipDriver, status: HipError, operation: &str) -> String {
    // SAFETY: HIP returns either a null pointer or a process-lifetime
    // null-terminated diagnostic string for an error code.
    let detail = unsafe {
        let ptr = (driver.get_error_string)(status);
        if ptr.is_null() {
            None
        } else {
            Some(CStr::from_ptr(ptr).to_string_lossy().into_owned())
        }
    };
    match detail {
        Some(detail) => format!("{operation} -> {detail} (status {status})"),
        None => format!("{operation} -> unknown HIP status {status}"),
    }
}

pub(crate) fn check_status(driver: &HipDriver, status: HipError, operation: &str) -> Result<()> {
    if status == HIP_SUCCESS {
        Ok(())
    } else {
        Err(HephaestusError::DeviceUnavailable {
            message: status_message(driver, status, operation),
        })
    }
}

/// An acquired AMD device backed by the dynamically loaded ROCm HIP runtime.
#[derive(Clone)]
pub struct RocmDevice {
    pub(crate) context: Arc<RocmContext>,
    pub(super) limits: DeviceLimits,
    pub(super) features: RocmDeviceFeatures,
    topology: Arc<themis::GpuTopology>,
    device_info: Arc<DeviceInfo>,
    pub(crate) pipeline_cache: std::sync::Arc<crate::application::pipeline::PipelineCache>,
    pub(crate) fusion_pipeline_cache: std::sync::Arc<
        crate::application::pipeline::BoundedRocmFusionCache<
            crate::application::pipeline::RocmKernel,
        >,
    >,
}

impl core::fmt::Debug for RocmDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RocmDevice")
            .field("device_info", &self.device_info)
            .finish_non_exhaustive()
    }
}

impl RocmDevice {
    pub(crate) fn same_context(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.context, &other.context)
    }

    pub(crate) fn bind(&self) -> Result<()> {
        self.context.set_current()
    }

    /// Return the number of visible HIP devices on this system.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::AdapterUnavailable`] when the HIP runtime is
    /// absent or reports no devices, or [`HephaestusError::DeviceUnavailable`]
    /// on a runtime fault.
    pub fn device_count() -> Result<usize> {
        let driver = HipDriver::get()?;
        let mut count = 0;
        // SAFETY: `count` is a valid out-pointer for HIP's device count.
        let status = unsafe { (driver.get_device_count)(&mut count) };
        if status != HIP_SUCCESS {
            let message = status_message(driver, status, "hipGetDeviceCount");
            return Err(
                if status == HIP_ERROR_NO_DEVICE || status == HIP_ERROR_INVALID_DEVICE {
                    HephaestusError::AdapterUnavailable { message }
                } else {
                    HephaestusError::DeviceUnavailable { message }
                },
            );
        }
        usize::try_from(count).map_err(|_| HephaestusError::AdapterUnavailable {
            message: format!("ROCm device count {count} is negative"),
        })
    }

    /// Acquire the default AMD device (ordinal zero).
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::AdapterUnavailable`] when ROCm or an AMD
    /// device is unavailable, and a typed device error when HIP cannot query
    /// the acquired device.
    pub fn try_default() -> Result<Self> {
        Self::try_with_ordinal(0)
    }

    /// Acquire an AMD device by HIP ordinal.
    ///
    /// # Errors
    ///
    /// Returns a typed acquisition error when the HIP runtime or ordinal is
    /// unavailable, or when the acquired device cannot satisfy its own
    /// driver-backed capability queries.
    pub fn try_with_ordinal(device_ordinal: usize) -> Result<Self> {
        let ordinal =
            i32::try_from(device_ordinal).map_err(|_| HephaestusError::AdapterUnavailable {
                message: format!("ROCm device ordinal {device_ordinal} exceeds i32 range"),
            })?;
        let driver = HipDriver::get()?;
        let mut count = 0;
        // SAFETY: `count` is a valid out-pointer for HIP's device count.
        let status = unsafe { (driver.get_device_count)(&mut count) };
        if status != HIP_SUCCESS {
            let message = status_message(driver, status, "hipGetDeviceCount");
            return Err(
                if status == HIP_ERROR_NO_DEVICE || status == HIP_ERROR_INVALID_DEVICE {
                    HephaestusError::AdapterUnavailable { message }
                } else {
                    HephaestusError::DeviceUnavailable { message }
                },
            );
        }
        if ordinal < 0 || ordinal >= count {
            return Err(HephaestusError::AdapterUnavailable {
                message: format!("ROCm device ordinal {ordinal} unavailable; device count {count}"),
            });
        }

        let context = Arc::new(RocmContext::new(ordinal, driver));
        context.set_current()?;
        let limits = query_device_limits(&context)?;
        let features = query_device_features();
        let topology = Arc::new(query_topology(&context)?);
        let device_info = Arc::new(query_device_info(&context, device_ordinal)?);
        let device = Self {
            context,
            limits,
            features,
            topology,
            device_info,
            pipeline_cache: crate::application::pipeline::new_cache(),
            fusion_pipeline_cache: crate::application::pipeline::new_fusion_cache(),
        };

        let buffer =
            device
                .alloc_zeroed::<u32>(1)
                .map_err(|error| HephaestusError::AdapterUnavailable {
                    message: format!("ROCm sanity allocation failed: {error}"),
                })?;
        let host = [42_u32];
        device.write_buffer(&buffer, &host).map_err(|error| {
            HephaestusError::AdapterUnavailable {
                message: format!("ROCm sanity write failed: {error}"),
            }
        })?;
        let mut roundtrip = [0_u32];
        device.download(&buffer, &mut roundtrip).map_err(|error| {
            HephaestusError::AdapterUnavailable {
                message: format!("ROCm sanity download failed: {error}"),
            }
        })?;
        if roundtrip != host {
            return Err(HephaestusError::AdapterUnavailable {
                message: format!("ROCm sanity transfer mismatch: {roundtrip:?} != {host:?}"),
            });
        }
        Ok(device)
    }

    /// Return the device's provider topology snapshot.
    #[must_use]
    pub fn topology(&self) -> Option<&themis::GpuTopology> {
        Some(&self.topology)
    }

    /// Return backend-neutral hardware identity metadata for this AMD device.
    #[must_use]
    pub fn device_info(&self) -> &DeviceInfo {
        &self.device_info
    }

    /// Query currently unallocated device memory in bytes via `hipMemGetInfo`.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::DeviceUnavailable`] when binding the device
    /// or querying HIP memory fails.
    pub fn free_memory_bytes(&self) -> Result<u64> {
        let (free_bytes, _) = query_memory_info(&self.context)?;
        u64::try_from(free_bytes).map_err(|_| HephaestusError::DeviceUnavailable {
            message: format!("ROCm free memory {free_bytes} exceeds u64"),
        })
    }

    pub(super) fn allocation_tier(hint: themis::PlacementHint) -> Result<themis::MemoryTier> {
        match hint {
            themis::PlacementHint::Tier(tier) if !tier.is_host_allocatable() => {
                Err(HephaestusError::AllocationFailed {
                    message: format!(
                        "ROCm primary buffers cannot be allocated from budget-only tier {tier:?}"
                    ),
                })
            }
            themis::PlacementHint::Tier(_)
            | themis::PlacementHint::Current
            | themis::PlacementHint::Numa(_)
            | themis::PlacementHint::Domain(_)
            | themis::PlacementHint::Any => Ok(themis::MemoryTier::Device),
        }
    }

    pub(super) fn require_limits(actual: DeviceLimits, required: DeviceLimits) -> Result<()> {
        let comparable = [
            (
                "max_buffer_size",
                actual.max_buffer_size,
                required.max_buffer_size,
            ),
            (
                "max_compute_workgroup_size_x",
                u64::from(actual.max_compute_workgroup_size_x),
                u64::from(required.max_compute_workgroup_size_x),
            ),
            (
                "max_compute_workgroup_size_y",
                u64::from(actual.max_compute_workgroup_size_y),
                u64::from(required.max_compute_workgroup_size_y),
            ),
            (
                "max_compute_workgroup_size_z",
                u64::from(actual.max_compute_workgroup_size_z),
                u64::from(required.max_compute_workgroup_size_z),
            ),
            (
                "max_compute_invocations_per_workgroup",
                u64::from(actual.max_compute_invocations_per_workgroup),
                u64::from(required.max_compute_invocations_per_workgroup),
            ),
            (
                "max_compute_workgroup_storage_size",
                u64::from(actual.max_compute_workgroup_storage_size),
                u64::from(required.max_compute_workgroup_storage_size),
            ),
            (
                "max_immediate_size",
                u64::from(actual.max_immediate_size),
                u64::from(required.max_immediate_size),
            ),
        ];
        for (name, available, needed) in comparable {
            if available < needed {
                return Err(HephaestusError::DeviceUnavailable {
                    message: format!(
                        "ROCm device limit {name} {available} is below required {needed}"
                    ),
                });
            }
        }
        if let Some(needed) = required.max_storage_buffer_binding_size {
            let available = actual
                .max_storage_buffer_binding_size
                .unwrap_or(actual.max_buffer_size);
            if available < needed {
                return Err(HephaestusError::DeviceUnavailable {
                    message: format!(
                        "ROCm storage-buffer binding limit {available} is below required {needed}"
                    ),
                });
            }
        }
        if let Some(needed) = required.max_uniform_buffer_binding_size {
            let available = actual
                .max_uniform_buffer_binding_size
                .unwrap_or(actual.max_buffer_size);
            if available < needed {
                return Err(HephaestusError::DeviceUnavailable {
                    message: format!(
                        "ROCm uniform-buffer binding limit {available} is below required {needed}"
                    ),
                });
            }
        }
        Ok(())
    }
}
