use std::ffi::CStr;

use hephaestus_core::{
    DeviceInfo, DeviceKind, DeviceLimits, DeviceVendor, HephaestusError, PciBusId, Result,
};

use super::device::{RocmContext, check_status, status_message};
use super::driver::{HIP_SUCCESS, HipAttribute};

fn query_attribute(context: &RocmContext, attribute: HipAttribute, name: &str) -> Result<i32> {
    let mut value = 0;
    let driver = context.driver();
    // SAFETY: `value` is a valid out-pointer and `context.ordinal()` was
    // validated against `hipGetDeviceCount`.
    let status = unsafe { (driver.device_get_attribute)(&mut value, attribute, context.ordinal()) };
    if status == HIP_SUCCESS {
        Ok(value)
    } else {
        Err(HephaestusError::DeviceUnavailable {
            message: status_message(driver, status, name),
        })
    }
}

pub(super) fn query_memory_info(context: &RocmContext) -> Result<(usize, usize)> {
    context.set_current()?;
    let driver = context.driver();
    let mut free_bytes = 0_usize;
    let mut total_bytes = 0_usize;
    // SAFETY: both locals are valid out-pointers for HIP's byte counts.
    let status = unsafe { (driver.mem_get_info)(&mut free_bytes, &mut total_bytes) };
    check_status(driver, status, "hipMemGetInfo")?;
    Ok((free_bytes, total_bytes))
}

fn checked_positive(value: i32, name: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| HephaestusError::DeviceUnavailable {
        message: format!("ROCm attribute {name} returned negative value {value}"),
    })
}

pub(super) fn query_device_limits(context: &RocmContext) -> Result<DeviceLimits> {
    // Use stable device capacity (`total_bytes`) so busy devices are not
    // rejected against stale free-memory snapshots. Live free memory is
    // available via `RocmDevice::free_memory_bytes`.
    let (_, total_bytes) = query_memory_info(context)?;

    Ok(DeviceLimits {
        max_buffer_size: u64::try_from(total_bytes).map_err(|_| {
            HephaestusError::DeviceUnavailable {
                message: format!("ROCm total memory {total_bytes} exceeds u64"),
            }
        })?,
        max_compute_workgroup_size_x: checked_positive(
            query_attribute(context, HipAttribute::MaxBlockDimX, "max_block_dim_x")?,
            "max_block_dim_x",
        )?,
        max_compute_workgroup_size_y: checked_positive(
            query_attribute(context, HipAttribute::MaxBlockDimY, "max_block_dim_y")?,
            "max_block_dim_y",
        )?,
        max_compute_workgroup_size_z: checked_positive(
            query_attribute(context, HipAttribute::MaxBlockDimZ, "max_block_dim_z")?,
            "max_block_dim_z",
        )?,
        max_compute_invocations_per_workgroup: checked_positive(
            query_attribute(
                context,
                HipAttribute::MaxThreadsPerBlock,
                "max_threads_per_block",
            )?,
            "max_threads_per_block",
        )?,
        max_compute_workgroup_storage_size: checked_positive(
            query_attribute(
                context,
                HipAttribute::MaxSharedMemoryPerBlock,
                "max_shared_memory_per_block",
            )?,
            "max_shared_memory_per_block",
        )?,
        max_storage_buffers_per_shader_stage: None,
        max_buffers_and_acceleration_structures_per_shader_stage: None,
        max_storage_buffer_binding_size: None,
        max_uniform_buffer_binding_size: None,
        max_immediate_size: 0,
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RocmDeviceFeatures {
    pub(super) mappable_primary_buffers: bool,
}

pub(super) fn query_device_features() -> RocmDeviceFeatures {
    RocmDeviceFeatures {
        mappable_primary_buffers: false,
    }
}

pub(super) fn query_device_info(
    context: &RocmContext,
    backend_ordinal: usize,
) -> Result<DeviceInfo> {
    context.set_current()?;
    let driver = context.driver();
    let ordinal = context.ordinal();

    let name = driver
        .device_get_name
        .and_then(|get_name| {
            let mut buf = [0 as core::ffi::c_char; 256];
            // SAFETY: `buf` holds 256 writable bytes matching the supplied length.
            let status = unsafe { get_name(buf.as_mut_ptr(), buf.len() as i32, ordinal) };
            if status == HIP_SUCCESS {
                // Ensure NUL termination before reading as CStr.
                buf[buf.len() - 1] = 0;
                // SAFETY: `buf` is NUL-terminated above.
                let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
                    .to_string_lossy()
                    .trim()
                    .to_owned();
                (!s.is_empty()).then_some(s)
            } else {
                None
            }
        })
        .unwrap_or_else(|| format!("AMD ROCm Device {backend_ordinal}"));

    let pci_bus_id = driver
        .device_get_pci_bus_id
        .and_then(|get_pci| {
            let mut buf = [0 as core::ffi::c_char; 64];
            // SAFETY: `buf` holds 64 writable bytes matching the supplied length.
            let status = unsafe { get_pci(buf.as_mut_ptr(), buf.len() as i32, ordinal) };
            if status == HIP_SUCCESS {
                buf[buf.len() - 1] = 0;
                // SAFETY: `buf` is NUL-terminated above.
                let s = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
                PciBusId::parse(&s)
            } else {
                None
            }
        })
        .or_else(|| {
            let domain =
                query_attribute(context, HipAttribute::PciDomainId, "pci_domain_id").ok()?;
            let bus = query_attribute(context, HipAttribute::PciBusId, "pci_bus_id").ok()?;
            let device =
                query_attribute(context, HipAttribute::PciDeviceId, "pci_device_id").ok()?;
            Some(PciBusId {
                domain: u32::try_from(domain).ok()?,
                bus: u8::try_from(bus).ok()?,
                device: u8::try_from(device).ok()?,
                function: 0,
            })
        });

    let integrated =
        query_attribute(context, HipAttribute::Integrated, "integrated").unwrap_or(0) != 0;
    let kind = if integrated {
        DeviceKind::IntegratedGpu
    } else {
        DeviceKind::DiscreteGpu
    };

    Ok(DeviceInfo {
        backend: "rocm",
        name,
        vendor: DeviceVendor::Amd,
        vendor_id: Some(0x1002),
        device_id: None,
        kind,
        pci_bus_id,
        backend_ordinal,
        driver: Some("HIP".to_owned()),
    })
}

pub(super) fn query_topology(context: &RocmContext) -> Result<themis::GpuTopology> {
    let compute_units = checked_positive(
        query_attribute(
            context,
            HipAttribute::MultiprocessorCount,
            "multiprocessor_count",
        )?,
        "multiprocessor_count",
    )?;
    let warp_width = checked_positive(
        query_attribute(context, HipAttribute::WarpSize, "warp_size")?,
        "warp_size",
    )?;
    let max_threads_per_unit = checked_positive(
        query_attribute(
            context,
            HipAttribute::MaxThreadsPerMultiProcessor,
            "max_threads_per_multiprocessor",
        )?,
        "max_threads_per_multiprocessor",
    )?;
    let registers_per_unit = checked_positive(
        query_attribute(
            context,
            HipAttribute::MaxRegistersPerMultiprocessor,
            "max_registers_per_multiprocessor",
        )?,
        "max_registers_per_multiprocessor",
    )?;
    let shared_mem_per_unit_bytes = usize::try_from(query_attribute(
        context,
        HipAttribute::SharedMemPerMultiprocessor,
        "shared_memory_per_multiprocessor",
    )?)
    .map_err(|_| HephaestusError::DeviceUnavailable {
        message: "ROCm shared memory per multiprocessor exceeds usize".to_string(),
    })?;
    let l2_bytes = usize::try_from(query_attribute(
        context,
        HipAttribute::L2CacheSize,
        "l2_cache_size",
    )?)
    .map_err(|_| HephaestusError::DeviceUnavailable {
        message: "ROCm L2 cache size exceeds usize".to_string(),
    })?;
    let integrated =
        query_attribute(context, HipAttribute::Integrated, "integrated").unwrap_or(0) != 0;
    let memory_tier = if integrated {
        themis::MemoryTier::Dram
    } else {
        themis::MemoryTier::Device
    };
    let (_, total_bytes) = query_memory_info(context)?;

    Ok(themis::GpuTopology::from_provider(
        themis::GpuDeviceProperties {
            compute_units: core::num::NonZeroU32::new(compute_units),
            warp_width: core::num::NonZeroU32::new(warp_width),
            max_threads_per_unit: core::num::NonZeroU32::new(max_threads_per_unit),
            registers_per_unit: core::num::NonZeroU32::new(registers_per_unit),
            shared_mem_per_unit_bytes: core::num::NonZeroUsize::new(shared_mem_per_unit_bytes),
            l2_bytes: core::num::NonZeroUsize::new(l2_bytes),
            memory_tier,
            memory_bytes: core::num::NonZeroU64::new(u64::try_from(total_bytes).map_err(|_| {
                HephaestusError::DeviceUnavailable {
                    message: format!("ROCm total memory {total_bytes} exceeds u64"),
                }
            })?),
        },
    ))
}
