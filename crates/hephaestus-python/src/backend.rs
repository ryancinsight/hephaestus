//! Backend bridging: device/buffer/CSR enums spanning the wgpu, CUDA, and ROCm
//! backends, plus the dispatch macros the operation modules expand to
//! route a Python call to the matching backend kernel.

use eunomia::Complex;
use hephaestus_core::{
    ComputeDevice, DeviceBuffer, DeviceInfo, DeviceKind, DevicePreference, DeviceVendor,
    NativeDeviceClaims,
};
use hephaestus_cuda::{CudaBuffer, CudaDevice};
use hephaestus_rocm::{RocmBuffer, RocmDevice};
use hephaestus_wgpu::{WgpuBuffer, WgpuDevice};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

// Size skew (WgpuDevice ~312 B vs CudaDevice/RocmDevice ~72 B, dominated by
// cached adapter info/limits) is irrelevant here: a BackendDevice is constructed
// once per Python device object and matched per call, never stored in bulk.
#[expect(
    clippy::large_enum_variant,
    reason = "one device per Python object; boxing adds per-dispatch indirection"
)]
#[derive(Clone)]
pub(crate) enum BackendDevice {
    Wgpu(WgpuDevice),
    Cuda(CudaDevice),
    Rocm(RocmDevice),
}

impl BackendDevice {
    pub(crate) fn same_device(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Wgpu(a), Self::Wgpu(b)) => Arc::ptr_eq(a.device(), b.device()),
            (Self::Cuda(a), Self::Cuda(b)) => hephaestus_core::DeviceApi::same_device(a, b),
            (Self::Rocm(a), Self::Rocm(b)) => hephaestus_core::DeviceApi::same_device(a, b),
            _ => false,
        }
    }

    pub(crate) fn try_default(backend: Option<&str>) -> PyResult<Self> {
        match backend.unwrap_or("wgpu").to_ascii_lowercase().as_str() {
            "wgpu" => WgpuDevice::try_default("hephaestus-py-device")
                .map(Self::Wgpu)
                .map_err(|e| PyRuntimeError::new_err(e.to_string())),
            "cuda" => CudaDevice::try_default()
                .map(Self::Cuda)
                .map_err(|e| PyRuntimeError::new_err(e.to_string())),
            "rocm" => RocmDevice::try_default()
                .map(Self::Rocm)
                .map_err(|e| PyRuntimeError::new_err(e.to_string())),
            other => Err(PyValueError::new_err(format!(
                "unsupported backend {other:?}; expected 'wgpu', 'cuda', or 'rocm'"
            ))),
        }
    }

    pub(crate) fn try_with_vendor(vendor: &str, kind: Option<&str>) -> PyResult<Self> {
        use hephaestus_core::ComputeDeviceAcquisition;
        let vendor = parse_vendor(vendor)?;
        let kind = kind.map(parse_kind).transpose()?;
        let limits = WgpuDevice::downlevel_device_limits();
        let permissive = permissive_limits();

        match (vendor, kind) {
            (
                DeviceVendor::Nvidia,
                None | Some(DeviceKind::DiscreteGpu | DeviceKind::IntegratedGpu),
            ) => {
                if let Ok(devices) = CudaDevice::try_acquire_devices(
                    "hephaestus-py-device",
                    usize::MAX,
                    DevicePreference::HighPerformance,
                    &[],
                    permissive,
                ) && let Some(device) = devices
                    .into_iter()
                    .find(|d| kind.is_none() || kind == Some(ComputeDevice::device_info(d).kind))
                {
                    return Ok(Self::Cuda(device));
                }
            }
            (
                DeviceVendor::Amd,
                None | Some(DeviceKind::DiscreteGpu | DeviceKind::IntegratedGpu),
            ) => {
                if let Ok(devices) = RocmDevice::try_acquire_devices(
                    "hephaestus-py-device",
                    usize::MAX,
                    DevicePreference::HighPerformance,
                    &[],
                    permissive,
                ) && let Some(device) = devices
                    .into_iter()
                    .find(|d| kind.is_none() || kind == Some(ComputeDevice::device_info(d).kind))
                {
                    return Ok(Self::Rocm(device));
                }
            }
            _ => {}
        }

        let wgpu_result = match kind {
            Some(kind) => WgpuDevice::try_with_vendor_and_kind(
                "hephaestus-py-device",
                vendor,
                kind,
                &[],
                limits,
            ),
            None => WgpuDevice::try_with_vendor(
                "hephaestus-py-device",
                vendor,
                DevicePreference::HighPerformance,
                &[],
                limits,
            ),
        };
        wgpu_result
            .map(Self::Wgpu)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub(crate) fn discover_all() -> Vec<Self> {
        use hephaestus_core::ComputeDeviceAcquisition;
        let mut devices = Vec::new();
        let mut claims = NativeDeviceClaims::default();
        let permissive = permissive_limits();

        if let Ok(cuda_devices) = CudaDevice::try_acquire_devices(
            "hephaestus-py",
            usize::MAX,
            DevicePreference::HighPerformance,
            &[],
            permissive,
        ) {
            for dev in cuda_devices {
                claims.record(&ComputeDevice::device_info(&dev));
                devices.push(Self::Cuda(dev));
            }
        }

        if let Ok(rocm_devices) = RocmDevice::try_acquire_devices(
            "hephaestus-py",
            usize::MAX,
            DevicePreference::HighPerformance,
            &[],
            permissive,
        ) {
            for dev in rocm_devices {
                claims.record(&ComputeDevice::device_info(&dev));
                devices.push(Self::Rocm(dev));
            }
        }

        let cfg =
            hephaestus_core::SystemDiscoveryConfig::gpus_only().with_label_prefix("hephaestus-py");
        let (wgpu_devices, _, _) =
            WgpuDevice::try_enumerate_system_devices(&cfg, Some(&mut claims));
        for dev in wgpu_devices {
            devices.push(Self::Wgpu(dev));
        }

        devices
    }

    pub(crate) fn backend_name(&self) -> &'static str {
        match self {
            Self::Wgpu(device) => device.backend_name(),
            Self::Cuda(device) => device.backend_name(),
            Self::Rocm(device) => device.backend_name(),
        }
    }

    pub(crate) fn device_info(&self) -> DeviceInfo {
        match self {
            Self::Wgpu(device) => ComputeDevice::device_info(device),
            Self::Cuda(device) => ComputeDevice::device_info(device),
            Self::Rocm(device) => ComputeDevice::device_info(device),
        }
    }

    pub(crate) fn alloc_zeroed(&self, len: usize) -> hephaestus_core::Result<BackendBuffer> {
        match self {
            Self::Wgpu(device) => device.alloc_zeroed::<f32>(len).map(BackendBuffer::Wgpu),
            Self::Cuda(device) => device
                .alloc_zeroed::<f32>(len)
                .map(|buffer| BackendBuffer::Cuda(Arc::new(buffer))),
            Self::Rocm(device) => device
                .alloc_zeroed::<f32>(len)
                .map(|buffer| BackendBuffer::Rocm(Arc::new(buffer))),
        }
    }

    pub(crate) fn upload(&self, data: &[f32]) -> hephaestus_core::Result<BackendBuffer> {
        match self {
            Self::Wgpu(device) => device.upload(data).map(BackendBuffer::Wgpu),
            Self::Cuda(device) => device
                .upload(data)
                .map(|buffer| BackendBuffer::Cuda(Arc::new(buffer))),
            Self::Rocm(device) => device
                .upload(data)
                .map(|buffer| BackendBuffer::Rocm(Arc::new(buffer))),
        }
    }

    /// Download a buffer into newly allocated host storage via each
    /// backend's `download_owned` (no zero-fill of memory the transfer
    /// fully overwrites).
    pub(crate) fn download(&self, buffer: &BackendBuffer) -> hephaestus_core::Result<Vec<f32>> {
        match (self, buffer) {
            (Self::Wgpu(device), BackendBuffer::Wgpu(buffer)) => device.download_owned(buffer),
            (Self::Cuda(device), BackendBuffer::Cuda(buffer)) => device.download_owned(buffer),
            (Self::Rocm(device), BackendBuffer::Rocm(buffer)) => device.download_owned(buffer),
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array buffer belongs to a different backend".to_string(),
            }),
        }
    }

    /// Complex counterpart of [`download`](Self::download).
    pub(crate) fn download_complex(
        &self,
        buffer: &BackendComplexBuffer,
    ) -> hephaestus_core::Result<Vec<Complex<f32>>> {
        match (self, buffer) {
            (Self::Wgpu(device), BackendComplexBuffer::Wgpu(buffer)) => {
                device.download_owned(buffer)
            }
            (Self::Cuda(device), BackendComplexBuffer::Cuda(buffer)) => {
                device.download_owned(buffer)
            }
            (Self::Rocm(device), BackendComplexBuffer::Rocm(buffer)) => {
                device.download_owned(buffer)
            }
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array buffer belongs to a different backend".to_string(),
            }),
        }
    }
}

const fn permissive_limits() -> hephaestus_core::DeviceLimits {
    hephaestus_core::DeviceLimits {
        max_buffer_size: 0,
        max_compute_workgroup_size_x: 0,
        max_compute_workgroup_size_y: 0,
        max_compute_workgroup_size_z: 0,
        max_compute_invocations_per_workgroup: 0,
        max_compute_workgroup_storage_size: 0,
        max_storage_buffers_per_shader_stage: None,
        max_buffers_and_acceleration_structures_per_shader_stage: None,
        max_storage_buffer_binding_size: None,
        max_uniform_buffer_binding_size: None,
        max_immediate_size: 0,
    }
}

fn parse_vendor(name: &str) -> PyResult<DeviceVendor> {
    match name.to_ascii_lowercase().as_str() {
        "nvidia" => Ok(DeviceVendor::Nvidia),
        "amd" => Ok(DeviceVendor::Amd),
        "intel" => Ok(DeviceVendor::Intel),
        "apple" => Ok(DeviceVendor::Apple),
        "arm" => Ok(DeviceVendor::Arm),
        "qualcomm" => Ok(DeviceVendor::Qualcomm),
        "microsoft" => Ok(DeviceVendor::Microsoft),
        "google" => Ok(DeviceVendor::Google),
        "amazon" | "aws" => Ok(DeviceVendor::Amazon),
        "huawei" => Ok(DeviceVendor::Huawei),
        "broadcom" => Ok(DeviceVendor::Broadcom),
        "tenstorrent" => Ok(DeviceVendor::Tenstorrent),
        "groq" => Ok(DeviceVendor::Groq),
        "cerebras" => Ok(DeviceVendor::Cerebras),
        "sambanova" => Ok(DeviceVendor::SambaNova),
        "mediatek" => Ok(DeviceVendor::MediaTek),
        "samsung" => Ok(DeviceVendor::Samsung),
        "xilinx" => Ok(DeviceVendor::Xilinx),
        "imagination" => Ok(DeviceVendor::Imagination),
        other => Err(PyValueError::new_err(format!(
            "unsupported vendor {other:?}"
        ))),
    }
}

fn parse_kind(name: &str) -> PyResult<DeviceKind> {
    match name.to_ascii_lowercase().as_str() {
        "discrete" | "discrete-gpu" | "dgpu" => Ok(DeviceKind::DiscreteGpu),
        "integrated" | "integrated-gpu" | "igpu" => Ok(DeviceKind::IntegratedGpu),
        "virtual" | "virtual-gpu" => Ok(DeviceKind::VirtualGpu),
        "software" | "software-gpu" => Ok(DeviceKind::SoftwareGpu),
        "npu" => Ok(DeviceKind::Npu),
        "tpu" => Ok(DeviceKind::Tpu),
        "fpga" => Ok(DeviceKind::Fpga),
        "dsp" => Ok(DeviceKind::Dsp),
        "asic" => Ok(DeviceKind::Asic),
        other => Err(PyValueError::new_err(format!(
            "unsupported device kind {other:?}"
        ))),
    }
}

#[derive(Clone)]
pub(crate) enum BackendBuffer {
    Wgpu(WgpuBuffer<f32>),
    Cuda(Arc<CudaBuffer<f32>>),
    Rocm(Arc<RocmBuffer<f32>>),
}

impl BackendBuffer {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Wgpu(buffer) => buffer.len(),
            Self::Cuda(buffer) => buffer.len(),
            Self::Rocm(buffer) => buffer.len(),
        }
    }
}

pub(crate) enum BackendComplexBuffer {
    Wgpu(WgpuBuffer<Complex<f32>>),
    Cuda(CudaBuffer<Complex<f32>>),
    Rocm(RocmBuffer<Complex<f32>>),
}

#[derive(Clone)]
pub(crate) enum BackendCsrMatrix {
    Wgpu(hephaestus_wgpu::GpuCsrMatrix<f32>),
    Cuda(Arc<hephaestus_cuda::GpuCsrMatrix<f32>>),
    Rocm(Arc<hephaestus_rocm::GpuCsrMatrix<f32>>),
}

impl BackendCsrMatrix {
    pub(crate) fn shape(&self) -> (usize, usize) {
        match self {
            Self::Wgpu(matrix) => matrix.shape(),
            Self::Cuda(matrix) => matrix.shape(),
            Self::Rocm(matrix) => matrix.shape(),
        }
    }

    pub(crate) fn nnz(&self) -> usize {
        match self {
            Self::Wgpu(matrix) => matrix.nnz(),
            Self::Cuda(matrix) => matrix.nnz(),
            Self::Rocm(matrix) => matrix.nnz(),
        }
    }
}

macro_rules! backend_unary {
    ($device:expr, $buffer:expr, $op:ident) => {
        match ($device, $buffer) {
            (
                $crate::backend::BackendDevice::Wgpu(device),
                $crate::backend::BackendBuffer::Wgpu(buffer),
            ) => hephaestus_wgpu::unary_elementwise::<hephaestus_wgpu::$op, f32>(device, buffer)
                .map($crate::backend::BackendBuffer::Wgpu),
            (
                $crate::backend::BackendDevice::Cuda(device),
                $crate::backend::BackendBuffer::Cuda(buffer),
            ) => hephaestus_cuda::unary_elementwise::<hephaestus_cuda::$op, f32>(device, buffer)
                .map(|buffer| $crate::backend::BackendBuffer::Cuda(std::sync::Arc::new(buffer))),
            (
                $crate::backend::BackendDevice::Rocm(device),
                $crate::backend::BackendBuffer::Rocm(buffer),
            ) => hephaestus_rocm::unary_elementwise::<hephaestus_rocm::$op, f32>(device, buffer)
                .map(|buffer| $crate::backend::BackendBuffer::Rocm(std::sync::Arc::new(buffer))),
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array operands belong to different backends".to_string(),
            }),
        }
    };
}

macro_rules! backend_binary {
    ($device:expr, $lhs:expr, $rhs:expr, $op:ident) => {
        match ($device, $lhs, $rhs) {
            (
                $crate::backend::BackendDevice::Wgpu(device),
                $crate::backend::BackendBuffer::Wgpu(lhs),
                $crate::backend::BackendBuffer::Wgpu(rhs),
            ) => hephaestus_wgpu::binary_elementwise::<hephaestus_wgpu::$op, f32>(device, lhs, rhs)
                .map($crate::backend::BackendBuffer::Wgpu),
            (
                $crate::backend::BackendDevice::Cuda(device),
                $crate::backend::BackendBuffer::Cuda(lhs),
                $crate::backend::BackendBuffer::Cuda(rhs),
            ) => hephaestus_cuda::binary_elementwise::<hephaestus_cuda::$op, f32>(device, lhs, rhs)
                .map(|buffer| $crate::backend::BackendBuffer::Cuda(std::sync::Arc::new(buffer))),
            (
                $crate::backend::BackendDevice::Rocm(device),
                $crate::backend::BackendBuffer::Rocm(lhs),
                $crate::backend::BackendBuffer::Rocm(rhs),
            ) => hephaestus_rocm::binary_elementwise::<hephaestus_rocm::$op, f32>(device, lhs, rhs)
                .map(|buffer| $crate::backend::BackendBuffer::Rocm(std::sync::Arc::new(buffer))),
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array operands belong to different backends".to_string(),
            }),
        }
    };
}

macro_rules! backend_scalar {
    ($device:expr, $buffer:expr, $scalar:expr, $op:ident) => {
        match ($device, $buffer) {
            (
                $crate::backend::BackendDevice::Wgpu(device),
                $crate::backend::BackendBuffer::Wgpu(buffer),
            ) => hephaestus_wgpu::scalar_elementwise::<hephaestus_wgpu::$op, f32>(
                device, buffer, $scalar,
            )
            .map($crate::backend::BackendBuffer::Wgpu),
            (
                $crate::backend::BackendDevice::Cuda(device),
                $crate::backend::BackendBuffer::Cuda(buffer),
            ) => hephaestus_cuda::scalar_elementwise::<hephaestus_cuda::$op, f32>(
                device, buffer, $scalar,
            )
            .map(|buffer| $crate::backend::BackendBuffer::Cuda(std::sync::Arc::new(buffer))),
            (
                $crate::backend::BackendDevice::Rocm(device),
                $crate::backend::BackendBuffer::Rocm(buffer),
            ) => hephaestus_rocm::scalar_elementwise::<hephaestus_rocm::$op, f32>(
                device, buffer, $scalar,
            )
            .map(|buffer| $crate::backend::BackendBuffer::Rocm(std::sync::Arc::new(buffer))),
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array buffer belongs to a different backend".to_string(),
            }),
        }
    };
}

macro_rules! backend_reduction {
    ($device:expr, $buffer:expr, $op:ident) => {
        match ($device, $buffer) {
            (
                $crate::backend::BackendDevice::Wgpu(device),
                $crate::backend::BackendBuffer::Wgpu(buffer),
            ) => hephaestus_wgpu::reduction::<hephaestus_wgpu::$op, f32>(device, buffer)
                .map($crate::backend::BackendBuffer::Wgpu),
            (
                $crate::backend::BackendDevice::Cuda(device),
                $crate::backend::BackendBuffer::Cuda(buffer),
            ) => hephaestus_cuda::reduction::<hephaestus_cuda::$op, f32>(device, buffer)
                .map(|buffer| $crate::backend::BackendBuffer::Cuda(std::sync::Arc::new(buffer))),
            (
                $crate::backend::BackendDevice::Rocm(device),
                $crate::backend::BackendBuffer::Rocm(buffer),
            ) => hephaestus_rocm::reduction::<hephaestus_rocm::$op, f32>(device, buffer)
                .map(|buffer| $crate::backend::BackendBuffer::Rocm(std::sync::Arc::new(buffer))),
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array buffer belongs to a different backend".to_string(),
            }),
        }
    };
}

macro_rules! backend_norm {
    ($device:expr, $buffer:expr, $layout:expr, $fn_name:ident) => {
        match ($device, $buffer) {
            (
                $crate::backend::BackendDevice::Wgpu(device),
                $crate::backend::BackendBuffer::Wgpu(buffer),
            ) => hephaestus_wgpu::$fn_name(
                device,
                hephaestus_wgpu::StridedOperand {
                    buffer,
                    layout: &$layout,
                },
            )
            .map($crate::backend::BackendBuffer::Wgpu),
            (
                $crate::backend::BackendDevice::Cuda(device),
                $crate::backend::BackendBuffer::Cuda(buffer),
            ) => hephaestus_cuda::$fn_name(
                device,
                hephaestus_cuda::StridedOperand {
                    buffer,
                    layout: &$layout,
                },
            )
            .map(|buffer| $crate::backend::BackendBuffer::Cuda(std::sync::Arc::new(buffer))),
            (
                $crate::backend::BackendDevice::Rocm(device),
                $crate::backend::BackendBuffer::Rocm(buffer),
            ) => hephaestus_rocm::$fn_name(
                device,
                hephaestus_rocm::StridedOperand {
                    buffer,
                    layout: &$layout,
                },
            )
            .map(|buffer| $crate::backend::BackendBuffer::Rocm(std::sync::Arc::new(buffer))),
            _ => Err(hephaestus_core::HephaestusError::DispatchFailed {
                message: "array buffer belongs to a different backend".to_string(),
            }),
        }
    };
}

pub(crate) use backend_binary;
pub(crate) use backend_norm;
pub(crate) use backend_reduction;
pub(crate) use backend_scalar;
pub(crate) use backend_unary;

/// Clone a CUDA buffer on-device without host staging.
pub(crate) fn clone_cuda_buffer(
    device: &CudaDevice,
    buffer: &CudaBuffer<f32>,
) -> hephaestus_core::Result<BackendBuffer> {
    let clone = device.alloc_uninitialized::<f32>(buffer.len())?;
    device.copy_buffer(buffer, &clone)?;
    Ok(BackendBuffer::Cuda(Arc::new(clone)))
}

/// Clone a ROCm buffer on-device without host staging.
pub(crate) fn clone_rocm_buffer(
    device: &RocmDevice,
    buffer: &RocmBuffer<f32>,
) -> hephaestus_core::Result<BackendBuffer> {
    let clone = device.alloc_uninitialized::<f32>(buffer.len())?;
    device.copy_buffer(buffer, &clone)?;
    Ok(BackendBuffer::Rocm(Arc::new(clone)))
}
