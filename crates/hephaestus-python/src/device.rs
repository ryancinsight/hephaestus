//! Python-visible `Device` class: backend selection, vendor discovery, and lifecycle.

use crate::backend::BackendDevice;
use pyo3::prelude::*;

/// Python wrapper around a compute device.
#[pyclass(name = "Device", from_py_object)]
#[derive(Clone)]
pub struct PyDevice {
    pub(crate) inner: BackendDevice,
}

impl Drop for PyDevice {
    fn drop(&mut self) {
        if let BackendDevice::Wgpu(device) = &self.inner {
            device.clear_transient_pools();
        }
    }
}

#[pymethods]
impl PyDevice {
    /// Create a new device context (`"wgpu"`, `"cuda"`, or `"rocm"`).
    #[new]
    #[pyo3(signature = (backend = None))]
    pub(crate) fn new(backend: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: BackendDevice::try_default(backend)?,
        })
    }

    /// Acquire a device matching a vendor name (and optional kind: `"discrete"`
    /// or `"integrated"`), preferring native CUDA/ROCm before falling back to
    /// WGPU for that vendor (e.g. Intel Arc, Intel iGPU, AMD Vulkan).
    #[staticmethod]
    #[pyo3(signature = (vendor, kind = None))]
    fn with_vendor(vendor: &str, kind: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: BackendDevice::try_with_vendor(vendor, kind)?,
        })
    }

    /// Discover all unique hardware GPUs across CUDA, ROCm, and WGPU without
    /// duplicating physical GPUs exposed through both a native runtime and WGPU.
    #[staticmethod]
    fn discover_all() -> Vec<Self> {
        BackendDevice::discover_all()
            .into_iter()
            .map(|inner| Self { inner })
            .collect()
    }

    /// Get the backend name (`"wgpu"`, `"cuda"`, or `"rocm"`).
    #[getter]
    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }

    /// Get the human-readable device/adapter name.
    #[getter]
    fn name(&self) -> String {
        self.inner.device_info().name
    }

    /// Get the classified hardware vendor name (`"nvidia"`, `"amd"`, `"intel"`, etc.).
    #[getter]
    fn vendor(&self) -> String {
        self.inner.device_info().vendor.to_string()
    }

    /// Get the physical device class (`"discrete-gpu"`, `"integrated-gpu"`, etc.).
    #[getter]
    fn device_kind(&self) -> String {
        self.inner.device_info().kind.to_string()
    }

    /// Get the backend-local device ordinal.
    #[getter]
    fn ordinal(&self) -> usize {
        self.inner.device_info().backend_ordinal
    }
}
