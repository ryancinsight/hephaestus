//! Process-lifetime ownership of dynamically loaded HIP runtime exports.

use core::ffi::{c_char, c_int, c_uchar, c_uint, c_void};
#[cfg(test)]
use std::path::Path;
use std::sync::OnceLock;

use hephaestus_core::{HephaestusError, Result};
use libloading::Library;

use super::attributes::{HipAttribute, HipError, HipMemcpyKind};
use super::library::{LoaderDiagnostic, hip_candidates, is_absent, open_system};

#[derive(Debug)]
pub(super) enum LoadError {
    Library {
        name: String,
        source: libloading::Error,
        absent: bool,
    },
    AllAbsent(Vec<String>),
    Symbol {
        name: &'static str,
        source: libloading::Error,
    },
}

impl LoadError {
    pub(super) fn report(&self) -> HephaestusError {
        match self {
            Self::Library {
                name,
                source,
                absent,
            } => {
                let message = format!(
                    "ROCm HIP runtime library {name}: {}",
                    LoaderDiagnostic(source)
                );
                if *absent {
                    HephaestusError::AdapterUnavailable { message }
                } else {
                    HephaestusError::DeviceUnavailable { message }
                }
            }
            Self::AllAbsent(tried) => HephaestusError::AdapterUnavailable {
                message: format!(
                    "ROCm HIP runtime library unavailable; tried [{}]",
                    tried.join(", ")
                ),
            },
            Self::Symbol { name, source } => HephaestusError::DeviceUnavailable {
                message: format!(
                    "ROCm HIP runtime required symbol {name}: {}",
                    LoaderDiagnostic(source)
                ),
            },
        }
    }
}

/// Process-owned table of dynamically resolved HIP runtime functions.
#[derive(Debug)]
pub(crate) struct HipDriver {
    pub(crate) get_device_count: unsafe extern "C" fn(*mut c_int) -> HipError,
    pub(crate) get_device: unsafe extern "C" fn(*mut c_int) -> HipError,
    pub(crate) set_device: unsafe extern "C" fn(c_int) -> HipError,
    pub(crate) get_error_string: unsafe extern "C" fn(HipError) -> *const c_char,
    pub(crate) device_get_attribute:
        unsafe extern "C" fn(*mut c_int, HipAttribute, c_int) -> HipError,
    pub(crate) device_get_name: Option<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError>,
    pub(crate) device_get_pci_bus_id:
        Option<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError>,
    pub(crate) mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> HipError,
    pub(crate) malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    pub(crate) free: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub(crate) memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipError,
    pub(crate) memset_d8: unsafe extern "C" fn(*mut c_void, c_uchar, usize) -> HipError,
    pub(crate) memcpy:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, HipMemcpyKind) -> HipError,
    pub(crate) memcpy_d2d: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> HipError,
    pub(crate) device_synchronize: unsafe extern "C" fn() -> HipError,
    pub(crate) module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipError,
    pub(crate) module_unload: unsafe extern "C" fn(*mut c_void) -> HipError,
    pub(crate) module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipError,
    pub(crate) module_launch_kernel: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
    // Retains the loaded shared library for at least the process lifetime so
    // resolved function pointers remain valid.
    _library: Library,
}

static HIP_DRIVER: OnceLock<std::result::Result<HipDriver, LoadError>> = OnceLock::new();

impl HipDriver {
    /// Load and cache the process-wide HIP runtime library.
    pub(crate) fn get() -> Result<&'static Self> {
        HIP_DRIVER
            .get_or_init(|| {
                let mut tried = Vec::new();
                let mut first_error = None;
                for candidate in hip_candidates() {
                    let name = candidate.to_string_lossy().into_owned();
                    match open_system(&candidate) {
                        Ok(library) => return Self::from_library(library),
                        Err(source) => {
                            let absent = is_absent(&name, &source);
                            if absent {
                                tried.push(name);
                            } else {
                                // Keep probing remaining candidates so localized
                                // or musl dlopen ENOENT strings on an earlier
                                // soname do not abort discovery.
                                tried.push(name.clone());
                                if first_error.is_none() {
                                    first_error = Some(LoadError::Library {
                                        name,
                                        source,
                                        absent: false,
                                    });
                                }
                            }
                        }
                    }
                }
                if let Some(error) = first_error {
                    Err(error)
                } else {
                    Err(LoadError::AllAbsent(tried))
                }
            })
            .as_ref()
            .map_err(LoadError::report)
    }

    #[cfg(test)]
    pub(super) fn load_path(path: &Path) -> std::result::Result<Self, LoadError> {
        let name = path.to_string_lossy().into_owned();
        let library = open_system(path).map_err(|source| LoadError::Library {
            absent: is_absent(&name, &source),
            name,
            source,
        })?;
        Self::from_library(library)
    }

    fn from_library(library: Library) -> std::result::Result<Self, LoadError> {
        // SAFETY: every symbol is resolved from the retained HIP runtime library
        // using the exact C ABI signature from HIP headers (verified against
        // ROCm 4.x–7.x bindings). `_library` is stored inside `Self` and never
        // dropped before any copied pointer.
        unsafe {
            Ok(Self {
                get_device_count: required(&library, b"hipGetDeviceCount\0", "hipGetDeviceCount")?,
                get_device: required(&library, b"hipGetDevice\0", "hipGetDevice")?,
                set_device: required(&library, b"hipSetDevice\0", "hipSetDevice")?,
                get_error_string: required(&library, b"hipGetErrorString\0", "hipGetErrorString")?,
                device_get_attribute: required(
                    &library,
                    b"hipDeviceGetAttribute\0",
                    "hipDeviceGetAttribute",
                )?,
                device_get_name: optional(&library, b"hipDeviceGetName\0"),
                device_get_pci_bus_id: optional(&library, b"hipDeviceGetPCIBusId\0"),
                mem_get_info: required(&library, b"hipMemGetInfo\0", "hipMemGetInfo")?,
                malloc: required(&library, b"hipMalloc\0", "hipMalloc")?,
                free: required(&library, b"hipFree\0", "hipFree")?,
                memset: required(&library, b"hipMemset\0", "hipMemset")?,
                memset_d8: required(&library, b"hipMemsetD8\0", "hipMemsetD8")?,
                memcpy: required(&library, b"hipMemcpy\0", "hipMemcpy")?,
                memcpy_d2d: required(&library, b"hipMemcpyDtoD\0", "hipMemcpyDtoD")?,
                device_synchronize: required(
                    &library,
                    b"hipDeviceSynchronize\0",
                    "hipDeviceSynchronize",
                )?,
                module_load_data: required(&library, b"hipModuleLoadData\0", "hipModuleLoadData")?,
                module_unload: required(&library, b"hipModuleUnload\0", "hipModuleUnload")?,
                module_get_function: required(
                    &library,
                    b"hipModuleGetFunction\0",
                    "hipModuleGetFunction",
                )?,
                module_launch_kernel: required(
                    &library,
                    b"hipModuleLaunchKernel\0",
                    "hipModuleLaunchKernel",
                )?,
                _library: library,
            })
        }
    }
}

unsafe fn required<T: Copy>(
    library: &Library,
    export: &'static [u8],
    name: &'static str,
) -> std::result::Result<T, LoadError> {
    // SAFETY: caller supplies the exact C ABI type matching `export` and retains
    // `library` for at least the lifetime of the returned function pointer.
    let sym =
        unsafe { library.get::<T>(export) }.map_err(|source| LoadError::Symbol { name, source })?;
    Ok(*sym)
}

unsafe fn optional<T: Copy>(library: &Library, export: &'static [u8]) -> Option<T> {
    // SAFETY: caller supplies the exact C ABI type matching `export` and retains
    // `library` for at least the lifetime of the returned function pointer.
    unsafe { library.get::<T>(export) }.ok().map(|sym| *sym)
}
