//! Process-lifetime ownership of dynamically loaded hipRTC compiler exports.

use core::ffi::{c_char, c_int, c_void};
#[cfg(test)]
use std::path::Path;
use std::sync::OnceLock;

use hephaestus_core::{HephaestusError, Result};
use libloading::Library;

use super::attributes::HipRtcResult;
use super::library::{LoaderDiagnostic, hiprtc_candidates, is_absent, open_system};

#[derive(Debug)]
pub(super) enum RtcLoadError {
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

impl RtcLoadError {
    pub(super) fn report(&self) -> HephaestusError {
        match self {
            Self::Library {
                name,
                source,
                absent,
            } => {
                let message = format!(
                    "hipRTC compiler library {name}: {}",
                    LoaderDiagnostic(source)
                );
                if *absent {
                    HephaestusError::AdapterUnavailable { message }
                } else {
                    HephaestusError::DispatchFailed { message }
                }
            }
            Self::AllAbsent(tried) => HephaestusError::AdapterUnavailable {
                message: format!(
                    "hipRTC compiler library unavailable; tried [{}]",
                    tried.join(", ")
                ),
            },
            Self::Symbol { name, source } => HephaestusError::DispatchFailed {
                message: format!(
                    "hipRTC required symbol {name}: {}",
                    LoaderDiagnostic(source)
                ),
            },
        }
    }
}

/// Process-owned table of dynamically resolved hipRTC functions.
#[derive(Debug)]
pub(crate) struct HipRtcDriver {
    pub(crate) create_program: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> HipRtcResult,
    pub(crate) compile_program:
        unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> HipRtcResult,
    pub(crate) destroy_program: unsafe extern "C" fn(*mut *mut c_void) -> HipRtcResult,
    pub(crate) get_program_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> HipRtcResult,
    pub(crate) get_program_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> HipRtcResult,
    pub(crate) get_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> HipRtcResult,
    pub(crate) get_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> HipRtcResult,
    pub(crate) get_error_string: unsafe extern "C" fn(HipRtcResult) -> *const c_char,
    // Retains the loaded shared library for at least the process lifetime.
    _library: Library,
}

static HIPRTC_DRIVER: OnceLock<std::result::Result<HipRtcDriver, RtcLoadError>> = OnceLock::new();

impl HipRtcDriver {
    /// Load and cache the process-wide hipRTC runtime compiler library.
    pub(crate) fn get() -> Result<&'static Self> {
        HIPRTC_DRIVER
            .get_or_init(|| {
                let mut tried = Vec::new();
                for candidate in hiprtc_candidates() {
                    let name = candidate.to_string_lossy().into_owned();
                    match open_system(&candidate) {
                        Ok(library) => return Self::from_library(library),
                        Err(source) => {
                            if is_absent(&name, &source) {
                                tried.push(name);
                            } else {
                                return Err(RtcLoadError::Library {
                                    name,
                                    source,
                                    absent: false,
                                });
                            }
                        }
                    }
                }
                Err(RtcLoadError::AllAbsent(tried))
            })
            .as_ref()
            .map_err(RtcLoadError::report)
    }

    #[cfg(test)]
    pub(super) fn load_path(path: &Path) -> std::result::Result<Self, RtcLoadError> {
        let name = path.to_string_lossy().into_owned();
        let library = open_system(path).map_err(|source| RtcLoadError::Library {
            absent: is_absent(&name, &source),
            name,
            source,
        })?;
        Self::from_library(library)
    }

    fn from_library(library: Library) -> std::result::Result<Self, RtcLoadError> {
        // SAFETY: every symbol is resolved from the retained hipRTC library
        // using the exact C ABI signature verified against ROCm 4.x–7.x.
        unsafe {
            Ok(Self {
                create_program: required(
                    &library,
                    b"hiprtcCreateProgram\0",
                    "hiprtcCreateProgram",
                )?,
                compile_program: required(
                    &library,
                    b"hiprtcCompileProgram\0",
                    "hiprtcCompileProgram",
                )?,
                destroy_program: required(
                    &library,
                    b"hiprtcDestroyProgram\0",
                    "hiprtcDestroyProgram",
                )?,
                get_program_log_size: required(
                    &library,
                    b"hiprtcGetProgramLogSize\0",
                    "hiprtcGetProgramLogSize",
                )?,
                get_program_log: required(
                    &library,
                    b"hiprtcGetProgramLog\0",
                    "hiprtcGetProgramLog",
                )?,
                get_code_size: required(&library, b"hiprtcGetCodeSize\0", "hiprtcGetCodeSize")?,
                get_code: required(&library, b"hiprtcGetCode\0", "hiprtcGetCode")?,
                get_error_string: required(
                    &library,
                    b"hiprtcGetErrorString\0",
                    "hiprtcGetErrorString",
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
) -> std::result::Result<T, RtcLoadError> {
    // SAFETY: caller supplies the exact C ABI type matching `export` and retains
    // `library` for at least the lifetime of the returned function pointer.
    let sym = unsafe { library.get::<T>(export) }
        .map_err(|source| RtcLoadError::Symbol { name, source })?;
    Ok(*sym)
}
