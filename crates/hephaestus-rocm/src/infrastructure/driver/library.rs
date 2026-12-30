//! Platform loader and conservative driver-absence classification for HIP and hipRTC.

use libloading::Library;
use std::path::{Path, PathBuf};

/// A loader failure with the platform diagnostic it wraps.
pub(crate) struct LoaderDiagnostic<'a>(pub(crate) &'a libloading::Error);

impl std::fmt::Display for LoaderDiagnostic<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.0)?;
        match std::error::Error::source(self.0) {
            Some(source) => write!(formatter, ": {source}"),
            None => Ok(()),
        }
    }
}

pub(super) fn open_system(name: &Path) -> Result<Library, libloading::Error> {
    #[cfg(target_os = "windows")]
    {
        if name.components().count() == 1 {
            // SAFETY: bare system DLL names resolve exclusively from System32
            // to prevent working-directory and PATH DLL shadowing.
            unsafe {
                libloading::os::windows::Library::load_with_flags(
                    name,
                    libloading::os::windows::LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
                .map(Into::into)
            }
        } else {
            // SAFETY: explicit full paths come from ROCM_PATH / HIP_PATH scans
            // or caller-supplied test fixtures; DLL_LOAD_DIR lets sibling DLLs
            // such as `amd_comgr*.dll` resolve from the same directory.
            unsafe {
                libloading::os::windows::Library::load_with_flags(
                    name,
                    libloading::os::windows::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
                        | libloading::os::windows::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
                .map(Into::into)
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        // SAFETY: opens a HIP runtime / hipRTC shared object candidate.
        unsafe { Library::new(name) }
    }
}

#[cfg(not(target_os = "windows"))]
fn platform_diagnostic(error: &libloading::Error) -> Option<String> {
    match error {
        libloading::Error::DlOpen { source } => Some(source.to_string()),
        _ => None,
    }
}

/// Return `true` only when `error` proves that the requested candidate itself
/// is absent (never masking a broken dependency, bad permissions, or corrupt image).
pub(super) fn is_absent(name: &str, error: &libloading::Error) -> bool {
    #[cfg(target_os = "windows")]
    {
        if !matches!(error, libloading::Error::LoadLibraryExW { .. }) {
            return false;
        }
        let path = Path::new(name);
        if path.components().count() > 1 {
            return matches!(path.try_exists(), Ok(false));
        }
        system_path(name).is_some_and(|sys| matches!(sys.try_exists(), Ok(false)))
    }
    #[cfg(target_os = "macos")]
    {
        let Some(diagnostic) = platform_diagnostic(error) else {
            return false;
        };
        let prefix = format!("dlopen({name}, ");
        let Some((flags, reason)) = diagnostic
            .strip_prefix(&prefix)
            .and_then(|remaining| remaining.split_once("): "))
        else {
            return false;
        };
        if !flags.strip_prefix("0x").is_some_and(|digits| {
            !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_hexdigit())
        }) {
            return false;
        }
        let Some(mut attempts) = reason.strip_prefix("tried: ") else {
            return false;
        };
        let Some(requested_file) = Path::new(name)
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
        else {
            return false;
        };
        loop {
            let Some((path, outcome)) = attempts
                .strip_prefix('\'')
                .and_then(|entry| entry.split_once("' ("))
            else {
                return false;
            };
            if !path.ends_with(requested_file) {
                return false;
            }
            let Some((reason, remaining)) = outcome.split_once(')') else {
                return false;
            };
            if !matches!(
                reason,
                "no such file" | "not in dyld cache" | "no such file, not in dyld cache"
            ) {
                return false;
            }
            if remaining.is_empty() {
                return true;
            }
            let Some(next) = remaining.strip_prefix(", ") else {
                return false;
            };
            attempts = next;
        }
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        platform_diagnostic(error).is_some_and(|diagnostic| {
            diagnostic
                == format!("{name}: cannot open shared object file: No such file or directory")
        })
    }
}

#[cfg(target_os = "windows")]
fn system_path(name: &str) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
    }
    let mut buffer = [0u16; 260];
    // SAFETY: buffer holds 260 writable WCHARs matching the supplied length.
    let length = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), 260) };
    if length == 0 || length >= 260 {
        return None;
    }
    let directory = std::ffi::OsString::from_wide(&buffer[..length as usize]);
    Some(PathBuf::from(directory).join(name))
}

/// Enumerate candidate paths for the HIP runtime library in preference order.
pub(super) fn hip_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(target_os = "linux")]
    {
        for name in [
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so",
            "libamdhip64.so.5",
        ] {
            out.push(PathBuf::from(name));
        }
        for root in rocm_roots() {
            scan_matching(&root.join("lib"), is_hip_library, &mut out);
        }
    }
    #[cfg(target_os = "windows")]
    {
        for name in ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] {
            out.push(PathBuf::from(name));
        }
        for root in rocm_roots() {
            scan_matching(&root.join("bin"), is_hip_library, &mut out);
        }
    }
    #[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
    {
        out.push(PathBuf::from("libamdhip64.so"));
    }
    out
}

/// Enumerate candidate paths for the hipRTC runtime compiler library.
pub(super) fn hiprtc_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(target_os = "linux")]
    {
        for name in [
            "libhiprtc.so.7",
            "libhiprtc.so.6",
            "libhiprtc.so",
            "libhiprtc.so.5",
        ] {
            out.push(PathBuf::from(name));
        }
        for root in rocm_roots() {
            scan_matching(&root.join("lib"), is_hiprtc_library, &mut out);
        }
    }
    #[cfg(target_os = "windows")]
    {
        for name in ["hiprtc_7.dll", "hiprtc_6.dll", "hiprtc.dll"] {
            out.push(PathBuf::from(name));
        }
        for root in rocm_roots() {
            scan_matching(&root.join("bin"), is_hiprtc_library, &mut out);
        }
    }
    #[cfg(all(not(target_os = "linux"), not(target_os = "windows")))]
    {
        out.push(PathBuf::from("libhiprtc.so"));
    }
    out
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn rocm_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for var in ["HIP_PATH", "ROCM_PATH"] {
        if let Some(val) = std::env::var_os(var) {
            roots.push(PathBuf::from(val));
        }
    }
    #[cfg(target_os = "linux")]
    roots.push(PathBuf::from("/opt/rocm"));
    roots
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn scan_matching(directory: &Path, predicate: fn(&str) -> bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.metadata().is_ok_and(|meta| meta.is_file()) {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && predicate(name)
        {
            found.push(path);
        }
    }
    found.sort_unstable();
    // Prefer newest versioned filenames first when scanning directories.
    found.reverse();
    out.extend(found);
}

#[cfg(target_os = "linux")]
fn is_hip_library(filename: &str) -> bool {
    filename == "libamdhip64.so" || filename.starts_with("libamdhip64.so.")
}

#[cfg(target_os = "windows")]
fn is_hip_library(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("amdhip64") && lower.ends_with(".dll")
}

#[cfg(target_os = "linux")]
fn is_hiprtc_library(filename: &str) -> bool {
    (filename == "libhiprtc.so" || filename.starts_with("libhiprtc.so."))
        && !filename.contains("builtins")
}

#[cfg(target_os = "windows")]
fn is_hiprtc_library(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    lower.starts_with("hiprtc") && !lower.contains("builtins") && lower.ends_with(".dll")
}
