//! Dynamic loader failure contracts exercised against the real platform loader.

use std::path::Path;

use super::loader::{HipDriver, LoadError};
use super::rtc::{HipRtcDriver, RtcLoadError};
use hephaestus_core::HephaestusError;

#[test]
fn absent_hip_library_classifies_as_adapter_unavailable() {
    let path = Path::new("atlas-hip-runtime-that-does-not-exist");
    let error = HipDriver::load_path(path).expect_err("missing HIP library cannot load");
    match &error {
        LoadError::Library { absent, .. } => assert!(*absent),
        other => panic!("wrong error variant: {other:?}"),
    }
    assert!(matches!(
        error.report(),
        HephaestusError::AdapterUnavailable { .. }
    ));
}

#[test]
fn present_non_library_classifies_as_device_unavailable() {
    #[cfg(target_os = "windows")]
    let path = Path::new(r"C:\Windows\System32\drivers\etc\hosts");
    #[cfg(not(target_os = "windows"))]
    let path = Path::new("/etc/hosts");
    let error = HipDriver::load_path(path).expect_err("plain file cannot load as HIP library");
    assert!(matches!(
        error.report(),
        HephaestusError::DeviceUnavailable { .. }
    ));
}

#[test]
fn system_library_missing_hip_symbols_preserves_symbol_name() {
    #[cfg(target_os = "windows")]
    let path = Path::new("kernel32.dll");
    #[cfg(target_os = "macos")]
    let path = Path::new("/usr/lib/libSystem.B.dylib");
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let path = Path::new("libc.so.6");
    let error = HipDriver::load_path(path).expect_err("system library does not export HIP");
    match &error {
        LoadError::Symbol { name, .. } => assert_eq!(*name, "hipGetDeviceCount"),
        other => panic!("wrong error variant: {other:?}"),
    }
    assert!(matches!(
        error.report(),
        HephaestusError::DeviceUnavailable { .. }
    ));
}

#[test]
fn absent_hiprtc_library_classifies_as_adapter_unavailable() {
    let path = Path::new("atlas-hiprtc-that-does-not-exist");
    let error = HipRtcDriver::load_path(path).expect_err("missing hipRTC library cannot load");
    match &error {
        RtcLoadError::Library { absent, .. } => assert!(*absent),
        other => panic!("wrong error variant: {other:?}"),
    }
    assert!(matches!(
        error.report(),
        HephaestusError::AdapterUnavailable { .. }
    ));
}

#[test]
fn system_library_missing_hiprtc_symbols_preserves_symbol_name() {
    #[cfg(target_os = "windows")]
    let path = Path::new("kernel32.dll");
    #[cfg(target_os = "macos")]
    let path = Path::new("/usr/lib/libSystem.B.dylib");
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let path = Path::new("libc.so.6");
    let error = HipRtcDriver::load_path(path).expect_err("system library does not export hipRTC");
    match &error {
        RtcLoadError::Symbol { name, .. } => assert_eq!(*name, "hiprtcCreateProgram"),
        other => panic!("wrong error variant: {other:?}"),
    }
    assert!(matches!(
        error.report(),
        HephaestusError::DispatchFailed { .. }
    ));
}
