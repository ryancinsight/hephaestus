#![cfg_attr(
    test,
    expect(
        clippy::unwrap_used,
        reason = "ratchet HEPH-UNWRAP-1: pre-existing test-only debt"
    )
)]

//! ROCm implementation of the backend-neutral authored-kernel streams.

use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::Arc;

use eunomia::Pod;
use hephaestus_core::{
    Binding, CommandStream, DispatchGrid, GroupedBinding, GroupedCommandStream,
    GroupedKernelDevice, GroupedKernelSequence, GroupedKernelSource, HephaestusError, HipC,
    KernelDevice, KernelSource, Result, validate_bindings, validate_grouped_bindings,
};

use crate::RocmDevice;
use crate::application::pipeline::{LaunchConfig, PipelineKey, cached_kernel, launch_kernel};
use crate::infrastructure::{DevicePtr, RocmBuffer};

/// Prepared ROCm kernel for an authored source type `K`.
pub struct RocmPrepared<K> {
    kernel: Arc<crate::application::pipeline::RocmKernel>,
    source_hash: u64,
    label: &'static str,
    marker: PhantomData<K>,
}

/// Prepared grouped ROCm kernel for an authored source type `K`.
pub struct RocmGroupedPrepared<K> {
    kernel: Arc<crate::application::pipeline::RocmKernel>,
    source_hash: u64,
    label: &'static str,
    marker: PhantomData<K>,
}

impl<K> core::fmt::Debug for RocmPrepared<K> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RocmPrepared")
            .field("source_hash", &self.source_hash)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<K> Clone for RocmPrepared<K> {
    fn clone(&self) -> Self {
        Self {
            kernel: self.kernel.clone(),
            source_hash: self.source_hash,
            label: self.label,
            marker: PhantomData,
        }
    }
}

impl<K> core::fmt::Debug for RocmGroupedPrepared<K> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RocmGroupedPrepared")
            .field("source_hash", &self.source_hash)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<K> Clone for RocmGroupedPrepared<K> {
    fn clone(&self) -> Self {
        Self {
            kernel: self.kernel.clone(),
            source_hash: self.source_hash,
            label: self.label,
            marker: PhantomData,
        }
    }
}

/// ROCm command stream for authored-kernel dispatch, copies, and fills.
///
/// HIP launches and driver operations use the device's default stream. HIP
/// preserves ordering for operations issued to that stream; completion is
/// observed through [`ComputeDevice::synchronize`](hephaestus_core::ComputeDevice::synchronize).
pub struct RocmCommandStream<'d> {
    device: &'d RocmDevice,
    launch_scratch: RocmLaunchScratch,
}

/// Active grouped ROCm sequence encoded as ordered HIP launches.
pub struct RocmGroupedSequence<'s> {
    device: &'s RocmDevice,
    launch_scratch: &'s mut RocmLaunchScratch,
}

#[derive(Default)]
struct RocmLaunchScratch {
    device_ptrs: Vec<DevicePtr>,
    args: Vec<*mut core::ffi::c_void>,
}

impl RocmLaunchScratch {
    fn prepare<P, I>(&mut self, handles: I, params: &mut P) -> &mut [*mut core::ffi::c_void]
    where
        I: IntoIterator<Item = DevicePtr>,
    {
        self.device_ptrs.clear();
        self.device_ptrs.extend(handles);
        self.args.clear();
        self.args.reserve(self.device_ptrs.len() + 1);
        self.args.extend(
            self.device_ptrs
                .iter_mut()
                .map(|ptr| ptr as *mut DevicePtr as *mut core::ffi::c_void),
        );
        self.args.push((params as *mut P).cast());
        &mut self.args
    }
}

impl KernelDevice for RocmDevice {
    type Dialect = HipC;
    type BindingHandle<'a> = DevicePtr;
    type Prepared<K: KernelSource<HipC>> = RocmPrepared<K>;
    type Stream<'d> = RocmCommandStream<'d>;

    #[inline]
    fn binding_handle<T: Pod>(buffer: &Self::Buffer<T>) -> Self::BindingHandle<'_> {
        buffer.raw()
    }

    fn prepare<K: KernelSource<HipC>>(&self, kernel: &K) -> Result<Self::Prepared<K>> {
        let source = kernel.source().into_owned();
        let source_hash = source_hash(K::LABEL, K::ENTRY, &source);
        let compiled = cached_kernel(self, PipelineKey::Stream(source_hash), K::ENTRY, || source)?;
        Ok(RocmPrepared {
            kernel: compiled,
            source_hash,
            label: K::LABEL,
            marker: PhantomData,
        })
    }

    fn stream(&self) -> Result<Self::Stream<'_>> {
        self.bind()?;
        Ok(RocmCommandStream {
            device: self,
            launch_scratch: RocmLaunchScratch::default(),
        })
    }
}

impl GroupedKernelDevice for RocmDevice {
    type GroupedPrepared<K: GroupedKernelSource<HipC>> = RocmGroupedPrepared<K>;
    type GroupedStream<'d> = RocmCommandStream<'d>;

    fn prepare_grouped<K: GroupedKernelSource<HipC>>(
        &self,
        kernel: &K,
    ) -> Result<Self::GroupedPrepared<K>> {
        let source = kernel.source().into_owned();
        let source_hash = source_hash(K::LABEL, K::ENTRY, &source);
        let compiled = cached_kernel(
            self,
            PipelineKey::GroupedStream(source_hash),
            K::ENTRY,
            || source,
        )?;
        Ok(RocmGroupedPrepared {
            kernel: compiled,
            source_hash,
            label: K::LABEL,
            marker: PhantomData,
        })
    }

    fn grouped_stream(&self) -> Result<Self::GroupedStream<'_>> {
        self.stream()
    }
}

impl<'d> CommandStream<'d, RocmDevice> for RocmCommandStream<'d> {
    fn encode<K: KernelSource<HipC>>(
        &mut self,
        prepared: &RocmPrepared<K>,
        bindings: &[Binding<'_, RocmDevice>],
        params: &K::Params,
        grid: DispatchGrid,
    ) -> Result<()> {
        validate_bindings::<RocmDevice>(K::LABEL, K::BINDINGS, bindings)?;
        if grid.x == 0 || grid.y == 0 || grid.z == 0 {
            return Ok(());
        }

        launch_bindings(
            self.device,
            &mut self.launch_scratch,
            &prepared.kernel,
            LaunchConfig {
                grid: (grid.x, grid.y, grid.z),
                block: (K::WORKGROUP[0], K::WORKGROUP[1], K::WORKGROUP[2]),
                shared_bytes: K::SHARED_BYTES,
            },
            bindings.iter().map(|binding| binding.handle),
            params,
        )
    }

    fn copy<T: Pod>(&mut self, src: &RocmBuffer<T>, dst: &RocmBuffer<T>) -> Result<()> {
        use hephaestus_core::DeviceBuffer;
        if !src.belongs_to(self.device) || !dst.belongs_to(self.device) {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm buffer belongs to a different device context".to_owned(),
            });
        }
        if src.len() != dst.len() {
            return Err(HephaestusError::LengthMismatch {
                host_len: src.len(),
                device_len: dst.len(),
            });
        }
        copy_device(self.device, src.raw(), dst.raw(), byte_len::<T>(src.len())?)
    }

    fn copy_prefix<T: Pod>(
        &mut self,
        src: &RocmBuffer<T>,
        dst: &RocmBuffer<T>,
        elements: usize,
    ) -> Result<()> {
        use hephaestus_core::DeviceBuffer;
        if !src.belongs_to(self.device) || !dst.belongs_to(self.device) {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm buffer belongs to a different device context".to_owned(),
            });
        }
        if elements > src.len() || elements > dst.len() {
            return Err(HephaestusError::LengthMismatch {
                host_len: elements,
                device_len: src.len().min(dst.len()),
            });
        }
        copy_device(self.device, src.raw(), dst.raw(), byte_len::<T>(elements)?)
    }

    fn fill_zero<T: Pod>(&mut self, dst: &RocmBuffer<T>) -> Result<()> {
        use hephaestus_core::DeviceBuffer;
        if !dst.belongs_to(self.device) {
            return Err(HephaestusError::DispatchFailed {
                message: "ROCm buffer belongs to a different device context".to_owned(),
            });
        }
        fill_device(self.device, dst.raw(), byte_len::<T>(dst.len())?)
    }

    fn submit(self) -> Result<()> {
        Ok(())
    }
}

impl<'d> GroupedCommandStream<'d, RocmDevice> for RocmCommandStream<'d> {
    type Sequence<'s> = RocmGroupedSequence<'s>;

    fn encode_grouped<K: GroupedKernelSource<HipC>>(
        &mut self,
        prepared: &RocmGroupedPrepared<K>,
        bindings: &[GroupedBinding<'_, RocmDevice>],
        params: &K::Params,
        grid: DispatchGrid,
    ) -> Result<()> {
        validate_grouped_bindings::<RocmDevice>(K::LABEL, K::BINDINGS, bindings)?;
        if grid.x == 0 || grid.y == 0 || grid.z == 0 {
            return Ok(());
        }

        launch_bindings(
            self.device,
            &mut self.launch_scratch,
            &prepared.kernel,
            LaunchConfig {
                grid: (grid.x, grid.y, grid.z),
                block: (K::WORKGROUP[0], K::WORKGROUP[1], K::WORKGROUP[2]),
                shared_bytes: K::SHARED_BYTES,
            },
            bindings.iter().map(|binding| binding.handle),
            params,
        )
    }

    fn encode_grouped_sequence<F>(&mut self, _label: &str, encode: F) -> Result<()>
    where
        F: FnOnce(&mut Self::Sequence<'_>) -> Result<()>,
    {
        let mut sequence = RocmGroupedSequence {
            device: self.device,
            launch_scratch: &mut self.launch_scratch,
        };
        encode(&mut sequence)
    }

    fn submit_grouped(self) -> Result<()> {
        CommandStream::submit(self)
    }
}

impl<'s> GroupedKernelSequence<'s, RocmDevice> for RocmGroupedSequence<'s> {
    fn encode_grouped<K: GroupedKernelSource<HipC>>(
        &mut self,
        prepared: &RocmGroupedPrepared<K>,
        bindings: &[GroupedBinding<'_, RocmDevice>],
        params: &K::Params,
        grid: DispatchGrid,
    ) -> Result<()> {
        validate_grouped_bindings::<RocmDevice>(K::LABEL, K::BINDINGS, bindings)?;
        if grid.x == 0 || grid.y == 0 || grid.z == 0 {
            return Ok(());
        }

        launch_bindings(
            self.device,
            self.launch_scratch,
            &prepared.kernel,
            LaunchConfig {
                grid: (grid.x, grid.y, grid.z),
                block: (K::WORKGROUP[0], K::WORKGROUP[1], K::WORKGROUP[2]),
                shared_bytes: K::SHARED_BYTES,
            },
            bindings.iter().map(|binding| binding.handle),
            params,
        )
    }
}

fn launch_bindings<P, I>(
    device: &RocmDevice,
    launch_scratch: &mut RocmLaunchScratch,
    kernel: &crate::application::pipeline::RocmKernel,
    config: LaunchConfig,
    bindings: I,
    params: &P,
) -> Result<()>
where
    P: Pod,
    I: IntoIterator<Item = DevicePtr>,
{
    let mut params_value = *params;
    let args = launch_scratch.prepare(bindings, &mut params_value);
    launch_kernel(device, kernel, config, args)
}

fn copy_device(device: &RocmDevice, src: DevicePtr, dst: DevicePtr, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    device.bind()?;
    #[cfg(feature = "rocm")]
    {
        let driver = device.context.driver();
        // SAFETY: both pointers are typed allocations owned by this device,
        // and `bytes` was derived from validated buffer lengths.
        let status = unsafe { (driver.memcpy_d2d)(dst, src, bytes) };
        if status == crate::infrastructure::driver::HIP_SUCCESS {
            Ok(())
        } else {
            Err(HephaestusError::TransferFailed {
                message: crate::infrastructure::device::status_message(
                    driver,
                    status,
                    "command stream hipMemcpyDtoD",
                ),
            })
        }
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = (src, dst);
        Err(HephaestusError::AdapterUnavailable {
            message: "ROCm backend unavailable: enable the `rocm` feature with ROCm installed"
                .to_string(),
        })
    }
}

fn fill_device(device: &RocmDevice, dst: DevicePtr, bytes: usize) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    device.bind()?;
    #[cfg(feature = "rocm")]
    {
        let driver = device.context.driver();
        // SAFETY: `dst` is a typed allocation owned by this device, and
        // `bytes` is its validated allocation size.
        let status = unsafe { (driver.memset_d8)(dst, 0, bytes) };
        if status == crate::infrastructure::driver::HIP_SUCCESS {
            Ok(())
        } else {
            Err(HephaestusError::TransferFailed {
                message: crate::infrastructure::device::status_message(
                    driver,
                    status,
                    "command stream hipMemsetD8",
                ),
            })
        }
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = dst;
        Err(HephaestusError::AdapterUnavailable {
            message: "ROCm backend unavailable: enable the `rocm` feature with ROCm installed"
                .to_string(),
        })
    }
}

fn source_hash(label: &str, entry: &str, source: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    label.hash(&mut hasher);
    entry.hash(&mut hasher);
    source.hash(&mut hasher);
    hasher.finish()
}

fn byte_len<T>(len: usize) -> Result<usize> {
    len.checked_mul(core::mem::size_of::<T>())
        .ok_or_else(|| HephaestusError::AllocationFailed {
            message: format!(
                "byte count overflow for {len} elements of size {}",
                core::mem::size_of::<T>()
            ),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_scratch_reuses_capacity_for_steady_state_encodes() {
        let mut scratch = RocmLaunchScratch::default();
        let mut params = 7_u32;

        assert_eq!(
            scratch
                .prepare([1_u64 as DevicePtr, 2_u64 as DevicePtr], &mut params)
                .len(),
            3
        );
        scratch.prepare(
            [
                1_u64 as DevicePtr,
                2_u64 as DevicePtr,
                3_u64 as DevicePtr,
                4_u64 as DevicePtr,
            ],
            &mut params,
        );
        let pointer_capacity = scratch.device_ptrs.capacity();
        let argument_capacity = scratch.args.capacity();

        assert_eq!(
            scratch
                .prepare([1_u64 as DevicePtr, 2_u64 as DevicePtr], &mut params)
                .len(),
            3
        );
        assert_eq!(scratch.device_ptrs.capacity(), pointer_capacity);
        assert_eq!(scratch.args.capacity(), argument_capacity);
    }

    #[test]
    fn byte_len_reports_checked_element_sizes() {
        assert_eq!(byte_len::<u32>(3).unwrap(), 12);
        assert!(byte_len::<u64>(usize::MAX).is_err());
    }
}
