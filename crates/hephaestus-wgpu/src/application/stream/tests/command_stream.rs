use super::*;
use hephaestus_core::{
    Binding, CommandStream, DispatchGrid, GroupedCommandStream, GroupedKernelDevice,
    HephaestusError, KernelDevice, KernelSource,
};
use std::marker::PhantomData;
use std::time::Duration;

struct CounterStep;

impl KernelInterface for CounterStep {
    type Params = u32;
    const LABEL: &'static str = "hephaestus-wgpu-counter-step";
    const BINDINGS: &'static [BindingDecl] = &[BindingDecl::read_write::<u32>()];
    const WORKGROUP: [u32; 3] = [1, 1, 1];
}

impl KernelSource<Wgsl> for CounterStep {
    const ENTRY: &'static str = "main";

    fn source(&self) -> Cow<'static, str> {
        Cow::Borrowed(
            "
@group(0) @binding(0) var<storage, read_write> counter: array<u32>;
@group(0) @binding(1) var<uniform> increment: u32;

@compute @workgroup_size(1)
fn main() {
    counter[0] = 2u * counter[0] + increment;
}
",
        )
    }
}

struct CounterWithParams<P>(PhantomData<P>);

impl<P: eunomia::Pod> KernelInterface for CounterWithParams<P> {
    type Params = P;
    const LABEL: &'static str = CounterStep::LABEL;
    const BINDINGS: &'static [BindingDecl] = CounterStep::BINDINGS;
    const WORKGROUP: [u32; 3] = CounterStep::WORKGROUP;
}

impl<P: eunomia::Pod> KernelSource<Wgsl> for CounterWithParams<P> {
    const ENTRY: &'static str = CounterStep::ENTRY;

    fn source(&self) -> Cow<'static, str> {
        CounterStep.source()
    }
}

pub(crate) fn retained_dispatch_checks_limits_and_pads_uniforms() {
    let Some(device) = try_device() else {
        return;
    };
    let counter = device.upload(&[1_u32]).unwrap();
    let bindings = [Binding::read_write(&counter)];
    let oversized = device
        .prepare(&CounterWithParams::<[u32; OVERSIZED_PARAMETER_WORDS]>(
            PhantomData,
        ))
        .unwrap();
    assert!(matches!(
        device.bind_dispatch(
            &oversized,
            &bindings,
            &OVERSIZED_PARAMETERS,
            DispatchGrid::new(1, 1, 1)
        ),
        Err(HephaestusError::AllocationFailed { .. })
    ));

    let short = device
        .prepare(&CounterWithParams::<[u8; 2]>(PhantomData))
        .unwrap();
    let over_limit = device.cached_limits().max_compute_workgroups_per_dimension + 1;
    assert!(matches!(
        device.bind_dispatch(
            &short,
            &bindings,
            &[3, 0],
            DispatchGrid::new(over_limit, 1, 1)
        ),
        Err(HephaestusError::DispatchFailed { .. })
    ));

    let command = device
        .bind_dispatch(&short, &bindings, &[3, 0], DispatchGrid::new(1, 1, 1))
        .unwrap();
    let mut stream = device.grouped_stream().unwrap();
    stream
        .encode_grouped_sequence("retained-counter", |pass| command.encode_in_sequence(pass))
        .unwrap();
    stream.submit_grouped().unwrap();
    let mut result = [0_u32; 1];
    device.download(&counter, &mut result).unwrap();
    assert_eq!(result, [5]);
}

pub(crate) fn command_stream_dispatches_prepared_wgsl_kernel() {
    let Some(device) = try_device() else {
        eprintln!("No WGPU adapter available; skipping command stream test");
        return;
    };
    let input = device.upload(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let output = device.alloc_zeroed::<f32>(4).unwrap();
    let prepared = device.prepare(&ScaleKernel).unwrap();

    device
        .dispatch(
            &prepared,
            &[Binding::read(&input), Binding::read_write(&output)],
            &ScaleParams {
                len: 4,
                factor: 2.5,
            },
            DispatchGrid::new(1, 1, 1),
        )
        .unwrap();

    let mut host = [0.0f32; 4];
    device.download(&output, &mut host).unwrap();
    assert_eq!(host, [2.5, 5.0, 7.5, 10.0]);
}

pub(crate) fn command_stream_preserves_order_for_fill_copy_and_dispatch() {
    let Some(device) = try_device() else {
        eprintln!("No WGPU adapter available; skipping command stream order test");
        return;
    };
    let input = device.upload(&[3.0f32, 4.0, 5.0, 6.0]).unwrap();
    let scratch = device.alloc_zeroed::<f32>(4).unwrap();
    let output = device.alloc_zeroed::<f32>(4).unwrap();
    let prepared = device.prepare(&ScaleKernel).unwrap();

    let mut stream = device.stream().unwrap();
    stream.fill_zero(&scratch).unwrap();
    stream.copy(&input, &scratch).unwrap();
    stream
        .encode(
            &prepared,
            &[Binding::read(&scratch), Binding::read_write(&output)],
            &ScaleParams {
                len: 4,
                factor: 3.0,
            },
            DispatchGrid::new(1, 1, 1),
        )
        .unwrap();
    stream.submit().unwrap();

    let mut host = [0.0f32; 4];
    device.download(&output, &mut host).unwrap();
    assert_eq!(host, [9.0, 12.0, 15.0, 18.0]);
}

pub(crate) fn command_stream_rejects_binding_contract_mismatch() {
    let Some(device) = try_device() else {
        eprintln!("No WGPU adapter available; skipping binding contract test");
        return;
    };
    let input = device.upload(&[1.0f32, 2.0]).unwrap();
    let prepared = device.prepare(&ScaleKernel).unwrap();

    let err = device
        .dispatch(
            &prepared,
            &[Binding::read(&input)],
            &ScaleParams {
                len: 2,
                factor: 1.0,
            },
            DispatchGrid::new(1, 1, 1),
        )
        .unwrap_err();

    match err {
        HephaestusError::DispatchFailed { message } => {
            assert!(message.contains("declares 2 storage bindings, got 1"));
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

pub(crate) fn command_stream_copy_rejects_length_mismatch() {
    let Some(device) = try_device() else {
        eprintln!("No WGPU adapter available; skipping copy contract test");
        return;
    };
    let src = device.upload(&[1u32, 2, 3]).unwrap();
    let dst = device.alloc_zeroed::<u32>(2).unwrap();
    let mut stream = device.stream().unwrap();

    let err = stream.copy(&src, &dst).unwrap_err();

    assert!(matches!(
        err,
        HephaestusError::LengthMismatch {
            host_len: 3,
            device_len: 2
        }
    ));
}

pub(crate) fn command_stream_copy_prefix_preserves_the_destination_suffix() {
    let Some(device) = try_device() else {
        eprintln!("No WGPU adapter available; skipping command stream prefix-copy test");
        return;
    };
    let src = device.upload(&[3u32, 5, 7, 11]).unwrap();
    let dst = device.alloc_zeroed::<u32>(4).unwrap();
    let mut stream = device.stream().unwrap();
    stream.copy_prefix(&src, &dst, 2).unwrap();
    stream.submit().unwrap();

    let mut host = [0u32; 4];
    device.download(&dst, &mut host).unwrap();
    assert_eq!(host, [3, 5, 0, 0]);
}

pub(crate) fn timed_stream_distinguishes_rejection_and_preserves_queue_order() {
    let Some(device) = try_device() else {
        assert!(
            std::env::var_os("HEPHAESTUS_WGPU_REQUIRE_DEVICE").is_none(),
            "bounded stream recovery requires a WGPU adapter"
        );
        return;
    };
    let counter = device.upload(&[11_u32]).unwrap();
    let rejected_source = device.upload(&[99_u32]).unwrap();
    let mut rejected = device.stream().unwrap();
    rejected.copy(&rejected_source, &counter).unwrap();
    rejected_source.raw().destroy();
    assert!(matches!(
        rejected.submit_with_timeout(Duration::ZERO),
        Err(HephaestusError::DispatchFailed { message })
            if message.contains("hephaestus-command-stream")
    ));
    assert_eq!(device.download_owned(&counter).unwrap(), [11]);

    let kernel = device.prepare(&CounterStep).unwrap();
    let mut first = device.stream().unwrap();
    first
        .encode(
            &kernel,
            &[Binding::read_write(&counter)],
            &7,
            DispatchGrid::new(1, 1, 1),
        )
        .unwrap();
    // Some adapters complete even against a zero wait budget.
    match first.submit_with_timeout(Duration::ZERO) {
        Ok(()) => {}
        Err(HephaestusError::DeviceWaitTimeout { deadline, .. }) => {
            assert_eq!(deadline, Duration::ZERO);
        }
        Err(error) => panic!("valid submission failed: {error}"),
    }

    let mut second = device.stream().unwrap();
    second
        .encode(
            &kernel,
            &[Binding::read_write(&counter)],
            &13,
            DispatchGrid::new(1, 1, 1),
        )
        .unwrap();
    second.submit_with_timeout(Duration::from_secs(30)).unwrap();
    // A replay, lost first command, or changed parameter ordering changes 71.
    assert_eq!(device.download_owned(&counter).unwrap(), [71]);
}

pub(crate) fn kernel_interface_declares_wgpu_parameter_binding_after_storage() {
    assert_eq!(ScaleKernel::BINDINGS.len(), 2);
    assert_eq!(ScaleKernel::BINDINGS[0].access, Access::ReadOnly);
    assert_eq!(ScaleKernel::BINDINGS[1].access, Access::ReadWrite);
}
