//! Integration tests for heterogeneous multi-vendor discovery and complete
//! system utilization across GPU(s) and Host CPU.

#![cfg(all(feature = "wgpu", feature = "host"))]

use hephaestus::system::SystemDevices;
use hephaestus::{
    BackendProbeStatus, ComputeDevice, DeviceKind, DevicePreference, DeviceVendor, HephaestusError,
    SystemDiscoveryConfig,
};

#[test]
fn complete_system_discovers_cpu_and_available_gpus_with_diagnostics() {
    let pool = SystemDevices::discover(&SystemDiscoveryConfig::complete_system());
    assert!(!pool.is_empty(), "host CPU guarantees at least one device");
    assert!(
        pool.cpu().is_some(),
        "complete system must include host CPU"
    );
    assert_eq!(pool.weights().len(), pool.len());
    assert!(pool.weights().iter().all(|&w| w > 0));

    let host_diag = pool
        .report()
        .backends
        .iter()
        .find(|d| d.backend == "host")
        .expect("host diagnostic must be present");
    assert_eq!(host_diag.status, BackendProbeStatus::CompiledAndAcquired);
    assert_eq!(host_diag.acquired_count, 1);

    let gpus_only = SystemDevices::discover(&SystemDiscoveryConfig::gpus_only());
    assert!(gpus_only.cpu().is_none(), "gpus_only must exclude host CPU");
}

#[test]
fn scatter_execute_gather_across_entire_system_matches_reference() {
    let pool = SystemDevices::discover(&SystemDiscoveryConfig::complete_system());
    let input: Vec<f32> = (0..1024).map(|i| i as f32 * 0.25 + 1.0).collect();
    let expected: Vec<f32> = input.iter().map(|v| v * 2.0 + 3.0).collect();

    let shards = pool
        .scatter(&input, 16)
        .expect("scatter across all devices");
    assert!(!shards.is_empty());

    let processed = pool
        .execute_partitioned(input.len(), 16, |idx, device, range| {
            let (_s_idx, _s_range, buf) = shards
                .iter()
                .find(|(s_idx, s_range, _)| *s_idx == idx && *s_range == range)
                .expect("matching shard");
            let mut host = device.download_owned(buf)?;
            for value in &mut host {
                *value = *value * 2.0 + 3.0;
            }
            device.upload(&host)
        })
        .expect("concurrent execution across all devices");

    let actual = pool
        .gather(&processed, input.len())
        .expect("gather all device shards");
    assert_eq!(actual, expected);

    pool.synchronize_all().expect("synchronize all devices");
}

#[test]
fn cross_device_transfers_and_length_mismatch_rejection() {
    let pool = SystemDevices::discover(&SystemDiscoveryConfig::complete_system());
    let cpu = pool.cpu().expect("host cpu device");
    let other = pool.devices().iter().find(|d| d.is_gpu()).unwrap_or(cpu);

    let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
    let src = cpu.upload(&data).expect("upload to cpu");
    let on_other = cpu
        .transfer_to(&src, other)
        .expect("transfer cpu -> other device");
    let roundtrip = other
        .transfer_to(&on_other, cpu)
        .expect("transfer other device -> cpu");
    let downloaded = cpu.download_owned(&roundtrip).expect("download roundtrip");
    assert_eq!(downloaded, data);

    let wrong = cpu.alloc_zeroed::<f32>(3).expect("short buffer");
    assert!(matches!(
        other.transfer_into(&on_other, cpu, &wrong),
        Err(HephaestusError::LengthMismatch {
            host_len: 5,
            device_len: 3
        })
    ));
}

#[test]
fn vendor_kind_filters_and_custom_weights_work() {
    let mut pool = SystemDevices::discover(
        &SystemDiscoveryConfig::complete_system().with_preference(DevicePreference::LowPower),
    );
    let cpu_only = SystemDevices::discover(
        &SystemDiscoveryConfig::complete_system()
            .with_vendors(vec![DeviceVendor::HostCpu])
            .with_kinds(vec![DeviceKind::Cpu]),
    );
    assert_eq!(cpu_only.len(), 1);
    assert!(cpu_only.cpu().is_some());

    // Intel filter never crashes even on non-Intel hardware.
    let _intel = SystemDevices::discover(
        &SystemDiscoveryConfig::gpus_only().with_vendors(vec![DeviceVendor::Intel]),
    );

    let custom_weights: Vec<u64> = (1..=pool.len() as u64).map(|w| w * 100).collect();
    pool.set_weights(custom_weights.clone())
        .expect("valid custom weights");
    assert_eq!(pool.weights(), custom_weights.as_slice());

    assert!(matches!(
        pool.set_weights(vec![1; pool.len() + 1]),
        Err(HephaestusError::LengthMismatch { .. })
    ));
}

#[test]
fn profiles_memory_domains_and_regulated_execution_work_end_to_end() {
    use hephaestus::{
        AdaptiveDispatchRegulator, MemoryDomainId, MemoryRegulator, PrecisionSet,
        ScopedThreadExecutor, WorkloadKind, WorkloadSpec,
    };

    let pool = SystemDevices::discover(&SystemDiscoveryConfig::complete_system());
    let profiles = pool.profiles();
    assert_eq!(profiles.len(), pool.len());
    assert!(profiles.iter().all(|p| p.limits.is_some()));

    let domains = pool.memory_domains();
    assert!(!domains.is_empty());
    assert!(
        domains.contains(&MemoryDomainId::HOST_UNIFIED),
        "host CPU must participate in HOST_UNIFIED memory domain"
    );

    let cpu_idx = pool
        .devices()
        .iter()
        .position(hephaestus::system::SystemDevice::is_cpu)
        .expect("cpu index");
    let same_plan = pool
        .transfer_plan(cpu_idx, cpu_idx)
        .expect("same-device transfer plan");
    assert!(!same_plan.requires_host_staging);
    assert!(pool.transfer_plan(pool.len(), cpu_idx).is_err());

    let input: Vec<f32> = (0..8192).map(|i| i as f32).collect();
    let spec = WorkloadSpec::new(WorkloadKind::GeneralCompute, PrecisionSet::F32, input.len())
        .with_alignment(16)
        .with_bytes_per_item(core::mem::size_of::<f32>());

    let eligible = pool.devices_for_workload(&spec);
    assert!(eligible.contains(&cpu_idx));

    let mem = pool.default_memory_regulator();
    let dispatch = AdaptiveDispatchRegulator::new();
    let exec = ScopedThreadExecutor;

    let shards = pool
        .scatter_regulated(&input, &spec, &dispatch, &mem, &exec)
        .expect("regulated scatter");
    assert_eq!(mem.reserved_bytes(MemoryDomainId::HOST_UNIFIED), 0);
    if pool.gpus().next().is_some() {
        assert!(
            shards
                .iter()
                .any(|(idx, _, _)| pool.devices()[*idx].is_gpu()),
            "GPU must participate in regulated scatter at 8192 elements"
        );
    }
    let scattered = pool
        .gather(&shards, input.len())
        .expect("gather regulated scatter");
    assert_eq!(scattered, input);

    // Re-run execute_regulated using the telemetry-warmed regulator; adaptive
    // re-partitioning may assign different ranges than scatter_regulated did.
    let processed = pool
        .execute_regulated(&spec, &dispatch, &mem, &exec, |_idx, device, range| {
            let transformed: Vec<f32> = input[range].iter().map(|v| v + 1.0).collect();
            device.upload(&transformed)
        })
        .expect("regulated execute");

    let actual = pool
        .gather(&processed, input.len())
        .expect("gather regulated output");
    let expected: Vec<f32> = input.iter().map(|v| v + 1.0).collect();
    assert_eq!(actual, expected);
    assert_eq!(mem.reserved_bytes(MemoryDomainId::HOST_UNIFIED), 0);

    // Out-of-bounds slices returned by a custom DispatchRegulator fail cleanly.
    struct BadRegulator;
    impl hephaestus::DispatchRegulator for BadRegulator {
        fn plan_dispatch(
            &self,
            devices: &[hephaestus::DeviceProfile],
            _base_weights: &[u64],
            _memory: &dyn MemoryRegulator,
            spec: &WorkloadSpec,
        ) -> Vec<hephaestus::DeviceWorkSlice> {
            vec![hephaestus::DeviceWorkSlice {
                device_index: devices.len(),
                range: 0..spec.total_items,
            }]
        }
        fn record_telemetry(&self, _sample: hephaestus::DispatchTelemetry) {}
        fn max_in_flight(&self, _idx: usize, _profile: &hephaestus::DeviceProfile) -> usize {
            1
        }
    }
    assert!(matches!(
        pool.execute_regulated(&spec, &BadRegulator, &mem, &exec, |_, _, _| Ok(())),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
}
