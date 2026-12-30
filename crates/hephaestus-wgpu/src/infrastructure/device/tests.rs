//! Device unit tests.

use super::readback_tests::{
    clearing_transient_buffers_preserves_completion_capacity,
    concurrent_readbacks_keep_independent_completion_state,
    staging_pool_decays_after_idle_and_rewarm_serves,
    staging_pool_serves_sustained_readback_traffic, warm_readback_reuses_completion_state,
};
use super::*;

#[test]
fn module_cases_share_process_state() {
    crate::test_support::run_cases(&[
        (
            "padded_size_aligns_to_copy_boundary",
            padded_size_aligns_to_copy_boundary as fn(),
        ),
        (
            "padded_host_bytes_preserve_an_odd_u16_payload",
            padded_host_bytes_preserve_an_odd_u16_payload as fn(),
        ),
        (
            "staging_mapping_is_reusable_after_consumer_unwind",
            staging_mapping_is_reusable_after_consumer_unwind as fn(),
        ),
        (
            "default_wait_deadline_is_the_production_constant",
            default_wait_deadline_is_the_production_constant as fn(),
        ),
        (
            "poll_failure_maps_a_timeout_to_its_own_variant",
            poll_failure_maps_a_timeout_to_its_own_variant as fn(),
        ),
        (
            "an_overrun_default_wait_is_typed_and_leaves_the_device_usable",
            an_overrun_default_wait_is_typed_and_leaves_the_device_usable as fn(),
        ),
        (
            "aligned_size_overflow_is_allocation_failure",
            aligned_size_overflow_is_allocation_failure as fn(),
        ),
        (
            "byte_size_overflow_is_allocation_failure",
            byte_size_overflow_is_allocation_failure as fn(),
        ),
        (
            "device_feature_mapping_preserves_required_shader_f16",
            device_feature_mapping_preserves_required_shader_f16 as fn(),
        ),
        (
            "adapter_ranking_maps_both_device_preferences",
            adapter_ranking_maps_both_device_preferences as fn(),
        ),
        (
            "downlevel_device_limits_preserve_wgpu_downlevel_contract",
            downlevel_device_limits_preserve_wgpu_downlevel_contract as fn(),
        ),
        (
            "typed_downlevel_limits_preserve_full_wgpu_acquisition_contract",
            typed_downlevel_limits_preserve_full_wgpu_acquisition_contract as fn(),
        ),
        (
            "elevated_storage_limit_raises_the_aggregate_buffer_limit",
            elevated_storage_limit_raises_the_aggregate_buffer_limit as fn(),
        ),
        (
            "binding_size_limits_round_trip_and_lift_max_buffer_size",
            binding_size_limits_round_trip_and_lift_max_buffer_size as fn(),
        ),
        (
            "device_info_classifies_intel_amd_nvidia_apple_and_software_adapters",
            device_info_classifies_intel_amd_nvidia_apple_and_software_adapters as fn(),
        ),
        (
            "wgpu_adapter_dedup_preserves_identical_multi_gpu_and_merges_cross_api",
            wgpu_adapter_dedup_preserves_identical_multi_gpu_and_merges_cross_api as fn(),
        ),
        (
            "staging_pool_serves_sustained_readback_traffic",
            staging_pool_serves_sustained_readback_traffic as fn(),
        ),
        (
            "warm_readback_reuses_completion_state",
            warm_readback_reuses_completion_state as fn(),
        ),
        (
            "concurrent_readbacks_keep_independent_completion_state",
            concurrent_readbacks_keep_independent_completion_state as fn(),
        ),
        (
            "clearing_transient_buffers_preserves_completion_capacity",
            clearing_transient_buffers_preserves_completion_capacity as fn(),
        ),
        (
            "staging_pool_decays_after_idle_and_rewarm_serves",
            staging_pool_decays_after_idle_and_rewarm_serves as fn(),
        ),
    ]);
}

fn padded_size_aligns_to_copy_boundary() {
    match WgpuDevice::byte_size::<u32>(3) {
        Ok(bytes) => assert_eq!(bytes, 12),
        Err(error) => panic!("expected exact byte size, got {error:?}"),
    }
    match WgpuDevice::padded_size::<u8>(3) {
        Ok(bytes) => assert_eq!(bytes, wgpu::COPY_BUFFER_ALIGNMENT),
        Err(error) => panic!("expected padded byte size, got {error:?}"),
    }
    match WgpuDevice::padded_size::<u32>(0) {
        Ok(bytes) => assert_eq!(bytes, 0),
        Err(error) => panic!("expected zero byte size, got {error:?}"),
    }
}

fn padded_host_bytes_preserve_an_odd_u16_payload() {
    let host = [0x0001_u16, 0x0203, 0x0405];
    let payload = WgpuDevice::padded_host_bytes(&host).expect("padded host bytes");
    assert_eq!(payload.len(), 8);
    assert_eq!(&payload[..6], eunomia::layout::cast_slice::<u16, u8>(&host));
    assert_eq!(&payload[6..], [0, 0]);
}

/// The default paths must resolve to the derived production bound, not to
/// a leftover override or an unbounded wait.
fn default_wait_deadline_is_the_production_constant() {
    assert_eq!(device_wait_deadline(), DEFAULT_DEVICE_WAIT);
    assert_eq!(DEFAULT_DEVICE_WAIT, Duration::from_secs(30));
}

/// Inject poll outcomes directly so the error assertions hold on any host.
fn poll_failure_maps_a_timeout_to_its_own_variant() {
    let deadline = Duration::from_millis(250);
    match poll_failure("probe context", deadline, &wgpu::PollError::Timeout) {
        HephaestusError::DeviceWaitTimeout {
            deadline: carried,
            message,
        } => {
            assert_eq!(carried, deadline, "the elapsed bound must be carried");
            assert!(
                message.contains("probe context"),
                "the caller's context must survive, got {message:?}"
            );
        }
        other => panic!("a poll timeout must be its own variant, got {other:?}"),
    }
    assert!(matches!(
        poll_failure("probe context", deadline, &wgpu::PollError::WrongSubmissionIndex(2, 1)),
        HephaestusError::TransferFailed { message } if message.contains("probe context")
    ));
}

fn an_overrun_default_wait_is_typed_and_leaves_the_device_usable() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-wait-deadline") else {
        return;
    };
    let expected = [7_u32, 8, 9, 10];
    let probe = device.upload(&expected).expect("probe upload");

    // A 1 ns deadline against a real submission. Whether it elapses is a
    // property of the adapter, not of this code: a software adapter can
    // complete the readback before the poll begins, and an earlier version
    // of this case tried to force the issue with 512 MiB of queued copies
    // — which neither made a software adapter slow enough nor drained
    // before the next case ran. So both outcomes are legal here and each
    // is held to its own contract; the timeout *mapping* is pinned
    // deterministically by `poll_failure_maps_a_timeout_to_its_own_variant`
    // above.
    TEST_WAIT_DEADLINE_NS.with(|deadline| deadline.set(1));
    let overrun = device.download_owned::<u32>(&probe);
    TEST_WAIT_DEADLINE_NS.with(|deadline| deadline.set(0));

    match overrun {
        Err(HephaestusError::DeviceWaitTimeout { deadline, .. }) => {
            assert_eq!(
                deadline,
                Duration::from_nanos(1),
                "the error must carry the deadline that elapsed"
            );
        }
        Ok(values) => {
            assert_eq!(
                values, expected,
                "a wait that completed inside its deadline must return the exact payload"
            );
        }
        Err(other) => panic!(
            "an elapsed default wait must be `DeviceWaitTimeout`, never another error: {other:?}"
        ),
    }

    // The point that holds either way: whatever the deadline did, the
    // readback released its staging allocation on the way out, so the same
    // default path back on the production bound returns the exact values.
    assert_eq!(
        device
            .download_owned::<u32>(&probe)
            .expect("the device stays usable after a bounded wait"),
        expected,
        "a bounded wait must leave no staging state behind"
    );
}

fn staging_mapping_is_reusable_after_consumer_unwind() {
    let Ok(device) = WgpuDevice::try_default("hephaestus-staging-unwind") else {
        return;
    };
    let expected = [1_u32, 2, 3, 4];
    let buffer = device.upload(&expected).expect("upload");
    let byte_len = WgpuDevice::byte_size::<u32>(expected.len()).expect("byte length");

    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = device.stage_and_read(
            &buffer,
            ReadbackRegion::new(0, byte_len).expect("region"),
            device_wait_deadline(),
            "hephaestus-staging-unwind",
            |_| panic!("intentional mapped-consumer unwind"),
        );
    }));
    let payload = unwind.expect_err("mapped consumer must unwind");
    // The consumer's own panic must be the one that escaped, not a
    // staging-path failure that happened to unwind first.
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"intentional mapped-consumer unwind")
    );

    let actual = device
        .download_owned(&buffer)
        .expect("staging buffer must remain reusable after unwind");
    assert_eq!(actual, expected);
}

fn aligned_size_overflow_is_allocation_failure() {
    match WgpuDevice::aligned_size(u64::MAX, wgpu::COPY_BUFFER_ALIGNMENT) {
        Err(HephaestusError::AllocationFailed { message }) => assert_eq!(
            message,
            format!(
                "buffer byte size {} cannot be aligned to {} bytes",
                u64::MAX,
                wgpu::COPY_BUFFER_ALIGNMENT
            )
        ),
        other => panic!("expected allocation failure, got {other:?}"),
    }
}

fn byte_size_overflow_is_allocation_failure() {
    let overflowing_len = usize::MAX / core::mem::size_of::<u64>() + 1;
    match WgpuDevice::byte_size::<u64>(overflowing_len) {
        Err(HephaestusError::AllocationFailed { message }) => assert_eq!(
            message,
            format!("buffer length {overflowing_len} overflows byte size for 8-byte elements")
        ),
        other => panic!("expected allocation failure, got {other:?}"),
    }
}

fn device_feature_mapping_preserves_required_shader_f16() {
    assert_eq!(
        WgpuDevice::wgpu_features(&[DeviceFeature::ShaderF16, DeviceFeature::TimestampQuery,]),
        wgpu::Features::SHADER_F16 | wgpu::Features::TIMESTAMP_QUERY
    );
}

fn adapter_ranking_maps_both_device_preferences() {
    assert!(
        WgpuDevice::adapter_preference_rank(
            wgpu::DeviceType::DiscreteGpu,
            DevicePreference::HighPerformance,
        ) < WgpuDevice::adapter_preference_rank(
            wgpu::DeviceType::IntegratedGpu,
            DevicePreference::HighPerformance,
        )
    );
    assert!(
        WgpuDevice::adapter_preference_rank(
            wgpu::DeviceType::IntegratedGpu,
            DevicePreference::LowPower,
        ) < WgpuDevice::adapter_preference_rank(
            wgpu::DeviceType::DiscreteGpu,
            DevicePreference::LowPower,
        )
    );
}

fn downlevel_device_limits_preserve_wgpu_downlevel_contract() {
    let downlevel = WgpuDevice::downlevel_device_limits();

    assert_eq!(
        downlevel,
        WgpuDevice::device_limits_from_wgpu(&wgpu::Limits::downlevel_defaults())
    );
    assert_eq!(downlevel.max_storage_buffers_per_shader_stage, Some(4));
}

fn typed_downlevel_limits_preserve_full_wgpu_acquisition_contract() {
    assert_eq!(
        WgpuDevice::wgpu_limits_from_device_limits(WgpuDevice::downlevel_device_limits()),
        wgpu::Limits::downlevel_defaults()
    );
}

fn elevated_storage_limit_raises_the_aggregate_buffer_limit() {
    let mut required = WgpuDevice::downlevel_device_limits();
    required.max_storage_buffers_per_shader_stage = Some(32);

    let limits = WgpuDevice::wgpu_limits_from_device_limits(required);

    assert_eq!(limits.max_storage_buffers_per_shader_stage, 32);
    assert_eq!(
        limits.max_buffers_and_acceleration_structures_per_shader_stage,
        32
    );
}

fn binding_size_limits_round_trip_and_lift_max_buffer_size() {
    let downlevel = WgpuDevice::downlevel_device_limits();
    let wgpu_downlevel = wgpu::Limits::downlevel_defaults();
    assert_eq!(
        downlevel.max_storage_buffer_binding_size,
        Some(wgpu_downlevel.max_storage_buffer_binding_size)
    );
    assert_eq!(
        downlevel.max_uniform_buffer_binding_size,
        Some(wgpu_downlevel.max_uniform_buffer_binding_size)
    );

    let storage_binding = 512 * 1024 * 1024;
    let uniform_binding = 64 * 1024;
    let mut required = downlevel;
    required.max_buffer_size = 128 * 1024 * 1024;
    required = required
        .with_max_storage_buffer_binding_size(storage_binding)
        .with_max_uniform_buffer_binding_size(uniform_binding);

    let mapped = WgpuDevice::wgpu_limits_from_device_limits(required);
    assert_eq!(mapped.max_storage_buffer_binding_size, storage_binding);
    assert_eq!(mapped.max_uniform_buffer_binding_size, uniform_binding);
    assert_eq!(mapped.max_buffer_size, storage_binding);

    let round_tripped = WgpuDevice::device_limits_from_wgpu(&mapped);
    assert_eq!(
        round_tripped.max_storage_buffer_binding_size,
        Some(storage_binding)
    );
    assert_eq!(
        round_tripped.max_uniform_buffer_binding_size,
        Some(uniform_binding)
    );
    assert_eq!(round_tripped.max_buffer_size, storage_binding);
}

fn mock_adapter_info(
    name: &str,
    vendor: u32,
    device: u32,
    device_type: wgpu::DeviceType,
    backend: wgpu::Backend,
) -> wgpu::AdapterInfo {
    wgpu::AdapterInfo {
        name: name.to_owned(),
        vendor,
        device,
        device_type,
        device_pci_bus_id: String::new(),
        driver: String::new(),
        driver_info: String::new(),
        backend,
        subgroup_min_size: 32,
        subgroup_max_size: 32,
        transient_saves_memory: Some(false),
        limit_bucket: None,
    }
}

fn device_info_classifies_intel_amd_nvidia_apple_and_software_adapters() {
    use hephaestus_core::{DeviceKind, DeviceVendor};

    let arc = WgpuDevice::device_info_from_adapter_info(
        &mock_adapter_info(
            "Intel(R) Arc(TM) A770 Graphics",
            0x8086,
            0x56A0,
            wgpu::DeviceType::DiscreteGpu,
            wgpu::Backend::Vulkan,
        ),
        0,
    );
    assert_eq!(arc.vendor, DeviceVendor::Intel);
    assert_eq!(arc.kind, DeviceKind::DiscreteGpu);

    let intel_igpu = WgpuDevice::device_info_from_adapter_info(
        &mock_adapter_info(
            "Intel(R) UHD Graphics 770",
            0x8086,
            0xA780,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Vulkan,
        ),
        1,
    );
    assert_eq!(intel_igpu.vendor, DeviceVendor::Intel);
    assert_eq!(intel_igpu.kind, DeviceKind::IntegratedGpu);

    let amd_dgpu = WgpuDevice::device_info_from_adapter_info(
        &mock_adapter_info(
            "AMD Radeon RX 7900 XTX",
            0x1002,
            0x744C,
            wgpu::DeviceType::DiscreteGpu,
            wgpu::Backend::Vulkan,
        ),
        2,
    );
    assert_eq!(amd_dgpu.vendor, DeviceVendor::Amd);
    assert_eq!(amd_dgpu.kind, DeviceKind::DiscreteGpu);

    let mut nvidia_info = mock_adapter_info(
        "NVIDIA GeForce RTX 4090",
        0x10DE,
        0x2684,
        wgpu::DeviceType::DiscreteGpu,
        wgpu::Backend::Vulkan,
    );
    nvidia_info.device_pci_bus_id = "0000:01:00.0".to_owned();
    let nvidia = WgpuDevice::device_info_from_adapter_info(&nvidia_info, 3);
    assert_eq!(nvidia.vendor, DeviceVendor::Nvidia);
    assert_eq!(nvidia.kind, DeviceKind::DiscreteGpu);
    assert_eq!(
        nvidia.pci_bus_id,
        hephaestus_core::PciBusId::parse("0000:01:00.0")
    );

    let apple = WgpuDevice::device_info_from_adapter_info(
        &mock_adapter_info(
            "Apple M4 Max",
            0x106B,
            0,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::Backend::Metal,
        ),
        4,
    );
    assert_eq!(apple.vendor, DeviceVendor::Apple);
    assert_eq!(apple.kind, DeviceKind::IntegratedGpu);

    let llvmpipe = WgpuDevice::device_info_from_adapter_info(
        &mock_adapter_info(
            "llvmpipe (LLVM 18)",
            0x10005,
            0,
            wgpu::DeviceType::Cpu,
            wgpu::Backend::Vulkan,
        ),
        5,
    );
    assert_eq!(llvmpipe.kind, DeviceKind::SoftwareGpu);

    let warp = WgpuDevice::device_info_from_adapter_info(
        &mock_adapter_info(
            "Microsoft Basic Render Driver",
            0x1414,
            0x008C,
            wgpu::DeviceType::VirtualGpu,
            wgpu::Backend::Dx12,
        ),
        6,
    );
    assert_eq!(warp.vendor, DeviceVendor::Microsoft);
    assert_eq!(warp.kind, DeviceKind::SoftwareGpu);
}

fn wgpu_adapter_dedup_preserves_identical_multi_gpu_and_merges_cross_api() {
    let arc_vk_a = mock_adapter_info(
        "Intel(R) Arc(TM) A770 Graphics",
        0x8086,
        0x56A0,
        wgpu::DeviceType::DiscreteGpu,
        wgpu::Backend::Vulkan,
    );
    let arc_vk_b = arc_vk_a.clone();
    // Same graphics API backend with missing PCI IDs must keep both physical GPUs.
    assert!(!WgpuDevice::adapters_refer_to_same_device(
        &arc_vk_a, &arc_vk_b
    ));

    // Same graphics API backend with distinct PCI IDs keeps both GPUs.
    let mut rtx_a = mock_adapter_info(
        "NVIDIA GeForce RTX 4090",
        0x10DE,
        0x2684,
        wgpu::DeviceType::DiscreteGpu,
        wgpu::Backend::Vulkan,
    );
    rtx_a.device_pci_bus_id = "0000:01:00.0".to_owned();
    let mut rtx_b = rtx_a.clone();
    rtx_b.device_pci_bus_id = "0000:02:00.0".to_owned();
    assert!(!WgpuDevice::adapters_refer_to_same_device(&rtx_a, &rtx_b));

    // Different graphics APIs without PCI IDs deduplicate by vendor/device/type/name.
    let arc_dx12 = mock_adapter_info(
        "Intel(R) Arc(TM) A770 Graphics",
        0x8086,
        0x56A0,
        wgpu::DeviceType::DiscreteGpu,
        wgpu::Backend::Dx12,
    );
    assert!(WgpuDevice::adapters_refer_to_same_device(
        &arc_vk_a, &arc_dx12
    ));

    // Different graphics APIs with matching PCI IDs deduplicate (case-insensitively).
    let mut rtx_gl = mock_adapter_info(
        "RTX 4090/PCIe/SSE2",
        0x10DE,
        0x2684,
        wgpu::DeviceType::DiscreteGpu,
        wgpu::Backend::Gl,
    );
    rtx_gl.device_pci_bus_id = "0000:01:00.0".to_owned();
    assert!(WgpuDevice::adapters_refer_to_same_device(&rtx_a, &rtx_gl));
}
