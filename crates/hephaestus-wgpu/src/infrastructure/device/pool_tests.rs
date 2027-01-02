use super::WgpuDevice;
use hephaestus_core::{ComputeDevice, HephaestusError, Result};
use std::sync::atomic::Ordering;

fn acquire() -> Result<Option<WgpuDevice>> {
    match WgpuDevice::try_default("transient pool ownership") {
        Ok(device) => Ok(Some(device)),
        Err(HephaestusError::AdapterUnavailable { .. })
            if std::env::var_os("HEPHAESTUS_WGPU_REQUIRE_DEVICE").is_none() =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

#[test]
fn transfer_pools_reject_enabled_limit_overflow() -> Result<()> {
    let Some(probe) = acquire()? else {
        return Ok(());
    };
    let mut limits = probe.limits();
    limits.max_buffer_size = 256;
    limits.max_storage_buffer_binding_size = 256;
    limits.max_uniform_buffer_binding_size = 256;
    let device = WgpuDevice::try_default_with_limits("transfer pool limits", limits)?;
    for (outcome, expected) in [
        (device.get_staging_buffer(257), "264"),
        (device.get_uniform_buffer(257), "260"),
    ] {
        match outcome {
            Err(HephaestusError::AllocationFailed { message }) => {
                assert!(message.contains(expected), "{message}");
                assert!(message.contains("max_buffer_size=256"), "{message}");
            }
            other => panic!("expected enabled-limit rejection, got {other:?}"),
        }
    }
    let expected = [19_u8; 256];
    let buffer = device.upload(&expected)?;
    assert_eq!(device.download_owned(&buffer)?, expected);
    Ok(())
}

#[test]
fn transient_owners_return_to_their_creating_pool() -> Result<()> {
    let Some(first) = acquire()? else {
        return Ok(());
    };
    let second = WgpuDevice::try_default("second transient pool owner")?;
    let staging = [first.get_staging_buffer(8)?, second.get_staging_buffer(8)?];
    let uniforms = [first.get_uniform_buffer(4)?, second.get_uniform_buffer(12)?];
    // Owners cross host scopes in reverse order; recycling has no device
    // argument that could accidentally select the other device's pool.
    for owner in staging.into_iter().rev() {
        drop(owner);
    }
    for owner in uniforms.into_iter().rev() {
        drop(owner);
    }
    for (device, expected_size) in [(&first, 4), (&second, 12)] {
        let returned = device
            .uniform_pool
            .take_at_least(expected_size)
            .expect("invariant: the uniform owner returns its allocation to its creating pool");
        assert_eq!(returned.size(), expected_size);
        assert_eq!(
            returned.usage(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST
        );
    }
    for (device, expected) in [(&first, [7_u32, 11]), (&second, [31, 47])] {
        let source = device.upload(&expected)?;
        let mut actual = [0; 2];
        device.download(&source, &mut actual)?;
        assert_eq!(actual, expected);
        assert_eq!(device.staging_accounting.hits.load(Ordering::Relaxed), 1);
        assert_eq!(device.staging_accounting.misses.load(Ordering::Relaxed), 1);
    }
    Ok(())
}

#[test]
fn recycle_uniform_arena_evicts_only_excess_bind_group_entries() -> Result<()> {
    use super::batch::ARENA_POOL_MAX_BUFFERS;
    use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
    use std::num::NonZeroU64;

    let Some(device) = acquire()? else {
        return Ok(());
    };
    let storage = device.alloc_uninitialized::<f32>(4)?;
    let dyn_size = NonZeroU64::new(256);
    let total = ARENA_POOL_MAX_BUFFERS + 2;
    let mut arenas = Vec::with_capacity(total);
    for _ in 0..total {
        let arena = device.acquire_uniform_arena_buffer()?;
        let _bg = device.cached_dynamic_bind_group(
            DynamicLayoutKind::SwiGluBoth,
            "arena-evict-test",
            &[(&arena, dyn_size), (&storage.buffer, None)],
            true,
        );
        arenas.push(arena);
    }
    let retained_probe = arenas[0].clone();
    let evicted_probe = arenas[ARENA_POOL_MAX_BUFFERS].clone();
    let initial = device.bind_group_cache_stats();
    assert_eq!(initial.entries, total);
    assert_eq!(initial.hits, 0);
    assert_eq!(initial.misses, total as u64);

    for (idx, arena) in arenas.into_iter().enumerate() {
        device.recycle_uniform_arena_buffer(arena);
        let expected_entries = if idx < ARENA_POOL_MAX_BUFFERS {
            total
        } else {
            total - (idx + 1 - ARENA_POOL_MAX_BUFFERS)
        };
        assert_eq!(device.bind_group_cache_stats().entries, expected_entries);
    }

    let _hit = device.cached_dynamic_bind_group(
        DynamicLayoutKind::SwiGluBoth,
        "arena-evict-test",
        &[(&retained_probe, dyn_size), (&storage.buffer, None)],
        true,
    );
    let after_hit = device.bind_group_cache_stats();
    assert_eq!(after_hit.hits, 1);
    assert_eq!(after_hit.misses, total as u64);
    assert_eq!(after_hit.entries, ARENA_POOL_MAX_BUFFERS);

    let _miss = device.cached_dynamic_bind_group(
        DynamicLayoutKind::SwiGluBoth,
        "arena-evict-test",
        &[(&evicted_probe, dyn_size), (&storage.buffer, None)],
        true,
    );
    let after_miss = device.bind_group_cache_stats();
    assert_eq!(after_miss.hits, 1);
    assert_eq!(after_miss.misses, total as u64 + 1);
    assert_eq!(after_miss.entries, ARENA_POOL_MAX_BUFFERS + 1);
    Ok(())
}

#[test]
fn arena_lease_drop_evicts_excess_bind_group_entries() -> Result<()> {
    use super::batch::{ARENA_POOL_MAX_BUFFERS, ArenaLease};
    use crate::infrastructure::bind_group_cache::DynamicLayoutKind;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    let Some(device) = acquire()? else {
        return Ok(());
    };
    let storage = device.alloc_uninitialized::<f32>(4)?;
    let dyn_size = NonZeroU64::new(256);
    let total = ARENA_POOL_MAX_BUFFERS + 1;
    let mut leases = Vec::with_capacity(total);
    for _ in 0..total {
        let arena = device.acquire_uniform_arena_buffer()?;
        let _bg = device.cached_dynamic_bind_group(
            DynamicLayoutKind::SwiGluBoth,
            "lease-evict-test",
            &[(&arena, dyn_size), (&storage.buffer, None)],
            true,
        );
        leases.push(ArenaLease::new_with_evict(
            arena,
            Arc::clone(&device.uniform_arena_pool),
            ARENA_POOL_MAX_BUFFERS,
            Arc::clone(&device.bind_group_cache),
        ));
    }
    assert_eq!(device.bind_group_cache_stats().entries, total);
    drop(leases);
    assert_eq!(
        device.bind_group_cache_stats().entries,
        ARENA_POOL_MAX_BUFFERS
    );
    Ok(())
}
