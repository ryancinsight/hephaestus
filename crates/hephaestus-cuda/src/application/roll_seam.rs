//! CUDA implementation of [`hephaestus_core::RollOps`].
//!
//! One packed-metadata kernel serves every rank up to
//! [`MAX_STRIDED_RANK`](hephaestus_core::MAX_STRIDED_RANK): one thread per
//! output cell decodes its coordinate, moves each rolled lane back by its
//! effective shift modulo the shared extent, and copies the addressed
//! input cell. Rolls along distinct dims commute and rolls along one dim
//! add, so the host folds every `(shift, dim)` pair into one effective
//! per-axis displacement before launch — duplicate dims compose by
//! summation, and arbitrarily large or negative shifts reduce once, in
//! exact integer arithmetic, rather than per thread. The metadata crosses
//! as a by-value kernel argument, matching the strided elementwise
//! launches. There is no error flag — the op takes no indices, so no
//! data-dependent fault exists.

use std::any::TypeId;

use eunomia::Pod;
use hephaestus_core::domain::roll::{RollDeviceMeta, roll_c_source};
use hephaestus_core::{
    BlockWidth, CudaC, DeviceBuffer, DialectScalar, HephaestusError, Result, RollOps, StridedView,
    map_layout_err,
};

use crate::application::pipeline::{
    LaunchConfig, PipelineKey, SafeCachedKernel, cached_kernel, grid_size, launch_kernel,
};
use crate::device_ptr::DevicePtr;
use crate::infrastructure::buffer::CudaBuffer;
use crate::infrastructure::device::CudaDevice;

/// CUDA device marker implementing [`RollOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaRollOps;

impl<T> RollOps<CudaDevice, T> for CudaRollOps
where
    T: DialectScalar<CudaC> + Pod,
{
    fn roll_into<const N: usize>(
        &self,
        device: &CudaDevice,
        input: StridedView<'_, CudaBuffer<T>, N>,
        shifts: &[isize],
        dims: &[usize],
        output: StridedView<'_, CudaBuffer<T>, N>,
    ) -> Result<()> {
        let in_layout = input.layout;
        let out_layout = output.layout;
        let meta = RollDeviceMeta::plan(in_layout, out_layout, shifts, dims)?;
        in_layout
            .validate_storage_len(input.buffer.len())
            .map_err(map_layout_err)?;
        out_layout
            .validate_storage_len(output.buffer.len())
            .map_err(map_layout_err)?;
        if !out_layout.is_injective().map_err(map_layout_err)? {
            return Err(HephaestusError::DispatchFailed {
                message: "roll output layout must be non-overlapping".to_string(),
            });
        }
        if output.buffer.aliases(input.buffer) {
            return Err(HephaestusError::DispatchFailed {
                message: "roll output buffer must not alias the input buffer".to_string(),
            });
        }
        let Some(meta) = meta else {
            return Ok(());
        };

        let width = BlockWidth::DEFAULT;
        let key = PipelineKey::Roll {
            scalar: TypeId::of::<T>(),
            width: width.get(),
        };
        let kernel = cached_kernel(device, key, "roll_kernel", || {
            roll_c_source(T::PRELUDE, T::TYPE_TOKEN)
        })?;
        launch_roll(device, &kernel, meta, input.buffer, output.buffer, width)
    }
}

fn launch_roll<T: Pod>(
    device: &CudaDevice,
    kernel: &SafeCachedKernel,
    mut meta: RollDeviceMeta,
    input: &CudaBuffer<T>,
    output: &CudaBuffer<T>,
    width: BlockWidth,
) -> Result<()> {
    let groups = grid_size(meta.dispatch_len() as usize, width)?;
    let mut input_ptr: DevicePtr = input.raw();
    let mut out_ptr: DevicePtr = output.raw();

    // Argument list mirrors `roll_kernel(RollDeviceMeta, const T*, T*)`.
    let mut args = [
        core::ptr::from_mut(&mut meta).cast(),
        core::ptr::from_mut(&mut input_ptr).cast(),
        core::ptr::from_mut(&mut out_ptr).cast(),
    ];
    launch_kernel(
        device,
        kernel,
        LaunchConfig::linear(groups, width),
        &mut args,
    )
}

#[cfg(all(test, feature = "cuda", target_pointer_width = "64"))]
mod tests {
    use super::*;
    use hephaestus_conformance::roll::{assert_roll_address_contract, roll_address_probe_source};
    use hephaestus_core::ComputeDevice;

    struct AddressProbe;

    #[test]
    fn roll_preserves_unsigned_physical_addresses() {
        let device = match CudaDevice::try_default() {
            Ok(device) => device,
            Err(error) if std::env::var_os("HEPHAESTUS_CUDA_REQUIRE_DEVICE").is_none() => {
                eprintln!("skip roll address probe: {error}");
                return;
            }
            Err(error) => panic!("roll address probe requires a device: {error}"),
        };
        let width = BlockWidth::DEFAULT;
        let key = PipelineKey::Roll {
            scalar: TypeId::of::<AddressProbe>(),
            width: width.get(),
        };
        let kernel = cached_kernel(&device, key, "roll_kernel", || {
            let source = roll_c_source(
                <u32 as DialectScalar<CudaC>>::PRELUDE,
                <u32 as DialectScalar<CudaC>>::TYPE_TOKEN,
            );
            roll_address_probe_source(&source)
        })
        .expect("compile roll address probe");
        let input = device.upload(&[0_u32]).expect("dummy input");
        assert_roll_address_contract(|meta| {
            let output = device
                .upload(&[0xdead_beefu32; 8])
                .expect("poison probe output");
            launch_roll(&device, &kernel, *meta, &input, &output, width).expect("launch probe");
            let mut actual = [0; 8];
            device
                .download(&output, &mut actual)
                .expect("download probe");
            actual
        });
    }

    // Distinct benchmark-only cache identities; no production selection.
    struct RollRankEightBench;
    struct RollRankBench<const N: usize>;

    #[test]
    #[ignore = "requires a selected GPU adapter; Criterion experiment"]
    fn criterion_roll_rank_specialization() {
        let device = CudaDevice::try_default().expect("benchmark requires a device");
        let mut criterion = criterion::Criterion::default().sample_size(30);
        for reversed in [false, true] {
            for log2_len in [8, 16, 20] {
                bench_roll_rank::<1>(&mut criterion, &device, log2_len, reversed);
                bench_roll_rank::<2>(&mut criterion, &device, log2_len, reversed);
                bench_roll_rank::<4>(&mut criterion, &device, log2_len, reversed);
                bench_roll_rank::<8>(&mut criterion, &device, log2_len, reversed);
            }
        }
        criterion.final_summary();
    }

    fn bench_roll_rank<const N: usize>(
        criterion: &mut criterion::Criterion,
        device: &CudaDevice,
        log2_len: usize,
        reversed: bool,
    ) {
        let (meta, host, expected) =
            hephaestus_conformance::roll::roll_rank_benchmark_fixture::<N>(log2_len, reversed);
        let len = host.len();
        let input = device.upload(&host).expect("upload");
        let width = BlockWidth::DEFAULT;
        let source = || {
            roll_c_source(
                <u32 as DialectScalar<CudaC>>::PRELUDE,
                <u32 as DialectScalar<CudaC>>::TYPE_TOKEN,
            )
        };
        let generic = cached_kernel(
            device,
            PipelineKey::Roll {
                scalar: TypeId::of::<RollRankEightBench>(),
                width: width.get(),
            },
            "roll_kernel",
            source,
        )
        .expect("compile generic benchmark kernel");
        let specialized = cached_kernel(
            device,
            PipelineKey::Roll {
                scalar: TypeId::of::<RollRankBench<N>>(),
                width: width.get(),
            },
            "roll_kernel",
            || {
                let source = source();
                let marker = "p >= 0";
                assert_eq!(source.matches(marker).count(), 1);
                source.replace(marker, &format!("p >= {}", 8 - N))
            },
        )
        .expect("compile specialized benchmark kernel");
        let mut group =
            criterion.benchmark_group(format!("cuda/roll/rank{N}/len{len}/rev{reversed}"));
        group.throughput(criterion::Throughput::Elements(len as u64));
        for (name, kernel) in [("rank8", &generic), ("specialized", &specialized)] {
            let output = device.upload(&vec![u32::MAX; len]).expect("output");
            launch_roll(device, kernel, meta, &input, &output, width).expect("warm launch");
            let mut actual = vec![0; len];
            device.download(&output, &mut actual).expect("readback");
            assert_eq!(actual, expected, "{name}: independent roll values");
            group.bench_function(name, |b| {
                b.iter(|| {
                    launch_roll(device, kernel, meta, &input, &output, width)
                        .expect("bench launch");
                    device.synchronize().expect("bench completion");
                });
            });
        }
        group.finish();
    }
}
