//! WGPU implementation of [`hephaestus_core::RollOps`].
//!
//! One packed-metadata kernel serves every rank up to
//! [`MAX_STRIDED_RANK`](crate::application::strided::MAX_STRIDED_RANK): one
//! thread per output cell decodes its coordinate, moves each rolled lane
//! back by its effective shift modulo the extent, and copies the addressed
//! input cell. Rolls along distinct dims commute and rolls along one dim
//! add, so the host folds every `(shift, dim)` pair into one effective
//! per-axis displacement before dispatch — duplicate dims compose by
//! summation, and arbitrarily large or negative shifts reduce once, in
//! exact integer arithmetic, rather than per thread.

use std::any::TypeId;

use eunomia::Pod;
use hephaestus_core::domain::roll::RollDeviceMeta;
use hephaestus_core::{
    BlockWidth, DialectScalar, HephaestusError, Result, RollOps, StridedView, Wgsl, map_layout_err,
};

use crate::application::bindings::BindGroupEntries;
use crate::application::pipeline::{cached_pipeline, encode_compute_pass, workgroups};
use crate::infrastructure::buffer::WgpuBuffer;
use crate::infrastructure::device::WgpuDevice;

const WGSL_ROLL_META: &str = r"struct RollDeviceMeta {
    shape: array<vec4<u32>, 2>,
    input_strides: array<vec4<u32>, 2>,
    output_strides: array<vec4<u32>, 2>,
    back_shifts: array<vec4<u32>, 2>,
    offsets: vec4<u32>,
}
";

fn roll_shader<T: DialectScalar<Wgsl>>(width: BlockWidth) -> String {
    format!(
        r#"{meta}
@group(0) @binding(0) var<uniform> rmeta: RollDeviceMeta;
@group(0) @binding(1) var<storage, read> input: array<{ty}>;
@group(0) @binding(2) var<storage, read_write> out: array<{ty}>;

@compute @workgroup_size({wg})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= rmeta.offsets.z) {{
        return;
    }}
    var rem = i;
    var in_off = rmeta.offsets.x;
    var out_off = rmeta.offsets.y;
    let reversed = rmeta.offsets.w;
    for (var axis = 8u; axis > 0u; axis -= 1u) {{
        let p = axis - 1u;
        let group = p / 4u;
        let lane = p % 4u;
        let extent = rmeta.shape[group][lane];
        let c = rem % extent;
        rem = rem / extent;
        // Input and output share shape, so the output extent is the roll
        // modulus; the back-shift is already reduced below it.
        let back = rmeta.back_shifts[group][lane];
        var src_c: u32;
        if (c >= back) {{
            src_c = c - back;
        }} else {{
            src_c = extent - (back - c);
        }}
        let in_c = select(src_c, extent - 1u - src_c, (reversed & (1u << p)) != 0u);
        let out_c = select(c, extent - 1u - c, (reversed & (1u << (p + 8u))) != 0u);
        in_off += in_c * rmeta.input_strides[group][lane];
        out_off += out_c * rmeta.output_strides[group][lane];
    }}
    out[out_off] = input[in_off];
}}
"#,
        meta = WGSL_ROLL_META,
        ty = T::TYPE_TOKEN,
        wg = width.get(),
    )
}

struct RollKernel;

/// WGPU device marker implementing [`hephaestus_core::RollOps`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WgpuRollOps;

impl<T> RollOps<WgpuDevice, T> for WgpuRollOps
where
    T: DialectScalar<Wgsl> + Pod,
{
    fn roll_into<const N: usize>(
        &self,
        device: &WgpuDevice,
        input: StridedView<'_, WgpuBuffer<T>, N>,
        shifts: &[isize],
        dims: &[usize],
        output: StridedView<'_, WgpuBuffer<T>, N>,
    ) -> Result<()> {
        roll_into::<T, N>(device, input, shifts, dims, output, BlockWidth::DEFAULT)
    }
}

/// Write `input` circularly shifted by `shifts[k]` along `dims[k]` at a
/// caller-selected [`BlockWidth`].
///
/// # Errors
///
/// Returns a typed dispatch error when `shifts` and `dims` disagree in
/// length, a dim is out of range, the output shape is not the input shape,
/// the output buffer aliases the input buffer, a layout is unsupported,
/// or the backend dispatch fails.
pub fn roll_into<T, const N: usize>(
    device: &WgpuDevice,
    input: StridedView<'_, WgpuBuffer<T>, N>,
    shifts: &[isize],
    dims: &[usize],
    output: StridedView<'_, WgpuBuffer<T>, N>,
    block_width: BlockWidth,
) -> Result<()>
where
    T: DialectScalar<Wgsl> + Pod,
{
    let in_layout = input.layout;
    let out_layout = output.layout;
    let meta = RollDeviceMeta::plan(in_layout, out_layout, shifts, dims)?;
    in_layout
        .validate_storage_len(input.buffer.len)
        .map_err(map_layout_err)?;
    out_layout
        .validate_storage_len(output.buffer.len)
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
    let pipeline = cached_pipeline(
        device,
        (
            TypeId::of::<RollKernel>(),
            TypeId::of::<T>(),
            block_width.get(),
        ),
        "hephaestus-roll",
        || roll_shader::<T>(block_width),
    );
    dispatch_roll(
        device,
        &pipeline,
        &meta,
        input.buffer,
        output.buffer,
        block_width,
    )
}

fn dispatch_roll<T: Pod>(
    device: &WgpuDevice,
    pipeline: &wgpu::ComputePipeline,
    meta: &RollDeviceMeta,
    input: &WgpuBuffer<T>,
    output: &WgpuBuffer<T>,
    block_width: BlockWidth,
) -> Result<()> {
    let groups = workgroups(meta.dispatch_len() as usize, block_width)?;
    let meta_buffer = device.get_uniform_buffer(WgpuDevice::byte_size::<RollDeviceMeta>(1)?)?;
    device
        .queue()
        .write_buffer(&meta_buffer, 0, eunomia::layout::bytes_of(meta));

    let mut entries = BindGroupEntries::with_capacity(3);
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: meta_buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 1,
        resource: input.buffer.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 2,
        resource: output.buffer.as_entire_binding(),
    });
    let bind_group = device
        .inner()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hephaestus-roll"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });

    let mut encoder = device
        .inner()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("hephaestus-roll"),
        });
    encode_compute_pass(
        &mut encoder,
        pipeline,
        &bind_group,
        groups,
        "hephaestus-roll",
    );
    device.queue().submit(Some(encoder.finish()));
    Ok(())
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use hephaestus_conformance::roll::{assert_roll_address_contract, roll_address_probe_source};
    use hephaestus_core::ComputeDevice;

    struct AddressProbe;

    #[test]
    fn roll_preserves_unsigned_physical_addresses() {
        let require_metal = std::env::var_os("HEPHAESTUS_METAL_REQUIRE_DEVICE").is_some();
        let acquired = if require_metal {
            WgpuDevice::try_metal("roll address probe")
        } else {
            WgpuDevice::try_default("roll address probe")
        };
        let device = match acquired {
            Ok(device) => device,
            Err(error @ HephaestusError::AdapterUnavailable { .. })
                if !require_metal
                    && std::env::var_os("HEPHAESTUS_WGPU_REQUIRE_DEVICE").is_none() =>
            {
                eprintln!("skip roll address probe: {error}");
                return;
            }
            Err(error) => panic!("roll address probe requires a device: {error}"),
        };
        let width = BlockWidth::DEFAULT;
        let pipeline = cached_pipeline(
            &device,
            (
                TypeId::of::<AddressProbe>(),
                TypeId::of::<u32>(),
                width.get(),
            ),
            "roll address probe",
            || roll_address_probe_source(&roll_shader::<u32>(width)),
        );
        let input = device.upload(&[0_u32]).expect("dummy input");
        assert_roll_address_contract(|meta| {
            let output = device
                .upload(&[0xdead_beefu32; 8])
                .expect("poison probe output");
            dispatch_roll(&device, &pipeline, meta, &input, &output, width)
                .expect("dispatch probe");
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
        let device = if std::env::var_os("HEPHAESTUS_METAL_REQUIRE_DEVICE").is_some() {
            WgpuDevice::try_metal("roll rank benchmark")
        } else {
            WgpuDevice::try_default("roll rank benchmark")
        }
        .expect("benchmark requires a device");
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
        device: &WgpuDevice,
        log2_len: usize,
        reversed: bool,
    ) {
        let (meta, host, expected) =
            hephaestus_conformance::roll::roll_rank_benchmark_fixture::<N>(log2_len, reversed);
        let len = host.len();
        let input = device.upload(&host).expect("upload");
        let width = BlockWidth::DEFAULT;
        let generic = cached_pipeline(
            device,
            (
                TypeId::of::<RollRankEightBench>(),
                TypeId::of::<u32>(),
                width.get(),
            ),
            "roll rank-eight benchmark",
            || roll_shader::<u32>(width),
        );
        let specialized = cached_pipeline(
            device,
            (
                TypeId::of::<RollRankBench<N>>(),
                TypeId::of::<u32>(),
                width.get(),
            ),
            "roll rank-specialized benchmark",
            || {
                let source = roll_shader::<u32>(width);
                let marker = "axis > 0u";
                assert_eq!(source.matches(marker).count(), 1);
                source.replace(marker, &format!("axis > {}u", 8 - N))
            },
        );
        let mut group =
            criterion.benchmark_group(format!("wgpu/roll/rank{N}/len{len}/rev{reversed}"));
        group.throughput(criterion::Throughput::Elements(len as u64));
        for (name, kernel) in [("rank8", &generic), ("specialized", &specialized)] {
            let output = device.upload(&vec![u32::MAX; len]).expect("output");
            dispatch_roll(device, kernel, &meta, &input, &output, width).expect("warm launch");
            let mut actual = vec![0; len];
            device.download(&output, &mut actual).expect("readback");
            assert_eq!(actual, expected, "{name}: independent roll values");
            group.bench_function(name, |b| {
                b.iter(|| {
                    dispatch_roll(device, kernel, &meta, &input, &output, width)
                        .expect("bench launch");
                    device.synchronize().expect("bench completion");
                });
            });
        }
        group.finish();
    }
}
