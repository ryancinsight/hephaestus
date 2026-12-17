//! CUDA instantiation of the shared axis-reduction conformance clauses.
//!
//! The assertions live once in `hephaestus-conformance`, generic over
//! [`hephaestus_core::ComputeDevice`] and [`hephaestus_core::AxisReductionOps`];
//! this file only supplies the device and the backend's seam value. The clauses
//! cover `prod_axis_into` and `prepare_reduce_axis_into`, two of the six shared
//! entry points no backend exercised before `ATLAS-ARCH-001`.

#![cfg(feature = "cuda")]

use hephaestus_conformance::assert_axis_reduction_contract;
use hephaestus_core::{BlockWidth, ComputeDevice};
use hephaestus_cuda::{
    CudaAxisReductionOps, CudaDevice, StridedOperand, prepare_mean_axis_into, sum_axis_into,
};
use leto::Layout;

fn device() -> Option<CudaDevice> {
    match CudaDevice::try_default() {
        Ok(device) => Some(device),
        Err(error) if std::env::var_os("HEPHAESTUS_CUDA_REQUIRE_DEVICE").is_none() => {
            eprintln!("skip CUDA axis-reduction conformance: device unavailable ({error})");
            None
        }
        Err(error) => {
            panic!("CUDA axis-reduction conformance requires a physical device: {error}")
        }
    }
}

#[test]
fn cuda_satisfies_the_axis_reduction_contract() {
    let Some(device) = device() else { return };
    assert_axis_reduction_contract(&device, &CudaAxisReductionOps);
}

#[test]
fn cuda_long_sums_and_prepared_means_respect_strides_and_padding() {
    let Some(device) = device() else { return };

    for (lanes, axis) in [(513, 1), (131_075, 1), (8_195, 0)] {
        let (input_layout, output_layout) = if axis == 1 {
            (
                Layout::c_contiguous([3, lanes]).expect("contiguous input"),
                Layout::try_new([3, 1], [2, 0], 1).expect("padded output"),
            )
        } else {
            (
                Layout::try_new([lanes, 3], [-5, 1], (lanes - 1) * 5 + 1).expect("reversed input"),
                Layout::try_new([1, 3], [0, 2], 1).expect("padded output"),
            )
        };
        let index = |i, r| {
            let coordinates = if axis == 1 { [i, r] } else { [r, i] };
            input_layout.offset_of(coordinates).expect("index in input")
        };
        let mut host = vec![7.0f32; lanes * 5 + 4];
        for i in 0..3 {
            for r in 0..lanes {
                host[index(i, r)] = ((i + r) % 17) as f32 - 8.0;
            }
        }
        host[index(1, 1)] = f32::NAN;
        host[index(2, lanes - 1)] = f32::INFINITY;

        let source = device.upload(&host).expect("upload");
        let destination = device.upload(&[-19.0f32; 7]).expect("output storage");
        let input = StridedOperand {
            buffer: &source,
            layout: &input_layout,
        };
        let output = StridedOperand {
            buffer: &destination,
            layout: &output_layout,
        };
        let width = BlockWidth::DEFAULT;
        let expected_sum: f32 = (0..lanes).map(|r| host[index(0, r)]).sum();
        let check = |finite| {
            let mut readback = [0.0; 7];
            device
                .download(&destination, &mut readback)
                .expect("readback");
            assert_eq!(readback[1], finite);
            assert!(readback[3].is_nan());
            assert_eq!(readback[5], f32::INFINITY);
            for padding in [0, 2, 4, 6] {
                assert_eq!(readback[padding], -19.0);
            }
        };
        sum_axis_into(&device, input, axis, output, width).expect("sum");
        check(expected_sum);

        let prepared = prepare_mean_axis_into(&device, input, axis, output, width).expect("mean");
        prepared.dispatch(&device).expect("first mean");
        check(expected_sum / lanes as f32);
        let changed = index(0, lanes - 1);
        device
            .write_sub_buffer(&source, changed, &[host[changed] + 32.0])
            .expect("write input");
        prepared.dispatch(&device).expect("mean with changed input");
        check((expected_sum + 32.0) / lanes as f32);
    }
}
