//! ROCm instantiation of the shared dense-product conformance clauses.

use eunomia::NumericElement;
use hephaestus_conformance::{
    assert_dense_composition_contract, assert_dense_matrix_function_contract,
    assert_dense_product_contract, assert_empty_dense_product_contract,
};
use hephaestus_core::{ComputeDevice, DialectScalar, HephaestusError, HipC, Result, StridedView};
use hephaestus_rocm::{RocmDenseProductOps, RocmDevice, batched_matmul, matmul, matmul_into};
use leto::Layout;

#[test]
#[cfg_attr(
    not(all(feature = "rocm", target_os = "linux")),
    ignore = "requires native ROCm"
)]
fn rocm_satisfies_the_dense_product_contract() {
    let device = match RocmDevice::try_default() {
        Ok(device) => device,
        Err(error) if std::env::var_os("HEPHAESTUS_ROCM_REQUIRE_DEVICE").is_none() => {
            eprintln!("skip ROCm dense-product conformance: device unavailable ({error})");
            return;
        }
        Err(error) => panic!("ROCm dense-product conformance requires a physical device: {error}"),
    };
    assert_dense_product_contract(&device, &RocmDenseProductOps);
    assert_dense_composition_contract(&device, &RocmDenseProductOps);
    assert_dense_matrix_function_contract(&device, &RocmDenseProductOps);
}

#[test]
#[cfg_attr(
    not(all(feature = "rocm", target_os = "linux")),
    ignore = "requires native ROCm"
)]
fn rocm_empty_dense_products_write_zero_for_each_scalar() {
    let device = match RocmDevice::try_default() {
        Ok(device) => device,
        Err(HephaestusError::AdapterUnavailable { message })
            if std::env::var_os("HEPHAESTUS_ROCM_REQUIRE_DEVICE").is_none() =>
        {
            eprintln!("skip ROCm empty-product conformance: {message}");
            return;
        }
        Err(error) => panic!("ROCm empty-product conformance requires a physical device: {error}"),
    };
    for result in [
        empty_products::<f32>(&device),
        empty_products::<f64>(&device),
        empty_products::<i32>(&device),
        empty_products::<u32>(&device),
    ] {
        result.expect("ROCm empty-product contract");
    }
}

fn empty_products<T: NumericElement + DialectScalar<HipC>>(device: &RocmDevice) -> Result<()> {
    assert_empty_dense_product_contract::<_, _, T>(device, &RocmDenseProductOps)?;

    let lhs = device.alloc_zeroed::<T>(0)?;
    let rhs = device.alloc_zeroed::<T>(0)?;
    let left = Layout::c_contiguous([2, 0]).expect("empty lhs");
    let right = Layout::c_contiguous([0, 3]).expect("empty rhs");
    let left_batch = Layout::c_contiguous([1, 2, 0]).expect("empty broadcast batch");
    let right_batch = Layout::c_contiguous([2, 0, 3]).expect("empty batched rhs");

    let dense = matmul(
        device,
        StridedView::new(&lhs, &left),
        StridedView::new(&rhs, &right),
    )?;
    assert_eq!(device.download_owned(&dense)?, [T::ZERO; 6]);
    let batched = batched_matmul(
        device,
        StridedView::new(&lhs, &left_batch),
        StridedView::new(&rhs, &right_batch),
    )?;
    assert_eq!(device.download_owned(&batched)?, [T::ZERO; 12]);

    let sentinel = T::try_from_count(7).expect("sentinel fits");
    let overlap = Layout::try_new([2, 3], [1, 1], 0).expect("overlapping output view");
    let out = device.upload(&[sentinel; 4])?;
    let result = matmul_into(
        device,
        StridedView::new(&lhs, &left),
        StridedView::new(&rhs, &right),
        StridedView::new(&out, &overlap),
    );
    assert!(
        matches!(result, Err(HephaestusError::DispatchFailed { message })
        if message.contains("non-overlapping"))
    );
    assert_eq!(device.download_owned(&out)?, [sentinel; 4]);
    Ok(())
}
