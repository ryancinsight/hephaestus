//! Metal instantiation of the shared embedding-gather conformance clauses.

#![cfg(target_os = "macos")]
use hephaestus_conformance::{
    assert_embedding_gather_contract, assert_embedding_gather_rejects_out_of_range_index,
    assert_embedding_scatter_add_accumulates_in_position_order,
    assert_embedding_scatter_add_contract, assert_embedding_scatter_add_rejects_out_of_range_index,
};
use hephaestus_core::{
    ComputeDevice, ComputeDeviceAcquisition, DeviceFeature, DevicePreference, EmbeddingOps,
    HephaestusError,
};
use hephaestus_metal::{MetalDevice, MetalEmbeddingOps};

#[test]
fn metal_satisfies_the_embedding_contracts() {
    let device =
        MetalDevice::try_default().expect("Metal embedding conformance requires a physical device");
    let ops = MetalEmbeddingOps::default();
    assert_embedding_gather_contract(&device, &ops);
    assert_embedding_gather_rejects_out_of_range_index(&device, &ops);
    assert_embedding_scatter_add_contract(&device, &ops);
    assert_embedding_scatter_add_accumulates_in_position_order(&device, &ops);
    assert_embedding_scatter_add_rejects_out_of_range_index(&device, &ops);
}

#[test]
fn metal_embedding_scatter_add_with_padding_f32_and_f16() {
    let base = MetalDevice::try_default()
        .expect("Metal embedding padding test requires a physical device");
    let limits = base.wgpu_device().device_limits();
    let device = MetalDevice::try_acquire_device(
        "hephaestus-metal-embedding-f16",
        DevicePreference::HighPerformance,
        &[DeviceFeature::ShaderF16],
        limits,
    )
    .expect("Metal ShaderF16 device acquisition");
    let ops = MetalEmbeddingOps::default();

    // f32 scatter_add_into_with_padding with odd embedding_dim = 3 and padding_idx = Some(1)
    let grad_table = device
        .upload(&[
            10.0_f32, 20.0, 30.0, 99.0, 98.0, 97.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0,
        ])
        .expect("upload f32 grad_table");
    let indices = device.upload(&[0_u32, 1, 2, 1, 0]).expect("upload indices");
    let grad_out = device
        .upload(&[
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ])
        .expect("upload f32 grad_out");
    ops.scatter_add_into_with_padding(&device, &grad_table, 4, 3, &indices, &grad_out, Some(1))
        .expect("f32 scatter_add_into_with_padding");
    let got = device.download_owned(&grad_table).expect("download f32");
    assert_eq!(
        got,
        vec![
            24.0_f32, 36.0, 48.0, 99.0, 98.0, 97.0, 7.0, 8.0, 9.0, 1.0, 2.0, 3.0
        ]
    );

    // Out-of-range padding_idx rejected
    assert!(matches!(
        ops.scatter_add_into_with_padding(&device, &grad_table, 4, 3, &indices, &grad_out, Some(4)),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));

    // Out-of-range index still rejected even when padding_idx is set
    let bad_indices = device.upload(&[1_u32, 4]).expect("upload bad indices");
    let bad_grad_out = device.alloc_zeroed::<f32>(6).expect("alloc bad grad_out");
    assert!(matches!(
        ops.scatter_add_into_with_padding(
            &device,
            &grad_table,
            4,
            3,
            &bad_indices,
            &bad_grad_out,
            Some(1)
        ),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));

    if !device
        .wgpu_device()
        .supports_device_feature(DeviceFeature::ShaderF16)
    {
        return;
    }

    // eunomia::F16 gather and scatter_add_into_with_padding with odd embedding_dim = 3
    let f16_table_host = [
        eunomia::F16::from_bits(0x3C00), // 1.0
        eunomia::F16::from_bits(0x4000), // 2.0
        eunomia::F16::from_bits(0x4200), // 3.0
        eunomia::F16::from_bits(0x4400), // 4.0
        eunomia::F16::from_bits(0x4500), // 5.0
        eunomia::F16::from_bits(0x4600), // 6.0
        eunomia::F16::from_bits(0x4700), // 7.0
        eunomia::F16::from_bits(0x4800), // 8.0
        eunomia::F16::from_bits(0x4880), // 9.0
    ];
    let f16_table = device.upload(&f16_table_host).expect("upload f16 table");
    let f16_indices = device
        .upload(&[2_u32, 1, 0, 1])
        .expect("upload f16 indices");
    let f16_gathered = device
        .alloc_zeroed::<eunomia::F16>(12)
        .expect("alloc f16 output");
    ops.gather_into(&device, &f16_table, 3, 3, &f16_indices, &f16_gathered)
        .expect("f16 gather_into");
    let f16_gathered_host = device.download_owned(&f16_gathered).expect("download f16");
    assert_eq!(
        f16_gathered_host
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        vec![
            0x4700, 0x4800, 0x4880, 0x4400, 0x4500, 0x4600, 0x3C00, 0x4000, 0x4200, 0x4400, 0x4500,
            0x4600
        ]
    );

    let f16_grad_table = device
        .upload(&[eunomia::F16::ZERO; 9])
        .expect("upload f16 grad_table");
    let f16_grad_out = device
        .upload(&[
            eunomia::F16::from_bits(0x3C00), // row 2: 1.0
            eunomia::F16::from_bits(0x4000), // 2.0
            eunomia::F16::from_bits(0x4200), // 3.0
            eunomia::F16::from_bits(0x4400), // row 1 (padded): 4.0
            eunomia::F16::from_bits(0x4500), // 5.0
            eunomia::F16::from_bits(0x4600), // 6.0
            eunomia::F16::from_bits(0x3800), // row 0: 0.5
            eunomia::F16::from_bits(0x3C00), // 1.0
            eunomia::F16::from_bits(0x3E00), // 1.5
            eunomia::F16::from_bits(0x4700), // row 1 (padded): 7.0
            eunomia::F16::from_bits(0x4800), // 8.0
            eunomia::F16::from_bits(0x4880), // 9.0
        ])
        .expect("upload f16 grad_out");
    ops.scatter_add_into_with_padding(
        &device,
        &f16_grad_table,
        3,
        3,
        &f16_indices,
        &f16_grad_out,
        Some(1),
    )
    .expect("f16 scatter_add_into_with_padding");
    let f16_grad_got = device
        .download_owned(&f16_grad_table)
        .expect("download f16 grad_table");
    assert_eq!(
        f16_grad_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        vec![
            0x3800, 0x3C00, 0x3E00, // row 0: 0.5, 1.0, 1.5
            0x0000, 0x0000, 0x0000, // row 1 (padding_idx): untouched 0.0
            0x3C00, 0x4000, 0x4200, // row 2: 1.0, 2.0, 3.0
        ]
    );

    // Unchecked scatter_add parity (f32 and F16, duplicate indices, padding_idx, silent OOB)
    let f32_unchecked_tbl = device
        .upload(&[
            10.0_f32, 20.0, 30.0, 99.0, 98.0, 97.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0,
        ])
        .expect("upload f32 unchecked tbl");
    ops.scatter_add_into_unchecked(
        &device,
        &f32_unchecked_tbl,
        4,
        3,
        &indices,
        &grad_out,
        Some(1),
    )
    .expect("f32 scatter_add_into_unchecked");
    assert_eq!(
        device
            .download_owned(&f32_unchecked_tbl)
            .expect("download f32 unchecked"),
        got
    );

    let oob_tbl = device.upload(&[2.0_f32; 12]).expect("upload oob tbl");
    ops.scatter_add_into_unchecked(
        &device,
        &oob_tbl,
        4,
        3,
        &bad_indices,
        &bad_grad_out,
        Some(1),
    )
    .expect("metal unchecked scatter_add silent OOB no-op");
    assert_eq!(
        device.download_owned(&oob_tbl).expect("dl oob tbl"),
        vec![2.0_f32; 12]
    );

    let f16_unchecked_tbl = device
        .upload(&[eunomia::F16::ZERO; 9])
        .expect("upload f16 unchecked tbl");
    ops.scatter_add_into_unchecked(
        &device,
        &f16_unchecked_tbl,
        3,
        3,
        &f16_indices,
        &f16_grad_out,
        Some(1),
    )
    .expect("f16 scatter_add_into_unchecked");
    assert_eq!(
        device
            .download_owned(&f16_unchecked_tbl)
            .expect("dl f16 unchecked")
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        f16_grad_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}
