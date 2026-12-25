//! Host instantiation of the shared embedding-gather conformance clauses.

use hephaestus_conformance::{
    assert_embedding_gather_contract, assert_embedding_gather_rejects_out_of_range_index,
    assert_embedding_scatter_add_accumulates_in_position_order,
    assert_embedding_scatter_add_contract, assert_embedding_scatter_add_rejects_out_of_range_index,
};
use hephaestus_core::{ComputeDevice, EmbeddingOps, HephaestusError};
use hephaestus_host::{HostDevice, HostEmbeddingOps};

#[test]
fn host_satisfies_the_embedding_gather_contract() {
    let device = HostDevice::new();
    assert_embedding_gather_contract(&device, &HostEmbeddingOps);
    assert_embedding_gather_rejects_out_of_range_index(&device, &HostEmbeddingOps);
    assert_embedding_scatter_add_contract(&device, &HostEmbeddingOps);
    assert_embedding_scatter_add_accumulates_in_position_order(&device, &HostEmbeddingOps);
    assert_embedding_scatter_add_rejects_out_of_range_index(&device, &HostEmbeddingOps);
}

#[test]
fn host_embedding_scatter_add_with_padding_skips_padding_row() {
    let device = HostDevice::new();
    let grad_table = device
        .upload(&[0.0_f32, 0.0, 0.0, 9.0, 8.0, 7.0, 1.0, 2.0, 3.0])
        .expect("upload grad_table");
    let indices = device.upload(&[0_u32, 1, 2, 1]).expect("upload indices");
    let grad_out = device
        .upload(&[
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ])
        .expect("upload grad_out");
    HostEmbeddingOps
        .scatter_add_into_with_padding(&device, &grad_table, 3, 3, &indices, &grad_out, Some(1))
        .expect("scatter_add_into_with_padding");
    let got = device.download_owned(&grad_table).expect("download");
    assert_eq!(got, vec![1.0, 2.0, 3.0, 9.0, 8.0, 7.0, 8.0, 10.0, 12.0]);
    assert!(matches!(
        HostEmbeddingOps.scatter_add_into_with_padding(
            &device,
            &grad_table,
            3,
            3,
            &indices,
            &grad_out,
            Some(3)
        ),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
}

#[test]
fn host_embedding_scatter_add_into_unchecked_matches_checked_and_ignores_oob() {
    let device = HostDevice::new();
    let grad_table = device
        .upload(&[0.0_f32, 0.0, 0.0, 9.0, 8.0, 7.0, 1.0, 2.0, 3.0])
        .expect("upload grad_table");
    let indices = device
        .upload(&[0_u32, 1, 2, 1, 99])
        .expect("upload indices");
    let grad_out = device
        .upload(&[
            1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 50.0, 60.0, 70.0,
        ])
        .expect("upload grad_out");
    HostEmbeddingOps
        .scatter_add_into_unchecked(&device, &grad_table, 3, 3, &indices, &grad_out, Some(1))
        .expect("scatter_add_into_unchecked");
    let got = device.download_owned(&grad_table).expect("download");
    assert_eq!(got, vec![1.0, 2.0, 3.0, 9.0, 8.0, 7.0, 8.0, 10.0, 12.0]);

    assert!(matches!(
        HostEmbeddingOps
            .scatter_add_into_unchecked(&device, &grad_out, 5, 3, &indices, &grad_out, None),
        Err(HephaestusError::DispatchFailed { .. })
    ));
    assert!(matches!(
        HostEmbeddingOps.scatter_add_into_unchecked(
            &device,
            &grad_table,
            3,
            3,
            &indices,
            &grad_out,
            Some(3)
        ),
        Err(HephaestusError::InvalidConfiguration { .. })
    ));
}
