//! Host instantiation of the shared triangular-masking conformance clause.

use hephaestus_conformance::{assert_triangular_contract, assert_triangular_strided_contract};
use hephaestus_host::{HostDevice, HostTriangularOps};

#[test]
fn host_satisfies_the_triangular_contract() {
    assert_triangular_contract(&HostDevice::new(), &HostTriangularOps);
    assert_triangular_strided_contract::<_, _, i32>(&HostDevice::new(), &HostTriangularOps);
    assert_triangular_strided_contract::<_, _, f32>(&HostDevice::new(), &HostTriangularOps);
    assert_triangular_strided_contract::<_, _, f64>(&HostDevice::new(), &HostTriangularOps);
}
