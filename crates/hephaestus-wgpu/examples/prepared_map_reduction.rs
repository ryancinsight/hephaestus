//! Reuse fixed WGPU resources for repeated dot and L2-norm dispatch.

use hephaestus_wgpu::{
    ComputeDevice, HephaestusError, StridedOperand, WgpuDevice, prepare_dot, prepare_norm_l2,
};
use leto::Layout;

fn main() -> hephaestus_wgpu::Result<()> {
    let device = match WgpuDevice::try_default("prepared-map-reduction-example") {
        Ok(device) => device,
        Err(HephaestusError::AdapterUnavailable { .. })
            if std::env::var_os("HEPHAESTUS_WGPU_REQUIRE_DEVICE").is_none() =>
        {
            println!("no WGPU adapter available; example skipped");
            return Ok(());
        }
        Err(error) => return Err(error),
    };

    for (length, root_length) in [(0, 0.0), (4, 2.0), (1024, 32.0)] {
        verify_prepared(&device, length, root_length)?;
    }
    Ok(())
}

fn verify_prepared(
    device: &WgpuDevice,
    length: usize,
    root_length: f32,
) -> hephaestus_wgpu::Result<()> {
    let layout = Layout::c_contiguous([length]).expect("invariant: probe shape is valid");
    let mut host = vec![3.0f32; length];
    let lhs = device.upload(&host)?;
    let rhs = device.upload(&vec![2.0f32; length])?;
    let lhs_view = StridedOperand {
        buffer: &lhs,
        layout: &layout,
    };
    let rhs_view = StridedOperand {
        buffer: &rhs,
        layout: &layout,
    };

    let dot = prepare_dot(device, lhs_view, rhs_view)?;
    let norm = prepare_norm_l2(device, lhs_view)?;
    let original_output = norm.output().raw().clone();
    for value in [3.0, 4.0] {
        if length == 0 {
            device.write_buffer(norm.output(), &[value])?;
        } else {
            host.fill(value);
            device.write_buffer(&lhs, &host)?;
        }
        dot.dispatch(device)?;
        norm.dispatch(device)?;
        let mut dot_value = [0.0f32; 1];
        let mut norm_value = [0.0f32; 1];
        device.download(dot.output(), &mut dot_value)?;
        device.download(norm.output(), &mut norm_value)?;
        assert_eq!(dot_value, [value * 2.0 * length as f32]);
        assert_eq!(norm_value, [value * root_length]);
        assert_eq!(norm.output().raw(), &original_output);
    }
    println!("prepared dot and L2 norm verified for {length} values");
    Ok(())
}
