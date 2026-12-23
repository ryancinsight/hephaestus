//! Device-neutral fused LLM kernel seams: RMS normalization, NeoX
//! half-rotated rotary positional embeddings (RoPE), and SwiGLU.
//!
//! All three seams accept `f32` and `eunomia::F16` on GPU backends with `f32`
//! internal accumulation and math so precision matches host references without
//! `f16` overflow.

use eunomia::Pod;

use crate::domain::device::ComputeDevice;
use crate::domain::error::{HephaestusError, Result};

/// Device-neutral fused RMS normalization seam.
///
/// Computes `out[r, d] = x[r, d] * rsqrt(mean(x[r, :]^2) + eps) * weight[d]`
/// for every row `r in 0..rows` and column `d in 0..hidden`.
pub trait RmsNormOps<D: ComputeDevice, T: Pod> {
    /// Normalize rows of `x` (`[rows, hidden]`) using `weight` (`[hidden]`)
    /// into `out` (`[rows, hidden]`). In-place execution (`x` aliasing `out`)
    /// is supported.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when buffer lengths
    /// disagree with `(rows, hidden)` or when `eps` is negative or non-finite,
    /// or a backend dispatch error on submission failure.
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        weight: &D::Buffer<T>,
        out: &D::Buffer<T>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()>;
}

/// Device-neutral NeoX half-rotated rotary positional embedding seam.
///
/// For `[batch, heads, seq_len, head_dim]` with `half = head_dim / 2`, pairs
/// `(d, d + half)` at sequence position `pos = pos_offset + s` are rotated by
/// `(cos[pos, d], sin[pos, d])`.
pub trait RotaryEmbeddingOps<D: ComputeDevice, T: Pod> {
    /// Apply NeoX half-rotated RoPE to `x` (`[batch, heads, seq_len, head_dim]`)
    /// writing into `out` of the same shape. In-place execution (`x` aliasing
    /// `out`) is supported.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when `head_dim` is odd
    /// or when buffer lengths disagree with the declared shape, or a backend
    /// dispatch error on submission failure.
    #[allow(clippy::too_many_arguments)]
    fn rope_into(
        &self,
        device: &D,
        x: &D::Buffer<T>,
        cos: &D::Buffer<T>,
        sin: &D::Buffer<T>,
        out: &D::Buffer<T>,
        batch: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Result<()>;
}

/// Device-neutral fused SwiGLU activation seam.
///
/// Computes `out[i] = silu(gate[i]) * up[i]` for `i in 0..len`.
pub trait SwiGluOps<D: ComputeDevice, T: Pod> {
    /// Compute fused SwiGLU over `len` elements of `gate` and `up`, writing
    /// into `out`. In-place execution (`out` aliasing `gate` or `up`) is
    /// supported.
    ///
    /// # Errors
    ///
    /// Returns [`HephaestusError::InvalidConfiguration`] when any buffer length
    /// does not match `len`, or a backend dispatch error on submission failure.
    fn swiglu_into(
        &self,
        device: &D,
        gate: &D::Buffer<T>,
        up: &D::Buffer<T>,
        out: &D::Buffer<T>,
        len: usize,
    ) -> Result<()>;
}

/// Validate [`RmsNormOps::rms_norm_into`] buffer lengths and `eps`.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] on shape overflow,
/// length mismatch, or invalid `eps`.
pub fn validate_rms_norm_shape(
    x_len: usize,
    weight_len: usize,
    out_len: usize,
    rows: usize,
    hidden: usize,
    eps: f32,
) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("rms_norm eps must be finite and non-negative, got {eps}"),
        });
    }
    let expected =
        rows.checked_mul(hidden)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rms_norm rows * hidden overflows usize".to_string(),
            })?;
    if x_len != expected || out_len != expected || weight_len != hidden {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rms_norm shape mismatch: rows={rows}, hidden={hidden}, \
                 x_len={x_len}, weight_len={weight_len}, out_len={out_len}"
            ),
        });
    }
    Ok(())
}

/// Validate [`RotaryEmbeddingOps::rope_into`] buffer lengths and dimensions,
/// returning total `(b, h, s, d)` rotation pairs.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when `head_dim` is odd,
/// sizes overflow, or any buffer length is incompatible.
#[allow(clippy::too_many_arguments)]
pub fn validate_rope_shape(
    x_len: usize,
    cos_len: usize,
    sin_len: usize,
    out_len: usize,
    batch: usize,
    heads: usize,
    seq_len: usize,
    head_dim: usize,
    pos_offset: usize,
) -> Result<usize> {
    if !head_dim.is_multiple_of(2) {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!("rope head_dim must be even, got {head_dim}"),
        });
    }
    let half = head_dim / 2;
    let total_pairs = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .and_then(|v| v.checked_mul(half))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "rope tensor dimensions overflow usize".to_string(),
        })?;
    let expected_x =
        total_pairs
            .checked_mul(2)
            .ok_or_else(|| HephaestusError::InvalidConfiguration {
                message: "rope element count overflows usize".to_string(),
            })?;
    if x_len != expected_x || out_len != expected_x {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rope x/out length mismatch: expected {expected_x}, got x={x_len}, out={out_len}"
            ),
        });
    }
    let min_table = pos_offset
        .checked_add(seq_len)
        .and_then(|end| end.checked_mul(half))
        .ok_or_else(|| HephaestusError::InvalidConfiguration {
            message: "rope cos/sin table extent overflows usize".to_string(),
        })?;
    if cos_len != sin_len || cos_len < min_table {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "rope cos/sin length mismatch: require equal lengths >= {min_table}, \
                 got cos={cos_len}, sin={sin_len}"
            ),
        });
    }
    Ok(total_pairs)
}

/// Validate [`SwiGluOps::swiglu_into`] buffer lengths.
///
/// # Errors
///
/// Returns [`HephaestusError::InvalidConfiguration`] when any buffer length
/// disagrees with `len`.
pub fn validate_swiglu_shape(
    gate_len: usize,
    up_len: usize,
    out_len: usize,
    len: usize,
) -> Result<()> {
    if gate_len != len || up_len != len || out_len != len {
        return Err(HephaestusError::InvalidConfiguration {
            message: format!(
                "swiglu length mismatch: len={len}, gate={gate_len}, up={up_len}, out={out_len}"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_validators_accept_valid_and_reject_bad_inputs() {
        assert!(validate_rms_norm_shape(16, 8, 16, 2, 8, 1e-5).is_ok());
        assert!(validate_rms_norm_shape(16, 8, 16, 2, 8, -1.0).is_err());
        assert!(validate_rms_norm_shape(16, 8, 16, 2, 8, f32::NAN).is_err());
        assert!(validate_rms_norm_shape(15, 8, 16, 2, 8, 1e-5).is_err());

        assert_eq!(
            validate_rope_shape(32, 24, 24, 32, 2, 2, 2, 4, 4).expect("valid rope"),
            16
        );
        assert!(validate_rope_shape(24, 12, 12, 24, 2, 2, 2, 3, 0).is_err());
        assert!(validate_rope_shape(32, 8, 8, 32, 2, 2, 2, 4, 4).is_err());
        assert!(validate_rope_shape(32, 24, 20, 32, 2, 2, 2, 4, 4).is_err());

        assert!(validate_swiglu_shape(12, 12, 12, 12).is_ok());
        assert!(validate_swiglu_shape(12, 11, 12, 12).is_err());
    }
}
