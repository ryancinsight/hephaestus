//! Independent scalar oracle shared by the strided and poison tests.
//! Resolve both inputs through the caller's checked layout for every tile.
//! Each output still visits k in ascending order at its original precision.

use std::ops::{AddAssign, Mul};

const EDGE: usize = 32;

pub(super) fn product<T>(
    [rows, inner, cols]: [usize; 3],
    left: impl Fn(usize, usize) -> f32,
    right: impl Fn(usize, usize) -> f32,
    mut emit: impl FnMut(usize, usize, T),
) where
    T: Copy + Default + From<f32> + AddAssign + Mul<Output = T>,
{
    for row in (0..rows).step_by(EDGE) {
        let height = EDGE.min(rows - row);
        for col in (0..cols).step_by(EDGE) {
            let width = EDGE.min(cols - col);
            let mut sums = [[T::default(); EDGE]; EDGE];
            let mut rhs = [T::default(); EDGE];
            for k in 0..inner {
                for (j, value) in rhs[..width].iter_mut().enumerate() {
                    *value = T::from(right(k, col + j));
                }
                for (i, line) in sums[..height].iter_mut().enumerate() {
                    let lhs = T::from(left(row + i, k));
                    for (sum, &value) in line[..width].iter_mut().zip(&rhs) {
                        *sum += lhs * value;
                    }
                }
            }
            for (i, line) in sums[..height].iter().enumerate() {
                for (j, &sum) in line[..width].iter().enumerate() {
                    emit(row + i, col + j, sum);
                }
            }
        }
    }
}

#[test]
fn tiled_oracle_matches_scalar_bits_at_edges() {
    for (rows, inner, cols) in [(31, 0, 33), (32, 17, 32), (33, 65, 63)] {
        let left = |i: usize, k: usize| (i + k * 3) as f32 / 17.0 - 4.0;
        let right = |k: usize, j: usize| (k * 2 + j) as f32 / 13.0 - 5.0;
        let mut seen = vec![false; rows * cols];
        product::<f32>([rows, inner, cols], left, right, |i, j, sum| {
            let mut scalar = 0.0_f32;
            for k in 0..inner {
                scalar += left(i, k) * right(k, j);
            }
            assert_eq!(sum.to_bits(), scalar.to_bits());
            assert!(!seen[i * cols + j]);
            seen[i * cols + j] = true;
        });
        assert!(seen.iter().all(|&v| v));
        product::<f64>([rows, inner, cols], left, right, |i, j, sum| {
            let mut scalar = 0.0_f64;
            for k in 0..inner {
                scalar += f64::from(left(i, k)) * f64::from(right(k, j));
            }
            assert_eq!(sum.to_bits(), scalar.to_bits());
            assert!(seen[i * cols + j]);
            seen[i * cols + j] = false;
        });
        assert!(seen.iter().all(|&v| !v));
    }
}
