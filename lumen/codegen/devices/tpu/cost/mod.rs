//! Estimated TPU kernel time (launch + HBM traffic) for graph-shape decisions; not used for block selection.

use crate::DType;
use crate::graph::{Primitive, TensorType};

const BLOCK_M: usize = 2048;
const BLOCK_N: usize = 1024;

pub(crate) fn moving(bytes: usize) -> f64 {
    bytes as f64 / crate::device::tpu::chip::chip().bytes_per_us
}

pub(crate) fn bytes(t: &TensorType, dtype: DType) -> usize {
    crate::device::tpu::layout::bytes(dtype, &t.shape).unwrap_or(t.numel() * dtype.size_of())
}

/// Times the matmul fetches each block of operand `k` (once per block of the other operand's free dims).
pub(crate) fn fetches(dot: &Primitive, [lhs, rhs]: [&TensorType; 2], k: usize) -> usize {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        rhs_batch,
        ..
    } = dot
    else {
        unreachable!("a dot_general")
    };

    let free = |t: &TensorType, contracting: &[usize], batch: &[usize]| -> usize {
        (0..t.shape.len())
            .filter(|d| !contracting.contains(d) && !batch.contains(d))
            .map(|d| t.shape[d])
            .product()
    };

    match k {
        0 => free(rhs, rhs_contracting, rhs_batch).div_ceil(BLOCK_N),
        _ => free(lhs, lhs_contracting, lhs_batch).div_ceil(BLOCK_M),
    }
}

/// Positive when casting `operand` in each matmul's prologue saves time over a separate cast kernel.
pub(crate) fn prologue_saves(operand: &TensorType, stored: DType, reads: &[usize]) -> f64 {
    let (wide, narrow) = (bytes(operand, stored), bytes(operand, operand.dtype));
    let fetched: usize = reads.iter().sum();
    let alone = crate::device::tpu::chip::chip().launch_us
        + moving(wide + narrow)
        + moving(fetched * narrow);
    let fused = moving(fetched * wide);
    alone - fused
}

#[cfg(test)]
mod tests;
