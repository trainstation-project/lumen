//! A TPU kernel's estimated time, for passes choosing between graph shapes (fusing work into a kernel or running it
//! alone): a fixed launch cost plus its HBM traffic at the measured bandwidth. Measured on a v6e with standalone
//! float32-to-bfloat16 casts of 0.05 to 50 MB: about 1.4 µs plus bytes at 1.0 to 1.45 TB/s (narrow tensors at the low
//! end). It only compares shapes of the graph; each kernel still picks its own blocks (TPU kernels aren't autotuned).

use crate::DType;
use crate::graph::{Primitive, TensorType};

/// Rows of the output a matmul block covers at most (`dot_general::tpu::caps`' M cap).
const BLOCK_M: usize = 2048;

/// Columns of the output a matmul block covers at most (`dot_general::tpu::caps`' N cap).
const BLOCK_N: usize = 1024;

/// Microseconds a kernel launch costs before it moves any bytes.
pub(crate) const LAUNCH_US: f64 = 1.4;

/// Bytes of HBM traffic a microsecond (1.2 TB/s, between the narrow and wide tensors measured).
pub(crate) const BYTES_PER_US: f64 = 1.2e6;

/// Microseconds `bytes` of HBM traffic take.
pub(crate) fn moving(bytes: usize) -> f64 {
    bytes as f64 / BYTES_PER_US
}

/// Bytes of a `t`-shaped value stored as `dtype` (its tiled layout's, so padding counts).
pub(crate) fn bytes(t: &TensorType, dtype: DType) -> usize {
    crate::device::tpu::layout::bytes(dtype, &t.shape).unwrap_or(t.numel() * dtype.size_of())
}

/// How many times the TPU matmul `dot` (of `lhs` and `rhs`) fetches each block of operand `k`: once per block of the
/// other operand's free dims, which its blocks step through.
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

/// Microseconds saved by casting `operand` (stored as `stored`, read as its own dtype) in the prologue of each matmul
/// reading it, rather than in a kernel of its own: `reads[d]` is how many times matmul `d` fetches each of its
/// blocks. Alone, the cast launches, reads `stored` and writes the narrow copy, which each matmul then reads; fused,
/// each matmul reads `stored` instead. Positive when fusing is cheaper.
pub(crate) fn prologue_saves(operand: &TensorType, stored: DType, reads: &[usize]) -> f64 {
    let (wide, narrow) = (bytes(operand, stored), bytes(operand, operand.dtype));
    let fetched: usize = reads.iter().sum();
    let alone = LAUNCH_US + moving(wide + narrow) + moving(fetched * narrow);
    let fused = moving(fetched * wide);
    alone - fused
}

#[cfg(test)]
mod tests {
    use super::prologue_saves;
    use crate::DType;
    use crate::graph::TensorType;

    /// A weight read once by each of two matmuls is cheaper cast in their prologues; one each matmul re-reads in many
    /// row blocks is cheaper cast once.
    #[test]
    fn a_cast_fuses_when_its_matmuls_read_it_few_times() {
        let w = TensorType::new(DType::BF16, &[640, 640]);

        assert!(prologue_saves(&w, DType::F32, &[1, 1]) > 0.0);
        assert!(prologue_saves(&w, DType::F32, &[8, 8]) < 0.0);
    }
}
