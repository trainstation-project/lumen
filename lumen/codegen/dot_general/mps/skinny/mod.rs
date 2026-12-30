mod config;

pub(crate) use config::*;

use super::plan_matmul;
use crate::graph::{Primitive, TensorType};
use crate::tensor::contiguous_strides;

const SKINNY_ROWS: usize = 32;
const SKINNY_WORK: usize = 1 << 24;
/// Skinny beats tiled earlier at <= 8 rows (M4 Pro bf16 [4,256]@[256,1024]: 8 vs 11 us).
const FEW_ROWS: usize = 8;
const FEW_ROWS_WORK: usize = 1 << 20;

pub(crate) fn skinny(
    dot: &Primitive,
    lhs: &TensorType,
    rhs: &TensorType,
    out: &TensorType,
) -> bool {
    skinny_rows(dot, lhs, rhs, out).is_some()
}

pub(crate) fn skinny_rows(
    dot: &Primitive,
    lhs: &TensorType,
    rhs: &TensorType,
    out: &TensorType,
) -> Option<usize> {
    let (ls, rs) = (
        contiguous_strides(&lhs.shape),
        contiguous_strides(&rhs.shape),
    );

    let launch_ = plan_matmul(dot, lhs, rhs, out, &ls, &rs, "", None).ok()?;
    let [m, n, k, ..] = launch_.p;

    let work = if m <= FEW_ROWS {
        FEW_ROWS_WORK
    } else {
        SKINNY_WORK
    };

    (m <= SKINNY_ROWS && launch_.p[8] == 1 && m * n * k >= work).then_some(m)
}
