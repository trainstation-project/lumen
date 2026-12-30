use super::prologue_saves;
use crate::DType;
use crate::graph::TensorType;

#[test]
fn a_cast_fuses_when_its_matmuls_read_it_few_times() {
    let w = TensorType::new(DType::BF16, &[640, 640]);

    assert!(prologue_saves(&w, DType::F32, &[1, 1]) > 0.0);
    assert!(prologue_saves(&w, DType::F32, &[8, 8]) < 0.0);
}
