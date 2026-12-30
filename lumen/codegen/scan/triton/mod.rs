use super::ScanCodegen;
use crate::DType;
use crate::codegen::devices::triton::Triton;
use crate::codegen::reduction::triton::Tile;
use crate::graph::Primitive;
use crate::graph::TensorType;
use crate::plan::StepBase;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Scan {
    pub(crate) length: usize,
    pub(crate) inner: usize,
    pub(crate) lanes: usize,
    pub(crate) rows: bool,
    pub(crate) reverse: bool,
    pub(crate) accum_dtype: DType,
}

impl ScanCodegen for Triton {
    type Code = Scan;

    fn scan(
        x: &TensorType,
        axis: usize,
        reverse: bool,
        accum_dtype: DType,
    ) -> Result<Scan, String> {
        let length = x.shape[axis];
        let tile = Tile::new(&x.shape, |d| d == axis, length, false);

        Ok(Scan {
            length,
            inner: x.shape[axis + 1..].iter().product(),
            lanes: tile.lanes,
            rows: tile.rows,
            reverse,
            accum_dtype,
        })
    }
}

pub(crate) fn scan(step: &StepBase) -> Result<Scan, String> {
    let Primitive::Cumsum {
        axis,
        reverse,
        accum_dtype,
    } = step.primitive
    else {
        unreachable!("a cumsum")
    };

    Triton::scan(&step.inputs[0].1, axis, reverse, accum_dtype)
        .map_err(|e| format!("{}: {e}", step.label))
}
