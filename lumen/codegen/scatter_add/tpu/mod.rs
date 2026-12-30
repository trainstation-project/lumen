use crate::DType;
#[cfg(lumen_tpu_linked)]
use crate::codegen::devices::tpu::{Kernel, Rows};
#[cfg(lumen_tpu_linked)]
use crate::codegen::dot_general::tpu::block;
#[cfg(lumen_tpu_linked)]
use crate::device::tpu::layout::lanes;
#[cfg(lumen_tpu_linked)]
use crate::device::tpu::layout::sublanes;
use crate::graph::{Primitive, TensorType};
#[cfg(lumen_tpu_linked)]
use crate::plan::StepBase;

const INDICES: usize = 8192;

#[cfg(lumen_tpu_linked)]
const BLOCK_BYTES: usize = 4 << 20;

pub(crate) fn unsupported(primitive: &Primitive, types: [&TensorType; 3]) -> Option<String> {
    let [operand, indices, updates] = types;

    let why = match primitive {
        Primitive::ScatterAdd { axis } if *axis != 0 => "along other than axis 0",
        _ if operand.shape.len() != 2 => "into other than a 2-D table",
        _ if !matches!(operand.dtype, DType::F32 | DType::I32) => "of other than float32 or int32",
        _ if indices.dtype != DType::I32 || !matches!(indices.shape.len(), 1 | 2) => {
            "at other than int32 indices of rank 1 or 2"
        }
        _ if indices.numel() > INDICES => "at more indices than fit scalar memory",
        _ => return None,
    };

    Some(format!(
        "scatter_add {why} does not run on TPU yet: {updates} into {operand} at {indices}"
    ))
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn kernel(step: &StepBase) -> Result<Kernel, String> {
    let (operand, indices, updates) = (&step.inputs[0].1, &step.inputs[1].1, &step.inputs[2].1);

    if let Some(why) = unsupported(&step.primitive, [operand, indices, updates]) {
        return Err(why);
    }

    let vocab = operand.shape[0];
    let width = operand.shape[1].div_ceil(lanes()) * lanes();
    let tiles = vocab.div_ceil(sublanes());

    let (lead, picks) = match indices.shape[..] {
        [picks] => (1, picks),
        [lead, picks] => (lead, picks),
        _ => unreachable!("indices of rank 1 or 2"),
    };

    let groups = picks.div_ceil(sublanes());
    let failed = |what: &str| format!("scatter_add on TPU: {what}");

    let tile_bytes = |columns: usize| sublanes() * columns * 4;
    let fits = |columns: usize| tiles.min(groups) * tile_bytes(columns) <= BLOCK_BYTES;

    let bn = (1..=width / lanes())
        .rev()
        .map(|k| k * lanes())
        .find(|&b| width.is_multiple_of(b) && fits(b))
        .unwrap_or(lanes());

    let cap = (BLOCK_BYTES / tile_bytes(bn)).max(1);
    let tb = block(tiles, 1, cap).ok_or_else(|| failed("no block of the table's rows"))?;
    let chunk = block(groups, 1, cap).ok_or_else(|| failed("no chunk of the updates"))?;

    let spec = format!(
        "\"vocab\": {vocab}, \"width\": {width}, \"lead\": {lead}, \"picks\": {picks}, \"flat\": {}, \"dtype\": \"{}\", \"tiles\": {tb}, \"bn\": {bn}, \"chunk\": {chunk}",
        indices.shape.len() == 1,
        operand.dtype.full_name(),
    );

    let mut kernel = Kernel::new(
        "lumen.codegen.scatter_add.tpu.kernel",
        format!("scatter_add_{}_{vocab}x{}", operand.dtype, operand.shape[1]),
        spec,
        Rows::Step,
    );

    kernel.context = Some(step.label.to_string());
    Ok(kernel)
}
