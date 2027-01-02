use std::fmt::Write;

use crate::codegen::devices::triton::{Tensors, body_function};
use crate::codegen::elementwise::triton::{LOOP_CONFIGS, UNTUNED_LOOP};
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::graph::{Graph, Primitive, Var};
use crate::graph_compiler::passes::horizontal::{cuda_sm_count, independent_segments};
use crate::tensor::contiguous_strides;

/// Matches a single-output `Concatenate { dimension: 0 }` fusion with >= 2 non-empty inputs
/// so each program copies one segment instead of evaluating masked loads + `tl.where` for all inputs.
pub(crate) fn concat_segments(body: &Graph) -> Option<(usize, Vec<(Var, usize)>)> {
    if body.outputs().len() != 1 {
        return None;
    }

    let out_v = body.outputs()[0];
    let (idx, node) = body
        .nodes()
        .iter()
        .enumerate()
        .find(|(_, n)| n.output == out_v)?;

    let Primitive::Concatenate { dimension: 0, .. } = node.primitive else {
        return None;
    };

    let parts: Vec<(Var, usize)> = node
        .inputs
        .iter()
        .map(|&u| (u, body.type_of(u).numel()))
        .filter(|&(_, n)| n > 0)
        .collect();

    (parts.len() >= 2).then_some((idx, parts))
}

pub(crate) fn horizontal(
    body: &Graph,
    by_value: &[bool],
    layouts: &Tensors,
) -> Result<(String, String), String> {
    let mut emitter = Emitter::new(body, by_value);
    emitter.mask = "MASK".into();

    if let Some((_, parts)) = concat_segments(body)
        && layouts.outputs[0].1 == contiguous_strides(&layouts.outputs[0].0)
    {
        let mut code = String::new();
        let mut offset = 0usize;

        for (s, (u, size)) in parts.into_iter().enumerate() {
            let branch = match s {
                0 => "if SEGMENT == 0".to_string(),
                s => format!("elif SEGMENT == {s}"),
            };

            emitter.values.clear();
            emitter.indices.clear();

            let value = emitter.value(u, "BLOCK".into());
            let mut body_code = std::mem::take(&mut emitter.lines);
            writeln!(body_code, "    STORE(out, {offset} + BLOCK, {value}, MASK)").unwrap();
            let statements: String = body_code
                .lines()
                .map(|line| format!("    {line}\n"))
                .collect();
            write!(code, "    {branch}:\n{statements}").unwrap();
            offset += size;
        }

        return Ok(body_function(
            "horizontal",
            layouts,
            "BLOCK, MASK, SEGMENT: tl.constexpr",
            &code,
        ));
    }

    let segments = independent_segments(
        body,
        2 * cuda_sm_count(0),
        LOOP_CONFIGS[UNTUNED_LOOP].block_size,
    );

    let stored = |emitter: &mut Emitter, k: &[usize]| {
        let stores: String = k
            .iter()
            .map(|&k| {
                let result = emitter.value(body.outputs()[k], "BLOCK".into());

                match k {
                    0 => format!("    STORE(out, BLOCK, {result}, MASK)\n"),
                    k => format!("    STORE{k}(out{k}, BLOCK, {result}, MASK)\n"),
                }
            })
            .collect::<Vec<_>>()
            .concat();

        std::mem::take(&mut emitter.lines) + &stores
    };

    let code = match segments.as_slice() {
        [(_, k)] => stored(&mut emitter, k),
        _ => {
            let mut code = String::new();

            for (s, (_, k)) in segments.iter().enumerate() {
                let branch = match s {
                    0 => "if SEGMENT == 0".to_string(),
                    s => format!("elif SEGMENT == {s}"),
                };

                // Values computed in another branch aren't defined in this one.
                emitter.values.clear();
                emitter.indices.clear();

                let statements: String = stored(&mut emitter, k)
                    .lines()
                    .map(|line| format!("    {line}\n"))
                    .collect();

                write!(code, "    {branch}:\n{statements}").unwrap();
            }

            code
        }
    };

    Ok(body_function(
        "horizontal",
        layouts,
        "BLOCK, MASK, SEGMENT: tl.constexpr",
        &code,
    ))
}
