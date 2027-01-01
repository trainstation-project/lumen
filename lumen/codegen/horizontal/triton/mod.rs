use std::fmt::Write;

use crate::codegen::devices::triton::{Tensors, body_function};
use crate::codegen::elementwise::triton::{LOOP_CONFIGS, UNTUNED_LOOP};
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::graph::Graph;
use crate::graph_compiler::passes::horizontal::{cuda_sm_count, independent_segments};

pub(crate) fn horizontal(
    body: &Graph,
    by_value: &[bool],
    layouts: &Tensors,
) -> Result<(String, String), String> {
    let segments = independent_segments(
        body,
        2 * cuda_sm_count(0),
        LOOP_CONFIGS[UNTUNED_LOOP].block_size,
    );
    let mut emitter = Emitter::new(body, by_value);
    emitter.mask = "MASK".into();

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
