#[cfg_attr(not(lumen_cuda_linked), allow(dead_code))]
pub(crate) mod launch;

use std::fmt::Write;

use indoc::formatdoc;

use super::AttentionCodegen;
use crate::codegen::devices::triton::{Triton, constant, indented, named, triton_type};
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::codegen::store::triton::load;
use crate::graph::Graph;
use crate::graph_compiler::passes::attention_backward::Backward;
use crate::graph_compiler::passes::attention_forward::{
    Access, Attention, Dropout, Score, Strides, Term,
};
use crate::plan::TritonStep;
use crate::plan::step::Tensors;
use crate::tensor::contiguous_strides;
use crate::{DType, Scalar};

fn address(acc: &Access, batch: &[usize]) -> Result<String, String> {
    let mut terms: Vec<String> = acc
        .batch_terms(batch)?
        .into_iter()
        .map(|term| match term {
            Term::Offset(offset) => offset.to_string(),
            Term::Outer(stride) => format!("BLOCK_ID_B * {stride}"),
            Term::Heads { stride, divisor } => format!("(BLOCK_ID_H // {divisor}) * {stride}"),
        })
        .collect();

    let mut tile: Vec<String> = [("rows", acc.row), ("cols", acc.col)]
        .into_iter()
        .filter(|&(_, stride)| stride != 0)
        .map(|(name, stride)| format!("{name} * {stride}"))
        .collect();

    // Both strides zero (one query row of a per-row tensor): its rows and columns are read at 0, their own
    // indices wherever they are read, which keep the tile's shape.
    if tile.is_empty() {
        tile = vec!["rows".into(), "cols".into()];
    }

    terms.extend(tile);
    Ok(indented(&format!("at = {}\n", terms.join(" + "))))
}

fn attention_load(acc: &Access, batch: &[usize]) -> Result<(String, String), String> {
    let at = address(acc, batch)?;

    Ok(named(
        "attention_load",
        formatdoc!(
            "
            @triton.jit
            def NAME(ptr, BLOCK_ID_B, BLOCK_ID_H, rows, cols, mask):
            {at}    return tl.load(ptr + at, mask=mask, other=0)
            "
        ),
    ))
}

fn attention_store(acc: &Access, batch: &[usize]) -> Result<(String, String), String> {
    let at = address(acc, batch)?;

    Ok(named(
        "attention_store",
        formatdoc!(
            "
            @triton.jit
            def NAME(ptr, BLOCK_ID_B, BLOCK_ID_H, rows, cols, value, mask):
            {at}    tl.store(ptr + at, value.to(ptr.dtype.element_ty), mask=mask)
            "
        ),
    ))
}

fn attention_output(
    body: &Graph,
    a: &Attention,
    raw: bool,
    strides: &Strides,
) -> Result<(String, String), String> {
    let at = address(&a.out, &a.batch)?;
    let root = body.nodes()[a.root].output;
    let t = triton_type(body.type_of(root).dtype).expect("a Triton dtype");

    let leaves: Vec<usize> = (0..body.inputs().len())
        .filter(|&k| a.offset != Some(body.inputs()[k]))
        .collect();

    let mut loads = String::new();

    let mut code = formatdoc!(
        "
        j = at
        r = value.to({t})
        "
    );

    if raw {
        writeln!(code, "tl.store(EXTRA[{}] + at, r, mask=mask)", leaves.len()).unwrap();
    }

    for (e, &k) in leaves.iter().enumerate() {
        let ty = body.type_of(body.inputs()[k]);

        let strides = match strides.inputs.get(&k) {
            Some(strides) => strides.clone(),
            None => contiguous_strides(&ty.shape),
        };

        let (name, source) = load(&ty.shape, &strides);
        loads += &(source.replace(&format!("def {name}("), &format!("def LOAD{k}(")) + "\n\n");

        writeln!(code, "in{k} = EXTRA[{e}]").unwrap();
    }

    let by_value = vec![false; body.inputs().len()];

    let mut emitter = Emitter::new(body, &by_value);
    emitter.values.insert((root, "j".into()), "r".into());

    let value = emitter.value(body.outputs()[0], "j".into());
    let (code, lines) = (indented(&code), emitter.lines);

    Ok(named(
        "attention_output",
        formatdoc!(
            "
            {loads}@triton.jit
            def NAME(ptr, EXTRA, BLOCK_ID_B, BLOCK_ID_H, rows, cols, value, mask):
            {at}{code}{lines}    tl.store(ptr + at, {value}.to(ptr.dtype.element_ty), mask=mask)
            "
        ),
    ))
}

fn attention_atomic_add(acc: &Access, batch: &[usize]) -> Result<(String, String), String> {
    let at = address(acc, batch)?;

    Ok(named(
        "attention_atomic_add",
        formatdoc!(
            "
            @triton.jit
            def NAME(ptr, BLOCK_ID_B, BLOCK_ID_H, rows, cols, value, mask):
            {at}    tl.atomic_add(ptr + at, value, mask=mask, sem=\"relaxed\")
            "
        ),
    ))
}

pub(crate) fn gradients(b: &Backward) -> Vec<(&'static str, &(usize, Access))> {
    match (&b.dk_out, &b.dv_out, &b.dq_out) {
        (Some(dk), Some(dv), dq) => [("STORE_DK", dk), ("STORE_DV", dv)]
            .into_iter()
            .chain(dq.as_ref().map(|dq| ("ADD_DQ", dq)))
            .collect(),
        (_, _, Some(dq)) => vec![("STORE_DQ", dq)],
        _ => Vec::new(),
    }
}

impl AttentionCodegen for Triton {
    type Code = Vec<(String, (String, String))>;

    fn forward(body: &Graph, a: &Attention, strides: &Strides) -> Result<Self::Code, String> {
        if let Some(d) = &a.dropout {
            Self::dropout(d, a.dtype, a.sq, a.sk)?;
        }

        let root = body.nodes()[a.root].output;
        let raw = body.outputs()[1..].contains(&root);

        let lse_strides = a.lse.and_then(|n| {
            let v = body.nodes()[n].output;
            let k = body.outputs().iter().position(|&u| u == v)?;
            strides.outputs.get(&k).cloned().map(|(_, s)| s)
        });

        let mut shape = a.batch.clone();
        shape.push(a.sq);

        let lse_strides = lse_strides.unwrap_or_else(|| contiguous_strides(&shape));

        let lse = Access {
            base: 0,
            offset: 0,
            batch: lse_strides[..a.batch.len()]
                .iter()
                .map(|&s| (s, 1))
                .collect(),
            row: lse_strides[a.batch.len()],
            col: 0,
        };

        Ok(vec![
            ("LOAD_Q".into(), attention_load(&a.q, &a.batch)?),
            ("LOAD_K".into(), attention_load(&a.k, &a.batch)?),
            ("LOAD_V".into(), attention_load(&a.v, &a.batch)?),
            ("STORE_O".into(), attention_output(body, a, raw, strides)?),
            ("STORE_LSE".into(), attention_store(&lse, &a.batch)?),
            (
                "SCORE".into(),
                named("attention_score", Self::score(&a.scores)),
            ),
        ])
    }

    fn backward(_: &Graph, b: &Backward, _: &Strides) -> Result<Self::Code, String> {
        if let Some(d) = &b.dropout {
            Self::dropout(d, DType::F32, b.sq, b.sk)?;
        }

        let operands = [
            ("Q", &b.q),
            ("K", &b.k),
            ("V", &b.v),
            ("DO", &b.d_o),
            ("LSE", &b.lse),
            ("DELTA", &b.delta),
        ];

        let mut code: Self::Code = operands
            .iter()
            .map(|(name, acc)| Ok((format!("LOAD_{name}"), attention_load(acc, &b.batch)?)))
            .collect::<Result<_, String>>()?;

        for (param, (_, acc)) in gradients(b) {
            let helper = match param {
                "ADD_DQ" => attention_atomic_add(acc, &b.batch)?,
                _ => attention_store(acc, &b.batch)?,
            };

            code.push((param.into(), helper));
        }

        code.push((
            "SCORE".into(),
            named("attention_score", Self::score(&b.scores)),
        ));

        Ok(code)
    }

    fn dropout(_: &Dropout, _: DType, _: usize, _: usize) -> Result<String, String> {
        Err("dropout in attention has no Triton kernel (random_bits)".into())
    }

    fn score(scores: &[Score]) -> String {
        let mut lines = String::new();

        for &score in scores {
            let line = match score {
                Score::Round(d) => format!("s = s.to({})", triton_type(d).expect("a float dtype")),
                Score::Mul(c, d) => format!(
                    "s = s.to({}) * {}",
                    triton_type(d).expect("a float dtype"),
                    constant(d, Scalar::Float(c))
                ),
            };

            writeln!(lines, "    {line}").unwrap();
        }

        formatdoc!(
            "
            @triton.jit
            def NAME(s):
            {lines}    return s.to(tl.float32)
            "
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionConfig {
    pub block_m: usize,
    pub block_n: usize,
    pub stages: usize,
    pub warps: usize,
}

pub(crate) const ATTENTION_CONFIGS: [AttentionConfig; 9] = [
    AttentionConfig {
        block_m: 128,
        block_n: 128,
        stages: 2,
        warps: 8,
    },
    AttentionConfig {
        block_m: 128,
        block_n: 64,
        stages: 3,
        warps: 8,
    },
    AttentionConfig {
        block_m: 128,
        block_n: 64,
        stages: 3,
        warps: 4,
    },
    AttentionConfig {
        block_m: 64,
        block_n: 128,
        stages: 2,
        warps: 4,
    },
    AttentionConfig {
        block_m: 64,
        block_n: 64,
        stages: 3,
        warps: 4,
    },
    AttentionConfig {
        block_m: 64,
        block_n: 64,
        stages: 2,
        warps: 4,
    },
    AttentionConfig {
        block_m: 64,
        block_n: 32,
        stages: 2,
        warps: 4,
    },
    AttentionConfig {
        block_m: 32,
        block_n: 32,
        stages: 1,
        warps: 4,
    },
    AttentionConfig {
        block_m: 16,
        block_n: 32,
        stages: 1,
        warps: 4,
    },
];

/// Shrinks tiles to 32x32 past 256-byte head rows so they fit in shared memory.
pub(crate) fn untuned_attention(head_bytes: usize) -> AttentionConfig {
    match head_bytes <= 256 {
        true => ATTENTION_CONFIGS[5],
        false => ATTENTION_CONFIGS[7],
    }
}

crate::autotune::python::config_class! {
    PyTritonAttentionConfig(AttentionConfig) = "TritonAttentionConfig" {
        block_m: usize,
        block_n: usize,
        stages: usize,
        warps: usize,
    }

    #[staticmethod]
    fn candidates() -> Vec<Self> {
        ATTENTION_CONFIGS.iter().copied().map(PyTritonAttentionConfig).collect()
    }
}

pub(crate) struct FlashAttention;

impl crate::codegen::kernel::Kernel for FlashAttention {
    type Step = TritonStep;
    type Buffers = Tensors;
    type Config = AttentionConfig;

    fn configs(&self, step: &TritonStep) -> Vec<AttentionConfig> {
        match launch::is_attention(&step.primitive) {
            true => ATTENTION_CONFIGS.to_vec(),
            false => Vec::new(),
        }
    }

    fn run(
        &self,
        step: &TritonStep,
        config: Option<&AttentionConfig>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        launch::attention(step, inputs, out, outs, config)
    }
}
