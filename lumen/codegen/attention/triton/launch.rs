use crate::codegen::attention::AttentionCodegen;
use crate::codegen::attention::triton::{AttentionConfig, untuned_attention};
use crate::codegen::devices::triton as codegen;
use crate::codegen::elementwise::triton::{copy, fill};
use crate::graph::{Primitive, Var};
use crate::graph_compiler::passes::attention_backward as attention_bwd;
use crate::graph_compiler::passes::attention_backward::BACKWARD;
use crate::graph_compiler::passes::attention_forward::{self as attention, FORWARD, Strides};
use crate::plan::StepBase;
use crate::plan::step::triton::layouts;
use crate::runtime::kernel::triton::{Function, Launches};
use crate::{Scalar, Tensor, TensorOptions};

pub struct Launch<'a> {
    pub kernel: &'static str,
    pub tensors: &'a [Option<Tensor>],
    pub functions: &'a [Function],
    pub launches: &'a Launches,
    /// `[outer, heads, sq, sk, h, hv]`.
    pub sizes: [usize; 6],
    /// Key `k` is seen by query `q` when `k <= q + causal` (plus runtime offset).
    pub causal: Option<i64>,
    pub scale: f64,
    pub config: &'a AttentionConfig,
}

pub type Attention = fn(&Launch) -> Result<(), String>;

pub(crate) fn is_attention(p: &Primitive) -> bool {
    matches!(p, Primitive::Fusion { name, .. } if name == FORWARD || name == BACKWARD)
}

fn contiguous(t: &Tensor, kept: impl Fn(&Tensor) -> bool) -> Result<Tensor, String> {
    if t.is_contiguous() || kept(t) {
        return Ok(t.clone());
    }

    let options = TensorOptions::new().dtype(t.dtype()).device(t.device());
    let c = unsafe { Tensor::empty(t.shape(), options) };
    copy(&c, t)?;
    Ok(c)
}

fn last_contiguous(t: &Tensor) -> bool {
    t.strides().last().is_none_or(|&s| s == 1) || t.shape().last() == Some(&1)
}

#[derive(Clone, Copy)]
enum Source {
    Input(usize),
    Output(usize),
}

struct Prepared {
    kernel: &'static str,
    tensors: Vec<Option<Source>>,
    /// Outputs accumulated atomically (dQ), zeroed before each launch.
    zeroed: Vec<usize>,
    functions: Vec<Function>,
    sizes: [usize; 6],
    causal: Option<i64>,
    scale: f64,
    heads: (usize, usize, crate::DType),
    launches: Launches,
}

fn sizes(batch: &[usize], [sq, sk, h, hv]: [usize; 4]) -> [usize; 6] {
    let (outer, heads) = attention::grid_batch(batch);
    [outer, heads, sq, sk, h, hv]
}

fn prepare(step: &StepBase, strides: &Strides) -> Result<Prepared, String> {
    let Primitive::Fusion { name, body, .. } = &step.primitive else {
        unreachable!("an attention fusion")
    };

    let input = |v: Var| {
        let k = body.inputs().iter().position(|&u| u == v);
        Source::Input(k.expect("an input of the attention"))
    };

    let output = |v: Var| {
        let k = body.outputs().iter().position(|&u| u == v);
        Source::Output(k.expect("an output of the attention"))
    };

    let functions = |code: Vec<(String, (String, String))>| {
        let functions = code.into_iter().map(|(param, f)| Function::new(param, f));
        functions.collect()
    };

    let labeled = |e: String| format!("{}: {e}", step.label);

    if name == FORWARD {
        let a = attention::of_body_strided(body, strides).ok_or("a forward flash attention")?;
        let root = body.nodes()[a.root].output;
        let lse = a.lse.map(|n| output(body.nodes()[n].output));
        // The body's inputs but the offset, which the epilogue may read, then the attention values
        // when the body outputs them too (`EXTRA`).
        let raw = body.outputs()[1..].contains(&root);

        let mut tensors = vec![
            Some(input(a.q.base)),
            Some(input(a.k.base)),
            Some(input(a.v.base)),
            Some(output(body.outputs()[0])),
            lse,
            a.offset.map(input),
        ];

        tensors.extend(
            body.inputs()
                .iter()
                .filter(|&&v| a.offset != Some(v))
                .map(|&v| Some(input(v))),
        );

        if raw {
            tensors.push(Some(output(root)));
        }

        return Ok(Prepared {
            kernel: "forward",
            tensors,
            zeroed: Vec::new(),
            functions: functions(codegen::Triton::forward(body, &a, strides).map_err(labeled)?),
            sizes: sizes(&a.batch, [a.sq, a.sk, a.h, a.hv]),
            causal: a.causal,
            scale: 1.0,
            heads: (a.h, a.hv, a.dtype),
            launches: Launches::default(),
        });
    }

    let b = attention_bwd::backward_of_body_strided(body, strides)
        .ok_or("a backward flash attention")?;

    let gradients = crate::codegen::attention::triton::gradients(&b);

    if gradients.is_empty() {
        return Err(format!("{}: computes no gradient", step.label));
    }

    let mut tensors: Vec<Option<Source>> = [&b.q, &b.k, &b.v, &b.d_o, &b.lse, &b.delta]
        .iter()
        .map(|acc| Some(input(acc.base)))
        .collect();

    let mut zeroed = Vec::new();

    for (param, (node, _)) in &gradients {
        if *param == "ADD_DQ" {
            zeroed.push(tensors.len());
        }

        tensors.push(Some(output(body.nodes()[*node].output)));
    }

    Ok(Prepared {
        kernel: if b.dk_out.is_some() { "dkdv" } else { "dq" },
        tensors,
        zeroed,
        functions: functions(codegen::Triton::backward(body, &b, strides).map_err(labeled)?),
        sizes: sizes(&b.batch, [b.sq, b.sk, b.h, b.hv]),
        causal: b.causal,
        scale: b.ds_scale,
        heads: (b.h, b.hv, b.dtype),
        launches: Launches::default(),
    })
}

pub(crate) fn attention(
    step: &StepBase,
    inputs: &[Tensor],
    out: &Tensor,
    outs: &[Tensor],
    config: Option<&AttentionConfig>,
) -> Result<(), String> {
    let launch: Attention = crate::graph_compiler::python::triton_attention;

    let given: Vec<&Tensor> = std::iter::once(out).chain(outs).collect();

    let laid_out = |kept: &dyn Fn(&Tensor) -> bool| -> Result<_, String> {
        let inputs = inputs
            .iter()
            .map(|t| contiguous(t, kept))
            .collect::<Result<Vec<_>, _>>()?;
        let written = given
            .iter()
            .map(|t| contiguous(t, kept))
            .collect::<Result<Vec<_>, _>>()?;
        let Primitive::Fusion { body, .. } = &step.primitive else {
            unreachable!("an attention fusion")
        };
        let strides = Strides::of(
            body,
            &inputs
                .iter()
                .map(|t| t.strides().to_vec())
                .collect::<Vec<_>>(),
            &written
                .iter()
                .map(|t| (0, t.strides().to_vec()))
                .collect::<Vec<_>>(),
        );
        let key = layouts(inputs.iter().chain(&written));
        let prepared = step.memo.get(key, || prepare(step, &strides))?;
        let zeroed = prepared.zeroed.iter().any(|&k| match prepared.tensors[k] {
            Some(Source::Output(o)) => !written[o].is_contiguous(),
            _ => false,
        });
        match zeroed {
            true => Err("a strided output the kernel adds into".to_string()),
            false => Ok((prepared, inputs, written)),
        }
    };

    let (prepared, inputs, written) =
        laid_out(&last_contiguous).or_else(|_| laid_out(&|_| false))?;

    let tensors: Vec<Option<Tensor>> = prepared
        .tensors
        .iter()
        .map(|source| match *source {
            Some(Source::Input(k)) => Some(inputs[k].clone()),
            Some(Source::Output(k)) => Some(written[k].clone()),
            None => None,
        })
        .collect();

    for &k in &prepared.zeroed {
        fill(tensors[k].as_ref().expect("an output"), Scalar::Float(0.0))?;
    }

    let (h, hv, dtype) = prepared.heads;

    let tiles = match config {
        Some(c) => *c,
        None => untuned_attention(h.max(hv) * dtype.size_of()),
    };

    launch(&Launch {
        kernel: prepared.kernel,
        tensors: &tensors,
        functions: &prepared.functions,
        launches: &prepared.launches,
        sizes: prepared.sizes,
        causal: prepared.causal,
        scale: prepared.scale,
        config: &tiles,
    })?;

    for (t, w) in given.iter().zip(&written) {
        if t.data_ptr() != w.data_ptr() {
            copy(t, w)?;
        }
    }

    Ok(())
}
