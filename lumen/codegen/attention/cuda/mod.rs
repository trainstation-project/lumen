use crate::codegen::kernel::Kernel;
use crate::graph::{Graph, Primitive, Var};
use crate::graph_compiler::passes::attention::of_body;
use crate::graph_compiler::passes::attention::{self, Access, Attention, Score, Strides, Term};
use crate::plan::CudaStep;
use crate::plan::StepBase;
use crate::plan::step::Tensors;
use crate::plan::step::triton::layouts;
use crate::tensor::contiguous_strides;
use crate::{DType, Tensor};

/// Elements per 16-byte vector of 16-bit operands.
const VECTOR: usize = 8;

#[derive(Debug, Clone, Copy)]
pub enum Source {
    Input(usize),
    Output(usize),
}

#[derive(Debug, Clone)]
pub struct Operand {
    pub source: Source,
    pub offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Forward {
    /// Q, K, V, O, then LSE when written.
    pub operands: Vec<Operand>,
    pub dtype: DType,
    pub heads_per_kv: usize,
    /// Key `k` is seen by query `q` when `k <= q + causal`.
    pub causal: Option<i64>,
    pub scores: Vec<Score>,
    pub grid: [usize; 3],
    pub heads: (usize, usize),
}

fn operand(
    acc: &Access,
    batch: &[usize],
    rows: usize,
    cols: usize,
) -> Result<(Operand, usize), String> {
    let (outer, heads) = attention::grid_batch(batch);
    let (mut offset, mut outer_stride, mut head_stride, mut divisor) = (0, 0, 0, 1);

    for term in acc.batch_terms(batch)? {
        match term {
            Term::Offset(o) => offset = o,
            Term::Outer(s) => outer_stride = s,
            Term::Heads { stride, divisor: d } => (head_stride, divisor) = (stride, d),
        }
    }

    let strides = vec![outer_stride, acc.row, head_stride, 1];

    if acc.col != 1
        || !offset.is_multiple_of(VECTOR)
        || strides.iter().any(|&s| !s.is_multiple_of(VECTOR) && s != 1)
    {
        return Err(
            "flash_attention: the CUDA kernel reads an operand that isn't in 16-byte rows".into(),
        );
    }

    let operand = Operand {
        source: Source::Input(0),
        offset,
        shape: vec![outer, rows, heads.div_ceil(divisor), cols],
        strides,
    };

    Ok((operand, divisor))
}

fn prepare(body: &Graph, strides: &Strides) -> Result<Forward, String> {
    let a = attention::of_body_strided(body, strides).ok_or("a forward flash attention")?;

    let input = |v: Var| {
        let k = body.inputs().iter().position(|&u| u == v);
        Source::Input(k.expect("an input of the attention"))
    };

    let mut operands = Vec::new();
    let mut divisors = Vec::new();

    for (acc, rows, cols, source) in [
        (&a.q, a.sq, a.h, input(a.q.base)),
        (&a.k, a.sk, a.h, input(a.k.base)),
        (&a.v, a.sk, a.hv, input(a.v.base)),
        (&a.out, a.sq, a.hv, Source::Output(0)),
    ] {
        let (o, divisor) = operand(acc, &a.batch, rows, cols)?;
        operands.push(Operand { source, ..o });
        divisors.push(divisor);
    }

    // K and V share their heads' divisor (one without heads takes the other's); Q and O have none.
    let heads_per_kv = divisors[1].max(divisors[2]);

    if divisors[0] != 1
        || divisors[3] != 1
        || [divisors[1], divisors[2]]
            .iter()
            .any(|&d| d != 1 && d != heads_per_kv)
    {
        return Err("flash_attention: the CUDA kernel's K and V share their heads alike".into());
    }

    for o in &mut operands[1..3] {
        o.shape[2] = a.batch.last().copied().unwrap_or(1).div_ceil(heads_per_kv);
    }

    if let Some(n) = a.lse {
        let v = body.nodes()[n].output;
        let k = body
            .outputs()
            .iter()
            .position(|&u| u == v)
            .ok_or("the LSE as an output")?;
        let mut shape = a.batch.clone();
        shape.push(a.sq);

        let at = match strides.outputs.get(&k) {
            Some((offset, s)) => (*offset, s.clone()),
            None => (0, contiguous_strides(&shape)),
        };

        let lse = Access {
            base: 0,
            offset: at.0,
            batch: at.1[..a.batch.len()].iter().map(|&s| (s, 1)).collect(),
            row: at.1[a.batch.len()],
            col: 0,
        };

        let (mut offset, mut outer, mut heads) = (0, 0, 0);

        for term in lse.batch_terms(&a.batch)? {
            match term {
                Term::Offset(o) => offset = o,
                Term::Outer(s) => outer = s,
                Term::Heads { stride, .. } => heads = stride,
            }
        }

        let (outer_count, head_count) = attention::grid_batch(&a.batch);

        operands.push(Operand {
            source: Source::Output(k),
            offset,
            shape: vec![outer_count, head_count, a.sq],
            strides: vec![outer, heads, lse.row],
        });
    }

    let (outer, heads) = attention::grid_batch(&a.batch);

    Ok(Forward {
        operands,
        dtype: a.dtype,
        heads_per_kv,
        causal: a.causal,
        scores: a.scores.clone(),
        grid: [outer, heads, a.sq],
        heads: (a.h, a.hv),
    })
}

pub(crate) fn supports(graph: &Graph, a: &Attention) -> bool {
    let sixteen = matches!(a.dtype, DType::F16 | DType::BF16) && a.out_dtype == a.dtype;
    let heads = a.h.is_multiple_of(VECTOR)
        && a.hv.is_multiple_of(VECTOR)
        && a.h.max(a.hv) <= 256
        && fits(&untuned(a.h, a.hv), a.h, a.hv);

    let scores = a.scores.iter().all(|s| match *s {
        Score::Round(d) | Score::Mul(_, d) => matches!(d, DType::F16 | DType::BF16 | DType::F32),
    });

    let lse = a
        .lse
        .is_none_or(|n| graph.type_of(graph.nodes()[n].output).dtype == DType::F32);

    let laid_out = [
        (&a.q, a.sq, a.h),
        (&a.k, a.sk, a.h),
        (&a.v, a.sk, a.hv),
        (&a.out, a.sq, a.hv),
    ]
    .into_iter()
    .all(|(acc, rows, cols)| operand(acc, &a.batch, rows, cols).is_ok());

    sixteen && heads && scores && lse && a.dropout.is_none() && a.offset.is_none() && laid_out
}

fn forward(
    step: &StepBase,
    inputs: &[Tensor],
    outputs: &[Tensor],
) -> Result<std::sync::Arc<Forward>, String> {
    let Primitive::Fusion { body, .. } = &step.primitive else {
        unreachable!("an attention fusion")
    };

    let strides = Strides::of(
        body,
        &inputs
            .iter()
            .map(|t| t.strides().to_vec())
            .collect::<Vec<_>>(),
        &outputs
            .iter()
            .map(|t| (0, t.strides().to_vec()))
            .collect::<Vec<_>>(),
    );

    step.memo.get(layouts(inputs.iter().chain(outputs)), || {
        prepare(body, &strides)
    })
}

pub(crate) fn run(
    step: &StepBase,
    inputs: &[Tensor],
    out: &Tensor,
    outs: &[Tensor],
    config: Option<&Config>,
) -> Result<(), String> {
    let launch = crate::graph_compiler::python::cuda_attention;

    let written: Vec<Tensor> = std::iter::once(out).chain(outs).cloned().collect();
    let f = forward(step, inputs, &written)?;

    if written.iter().all(|t| t.numel() == 0) {
        return Ok(());
    }

    let tensors: Vec<Tensor> = f
        .operands
        .iter()
        .map(|o| match o.source {
            Source::Input(k) => inputs[k].clone(),
            Source::Output(k) => written[k].clone(),
        })
        .collect();

    let config = match config {
        Some(c) => *c,
        None => untuned(f.heads.0, f.heads.1),
    };

    launch(&f, &tensors, &config)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub tile_m: usize,
    pub tile_n: usize,
    pub stages: usize,
    pub warps: usize,
    pub q_in_regs: bool,
}

/// Fastest few configs from an A100 bf16 sweep (4x16x4096): 128x128x2 at d=64, 64x64 Q-in-regs at d=128.
pub(crate) const CONFIGS: [Config; 8] = [
    Config {
        tile_m: 128,
        tile_n: 128,
        stages: 2,
        warps: 4,
        q_in_regs: false,
    },
    Config {
        tile_m: 128,
        tile_n: 128,
        stages: 1,
        warps: 4,
        q_in_regs: false,
    },
    Config {
        tile_m: 128,
        tile_n: 64,
        stages: 1,
        warps: 4,
        q_in_regs: false,
    },
    Config {
        tile_m: 128,
        tile_n: 64,
        stages: 2,
        warps: 4,
        q_in_regs: true,
    },
    Config {
        tile_m: 64,
        tile_n: 128,
        stages: 1,
        warps: 4,
        q_in_regs: false,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        stages: 1,
        warps: 4,
        q_in_regs: false,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        stages: 1,
        warps: 4,
        q_in_regs: true,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        stages: 2,
        warps: 4,
        q_in_regs: true,
    },
];

/// Below this, compile time per candidate dwarfs kernel runtime.
pub(crate) const TUNED_MACS: usize = 1 << 30;

/// A100's 164 KiB minus 1 KiB reserved by the driver.
const SHARED_BYTES: usize = 163 * 1024;

fn shared_bytes() -> usize {
    #[cfg(lumen_cuda_linked)]
    if let Ok(bytes) = crate::runtime::kernel::cuda::driver::max_shared_memory(0) {
        return bytes;
    }

    SHARED_BYTES
}

pub(crate) fn fits(config: &Config, h: usize, hv: usize) -> bool {
    let (h, hv) = (h.next_multiple_of(16), hv.next_multiple_of(16));
    let kib = |elements: usize| (2 * elements).next_multiple_of(1024);
    let q = kib(config.tile_m * h);
    let k = kib(config.tile_n * h * config.stages);
    let v = kib(config.tile_n * hv * config.stages);
    let qv = if config.q_in_regs { q.max(v) } else { q + v };

    config.warps * 16 <= config.tile_m
        && (2 * config.tile_m).is_multiple_of(32 * config.warps)
        && qv + k <= shared_bytes()
}

pub(crate) fn configs(h: usize, hv: usize) -> Vec<Config> {
    CONFIGS.iter().copied().filter(|c| fits(c, h, hv)).collect()
}

pub(crate) fn untuned(h: usize, hv: usize) -> Config {
    match h.max(hv) <= 64 {
        true => CONFIGS[0],
        false => CONFIGS[6],
    }
}

crate::autotune::python::config_class! {
    PyCudaAttentionConfig(Config) = "CudaAttentionConfig" {
        tile_m: usize,
        tile_n: usize,
        stages: usize = 1,
        warps: usize = 4,
        q_in_regs: bool = false,
    }

    #[staticmethod]
    fn candidates() -> Vec<Self> {
        CONFIGS.iter().copied().map(PyCudaAttentionConfig).collect()
    }

    fn fits(&self, h: usize, hv: usize) -> bool {
        fits(&self.0, h, hv)
    }
}

pub(crate) struct FlashAttention;

impl Kernel for FlashAttention {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = Config;

    fn configs(&self, step: &CudaStep) -> Vec<Config> {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            return Vec::new();
        };

        match of_body(body) {
            Some(a) => {
                let macs = a.batch.iter().product::<usize>() * a.sq * a.sk * (a.h + a.hv);

                match macs >= TUNED_MACS {
                    true => configs(a.h, a.hv),
                    false => Vec::new(),
                }
            }
            None => Vec::new(),
        }
    }

    fn accepts(&self, step: &CudaStep, config: &Config) -> bool {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            return false;
        };

        of_body(body).is_some_and(|a| fits(config, a.h, a.hv))
    }

    fn run(
        &self,
        step: &CudaStep,
        config: Option<&Config>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        run(step, inputs, out, outs, config)
    }
}
