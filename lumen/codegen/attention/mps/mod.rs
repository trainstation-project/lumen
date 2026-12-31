use std::fmt::Write;

use indoc::formatdoc;

use super::AttentionCodegen;
use crate::codegen::devices::mps::*;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::mps::Emitter;
use crate::codegen::kernel::Kernel;
use crate::codegen::random::RandomCodegen;
use crate::graph::Primitive;
use crate::graph::{Graph, Var};
use crate::graph_compiler::passes::attention_backward::Backward;
use crate::graph_compiler::passes::attention_forward::{
    self as attention, Access, Attention, Dropout, Score, Strides, Term, grid_batch,
};
use crate::plan::step::mps::Encoding;
use crate::plan::{MpsStep, StepBase};
use crate::runtime::kernel::mps::{compile_routed, variants};
use crate::{DType, Scalar};

pub(super) fn random_state(first: usize) -> [String; 2] {
    [
        format!("constant ulong &seed [[buffer({first})]]"),
        format!("constant ulong &start [[buffer({})]]", first + 1),
    ]
}

pub(super) fn ix_method(name: &str, acc: &Access, batch: &[usize]) -> Result<String, String> {
    let up = name.to_uppercase();

    let mut terms: Vec<String> = acc
        .batch_terms(batch)?
        .into_iter()
        .map(|term| match term {
            Term::Offset(offset) => format!("{offset}ul"),
            Term::Outer(stride) => format!("ulong(BLOCK_ID_B) * {stride}ul"),
            Term::Heads { stride, divisor } => {
                format!("ulong(BLOCK_ID_H / {divisor}u) * {stride}ul")
            }
        })
        .collect();

    if terms.is_empty() {
        terms.push("0ul".into());
    }

    Ok(formatdoc!(
        "
        static constant constexpr uint {up}_ROW = {}u, {up}_COL = {}u;
        inline ulong {name}(uint BLOCK_ID_B, uint BLOCK_ID_H) const {{
            return {};
        }}",
        acc.row,
        acc.col,
        terms.join(" + ")
    ))
}

impl AttentionCodegen for Mps {
    type Code = (String, String);

    fn forward(body: &Graph, a: &Attention, _: &Strides) -> Result<(String, String), String> {
        forward_with(body, a, tuning(a))
    }

    fn backward(body: &Graph, b: &Backward, _: &Strides) -> Result<(String, String), String> {
        let input = |base: Var| {
            let k = body.inputs().iter().position(|&v| v == base);
            format!("in{}", k.expect("an input of the body"))
        };

        let operands = [
            ("q", &b.q),
            ("k", &b.k),
            ("v", &b.v),
            ("g", &b.d_o),
            ("lse", &b.lse),
            ("delta", &b.delta),
        ];

        let outputs = [("dv", &b.dv_out), ("dk", &b.dk_out), ("dq", &b.dq_out)];

        let outputs = outputs
            .iter()
            .filter_map(|(name, out)| out.as_ref().map(|(_, acc)| (*name, acc)));

        let mut methods = String::new();

        for (name, acc) in operands.into_iter().chain(outputs) {
            writeln!(methods, "{}", ix_method(name, acc, &b.batch)?).unwrap();
        }

        let ix = formatdoc!(
            "
            struct NAME_ix {{
                {methods}
            }};
            "
        );

        let score = Self::score(&b.scores);
        let t = metal_type(b.dtype);
        let n = body.inputs().len() - if b.dropout.is_some() { 2 } else { 0 };

        let mut params: Vec<String> = body.inputs()[..n]
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                format!(
                    "device const {} *in{k} [[buffer({k})]]",
                    metal_type(body.type_of(v).dtype)
                )
            })
            .collect();

        let dkdv = b.dv_out.is_some();
        let dq = b.dq_out.is_some();

        let outs: &[&str] = match (dkdv, dq) {
            (true, true) => &["dv", "dk", "dq"],
            (true, false) => &["dv", "dk"],
            _ => &["dq"],
        };

        let stored = |out: &Option<(usize, Access)>| {
            let (node, _) = out.as_ref().expect("a computed gradient");
            metal_type(body.type_of(body.nodes()[*node].output).dtype)
        };

        // When dK/dV and dQ are fused, dQ is accumulated atomically across key blocks in float.
        for (k, out) in outs.iter().enumerate() {
            let ty = match *out {
                "dq" if dkdv => "atomic_float",
                "dq" => stored(&b.dq_out),
                "dk" => stored(&b.dk_out),
                _ => stored(&b.dv_out),
            };

            params.push(format!("device {ty} *{out} [[buffer({})]]", n + k));
        }

        let (drop, drop_arg) = match &b.dropout {
            Some(d) => {
                params.extend(random_state(n + outs.len()));
                let drop = Self::dropout(d, DType::F32, b.sq, b.sk)?;
                (drop, ", NAME_drop{seed, start}")
            }
            None => (String::new(), ""),
        };

        let (q, k, v, g) = (
            input(b.q.base),
            input(b.k.base),
            input(b.v.base),
            input(b.d_o.base),
        );

        let (lse, delta) = (input(b.lse.base), input(b.delta.base));
        let (causal, offset) = (b.causal.is_some(), b.causal.unwrap_or(0));
        let (h, hv, sq, sk) = (b.h, b.hv, b.sq, b.sk);
        let heads = grid_batch(&b.batch).1;
        let ds_scale = constant(DType::F32, Scalar::Float(b.ds_scale));

        let rows = match dkdv && dq {
            true => backward_block_with_dq(b).expect("a fused backward fits"),
            false => backward_block(b),
        };

        let (dk_t, dv_t, dq_t) = match (dkdv, dq) {
            (true, _) => (stored(&b.dk_out), stored(&b.dv_out), ""),
            (false, _) => ("", "", stored(&b.dq_out)),
        };

        let call = match (dkdv, dq) {
            (true, true) => formatdoc!(
                "
                threadgroup {t} qs[{rows} * ({h} + ATTN_PAD({t}))], gs[{rows} * ({hv} + ATTN_PAD({t}))];
                threadgroup {t} ks[ATTN_BQ * ({h} + ATTN_PAD({t}))], dss[ATTN_BQ * {rows}];
                threadgroup float lses[{rows}], deltas[{rows}];
                flash_attention_dkdv<{t}, {h}u, {hv}u, {rows}u, {causal}, true,
                                     NAME_ix, NAME_score, {dk_t}, {dv_t}>(
                    {q}, {k}, {v}, {g}, {lse}, {delta},
                    dk, dv, dq,
                    NAME_ix(), {sq}u, {sk}u, {offset}, {ds_scale},
                    qs, gs, lses, deltas, ks, dss,
                    group.x, group.z, group.y, {heads}u, sg, lane, tid.y * 16 + tid.x,
                    NAME_score(){drop_arg});"
            ),
            (true, false) => formatdoc!(
                "
                threadgroup {t} qs[{rows} * ({h} + ATTN_PAD({t}))], gs[{rows} * ({hv} + ATTN_PAD({t}))];
                threadgroup float lses[{rows}], deltas[{rows}];
                flash_attention_dkdv<{t}, {h}u, {hv}u, {rows}u, {causal}, false,
                                     NAME_ix, NAME_score, {dk_t}, {dv_t}>(
                    {q}, {k}, {v}, {g}, {lse}, {delta},
                    dk, dv, nullptr,
                    NAME_ix(), {sq}u, {sk}u, {offset}, {ds_scale},
                    qs, gs, lses, deltas, qs, qs,
                    group.x, group.z, group.y, {heads}u, sg, lane, tid.y * 16 + tid.x,
                    NAME_score(){drop_arg});"
            ),
            (false, _) => formatdoc!(
                "
                threadgroup {t} ks[{rows} * ({h} + ATTN_PAD({t}))], vs[{rows} * ({hv} + ATTN_PAD({t}))];
                flash_attention_dq<{t}, {h}u, {hv}u, {rows}u, {causal},
                                   NAME_ix, NAME_score, {dq_t}>(
                    {q}, {k}, {v}, {g}, {lse}, {delta},
                    dq,
                    NAME_ix(), {sq}u, {sk}u, {offset}, {ds_scale},
                    ks, vs,
                    group.x, group.z, group.y, {heads}u, sg, lane, tid.y * 16 + tid.x,
                    NAME_score(){drop_arg});"
            ),
        };

        let params = params.join(",\n");

        Ok(named(formatdoc!(
            "
            {ix}{score}{drop}kernel void NAME({params},
                             {THREAD_ARGS}) {{
                {call}
            }}
            "
        )))
    }

    fn dropout(d: &Dropout, dtype: DType, sq: usize, sk: usize) -> Result<String, String> {
        let t = metal_type(dtype);
        let scale = constant(dtype, Scalar::Float(d.scale));
        let threshold = d.threshold;
        let bits = Mps::bits("seed", "start", d.offset, "at");

        Ok(formatdoc!(
            "
            struct NAME_drop {{
                ulong seed, start;
                inline {t} operator()({t} x, uint b, uint i, uint j) const {{
                    ulong at = (ulong(b) * {sq}ul + i) * {sk}ul + j;
                    bool dropped = {bits} < {threshold}u;
                    return dropped ? {t}(0) : {t}(Mul::apply(x, {scale}));
                }}
            }};
            "
        ))
    }

    fn score(scores: &[Score]) -> String {
        let mut score = "s".to_string();

        for step in scores {
            score = match *step {
                Score::Round(d) => format!("convert_value<{}>({score})", metal_type(d)),
                Score::Mul(c, d) => {
                    format!("Mul::apply({score}, {})", constant(d, Scalar::Float(c)))
                }
            };
        }

        formatdoc!(
            "
            struct NAME_score {{
                inline float operator()(float s) const {{
                    return {score};
                }}
            }};
            "
        )
    }
}

pub(crate) fn forward_with(
    body: &Graph,
    a: &Attention,
    tuned: Tuning,
) -> Result<(String, String), String> {
    // With dropout, the last two body inputs are the seed and offset passed as constants.
    let n = body.inputs().len() - if a.dropout.is_some() { 2 } else { 0 };

    let input = |base: Var| {
        let k = body.inputs().iter().position(|&v| v == base);
        format!("in{}", k.expect("an input of the body"))
    };

    let index = |name: &str, acc: &Access| ix_method(name, acc, &a.batch);

    let ix = formatdoc!(
        "
        struct NAME_ix {{
            {}
            {}
            {}
            {}
        }};
        ",
        index("q", &a.q)?,
        index("k", &a.k)?,
        index("v", &a.v)?,
        index("o", &a.out)?
    );

    let (t, o) = (metal_type(a.dtype), metal_type(a.out_dtype));
    let out = body.outputs()[0];
    let root = body.nodes()[a.root].output;
    let w = metal_type(body.type_of(out).dtype);

    let (epilogue, epi) = match out == root {
        true => (String::new(), String::new()),
        false => {
            let mut e = Emitter::new(body, &[]);
            e.invariant[root] = true;
            e.row_locals.insert(root, "r".into());

            let value = e.value(out, "j".into());
            let mut fields = String::new();

            for (k, &v) in body.inputs()[..n].iter().enumerate() {
                let vt = metal_type(body.type_of(v).dtype);
                writeln!(fields, "    device const {vt} *in{k};").unwrap();
            }

            let members: Vec<String> = (0..n).map(|k| format!("in{k}")).collect();
            let (hoisted, lines) = (&e.hoisted, &e.lines);

            (
                formatdoc!(
                    "
                    struct NAME_epi {{
                        {fields}inline {w} operator()({o} r, ulong i) const {{
                            uint j = uint(i);
                            {hoisted}{lines}return {value};
                        }}
                    }};
                    "
                ),
                format!(", NAME_epi{{{}}}", members.join(", ")),
            )
        }
    };

    let mut params: Vec<String> = body.inputs()[..n]
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let vt = metal_type(body.type_of(v).dtype);
            format!("device const {vt} *in{k} [[buffer({k})]]")
        })
        .collect();

    params.push(format!("device {w} *out [[buffer({n})]]"));
    let mut buffer = n;

    let raw = body.outputs()[1..].contains(&root);

    if raw {
        buffer += 1;
        params.push(format!("device {o} *raw [[buffer({buffer})]]"));
    }

    let lse = a.lse.is_some();

    if lse {
        buffer += 1;
        params.push(format!("device float *lse [[buffer({buffer})]]"));
    }

    let raw_arg = if raw { "raw" } else { "nullptr" };
    let lse_arg = if lse { "lse" } else { "nullptr" };

    let (drop, epi) = match &a.dropout {
        Some(d) => {
            params.extend(random_state(buffer + 1));

            let epi = if epi.is_empty() {
                ", Same()".to_owned()
            } else {
                epi
            };

            let drop = <Mps as AttentionCodegen>::dropout(d, a.dtype, a.sq, a.sk)?;
            (drop, format!("{epi}, NAME_drop{{seed, start}}"))
        }
        None => (String::new(), epi),
    };

    let (q, k, v) = (input(a.q.base), input(a.k.base), input(a.v.base));
    let score = <Mps as AttentionCodegen>::score(&a.scores);
    let (causal, offset) = (a.causal.is_some(), a.causal.unwrap_or(0));

    let offset = match a.offset {
        Some(v) => format!("{offset} + int({}[0])", input(v)),
        None => offset.to_string(),
    };

    let (h, hv, sq, sk) = (a.h, a.hv, a.sq, a.sk);
    let heads = grid_batch(&a.batch).1;

    let call = match decodes(a) {
        true => formatdoc!(
            "
            threadgroup float maxima[ATTN_GROUPS], sums[ATTN_GROUPS], os[ATTN_GROUPS * {hv}];
            attention_decode<{t}, {o}, {h}u, {hv}u, {causal}, {raw}, {lse},
                             NAME_ix, NAME_score, {w}>(
                {q}, {k}, {v}, out, {raw_arg}, {lse_arg},
                NAME_ix(), {sq}u, {sk}u, NAME_score(), {offset},
                maxima, sums, os,
                group.x, group.z, group.y, {heads}u, sg, lane, tid.y * 16 + tid.x{epi});"
        ),
        false if tuned.mpp => {
            let groups = tuned.groups;

            formatdoc!(
                "
                threadgroup float scratch[{groups} * (16 * 32 + 2 * 16)];
                threadgroup {t} probs[{groups} * 16 * 32];
                flash_attention_mpp<{t}, {o}, {h}u, {hv}u, {groups}u, {causal}, {raw}, {lse},
                                    NAME_ix, NAME_score, {w}>(
                    {q}, {k}, {v}, out, {raw_arg}, {lse_arg},
                    NAME_ix(), {sq}u, {sk}u, NAME_score(), {offset},
                    scratch, probs,
                    group.x, group.z, group.y, {heads}u, sg, lane{epi});"
            )
        }
        false => {
            let (bk, groups) = (tuned.keys, tuned.groups);

            formatdoc!(
                "
                threadgroup {t} ks[{bk} * ({h} + ATTN_PAD({t}))], vs[{bk} * ({hv} + ATTN_PAD({t}))];
                flash_attention<{t}, {o}, {h}u, {hv}u, {bk}u, {groups}u, {causal}, {raw}, {lse},
                                NAME_ix, NAME_score, {w}>(
                    {q}, {k}, {v}, out, {raw_arg}, {lse_arg},
                    NAME_ix(), {sq}u, {sk}u, NAME_score(), {offset},
                    ks, vs,
                    group.x, group.z, group.y, {heads}u, sg, lane, tid.y * 16 + tid.x{epi});"
            )
        }
    };

    let params = params.join(",\n");

    Ok(named(formatdoc!(
        "
        {ix}{score}{epilogue}{drop}kernel void NAME({params},
                         {THREAD_ARGS}) {{
            {call}
        }}
        "
    )))
}

pub(crate) fn backward_block(b: &Backward) -> usize {
    // Each tile row is padded by 16 bytes (`ATTN_PAD`).
    let bytes = |n: usize| n * ((b.h + b.hv) * b.dtype.size_of() + 32) + 2 * n * 4;

    [32, 16, 8]
        .into_iter()
        .find(|&n| bytes(n) <= 28 << 10)
        .unwrap_or(8)
}

pub(crate) fn backward_block_with_dq(b: &Backward) -> Option<usize> {
    const KEYS: usize = 64;
    let t = b.dtype.size_of();
    let bytes =
        |n: usize| n * ((b.h + b.hv) * t + 32) + 2 * n * 4 + KEYS * (b.h * t + 16) + KEYS * n * t;
    [32, 16].into_iter().find(|&n| bytes(n) <= 28 << 10)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Tuning {
    pub mpp: bool,
    pub groups: usize,
    pub keys: usize,
}

impl Tuning {
    pub(crate) fn rows(&self) -> usize {
        match self.mpp {
            true => 16,
            false => 8,
        }
    }
}

/// 8 simdgroups once grid >= 512; MPP only at sk >= 4096 where its matmul gain outweighs threadgroup round-trip.
pub(crate) fn tuning(a: &Attention) -> Tuning {
    if mpp_fits(a) && a.sk >= 4096 {
        return Tuning {
            mpp: true,
            groups: 4,
            keys: 32,
        };
    }

    let (outer, heads) = grid_batch(&a.batch);

    let groups = match a.sq.div_ceil(64) * heads * outer >= 512 {
        true => 8,
        false => 4,
    };

    Tuning {
        mpp: false,
        groups,
        keys: key_blocks(a)[0],
    }
}

const TUNED_PAIRS: usize = 1 << 20;

pub(crate) fn tunings(a: &Attention) -> Vec<Tuning> {
    if decodes(a) || a.sq * a.sk < TUNED_PAIRS {
        return Vec::new();
    }

    let tiled = key_blocks(a).into_iter().flat_map(|keys| {
        [4, 8].map(|groups| Tuning {
            mpp: false,
            groups,
            keys,
        })
    });

    let mpp = [4, 8]
        .into_iter()
        .filter(|_| mpp_fits(a))
        .map(|groups| Tuning {
            mpp: true,
            groups,
            keys: 32,
        });

    tiled.chain(mpp).collect()
}

pub(crate) fn fits(a: &Attention, tuning: &Tuning) -> bool {
    match tuning.mpp {
        true => mpp_fits(a) && tuning.keys == 32,
        false => key_blocks(a).contains(&tuning.keys),
    }
}

fn mpp_fits(a: &Attention) -> bool {
    matches!(a.dtype, DType::F16 | DType::BF16)
        && !decodes(a)
        && a.dropout.is_none()
        && [&a.q, &a.k, &a.v].iter().all(|x| x.col == 1)
        && a.h.is_multiple_of(16)
        && a.hv.is_multiple_of(16)
        && a.sq.is_multiple_of(16)
        && a.sk.is_multiple_of(32)
        && crate::runtime::kernel::mps::mpp_available()
}

pub(crate) fn decodes(a: &Attention) -> bool {
    a.sq <= 8
}

fn key_blocks(a: &Attention) -> Vec<usize> {
    let t = a.dtype.size_of();
    let bytes = |bk: usize| bk * ((a.h + a.hv) * t + 32);
    let fits: Vec<usize> = [32, 16, 64]
        .into_iter()
        .filter(|&bk| bytes(bk) <= 28 << 10)
        .collect();

    match fits.is_empty() {
        true => vec![8],
        false => fits,
    }
}

crate::autotune::python::config_class! {
    PyMpsAttentionConfig(Tuning) = "MpsAttentionConfig" {
        mpp: bool,
        groups: usize,
        keys: usize,
    }

    #[staticmethod]
    fn candidates() -> Vec<Self> {
        let tiled = [32, 16, 64, 8]
            .into_iter()
            .flat_map(|keys| [4, 8].map(|groups| Tuning { mpp: false, groups, keys }));
        let mpp = [4, 8].map(|groups| Tuning { mpp: true, groups, keys: 32 });

        tiled.chain(mpp).map(PyMpsAttentionConfig).collect()
    }

    fn fits(&self, h: usize, hv: usize, dtype: &str) -> pyo3::PyResult<bool> {
        let t = crate::tensor::python::parse_dtype(dtype)?.size_of();
        let fit = |keys: usize| keys * ((h + hv) * t + 32) <= 28 << 10;

        Ok(match (self.0.mpp, self.0.keys) {
            (true, _) => h.is_multiple_of(16) && hv.is_multiple_of(16),
            (false, 8) => ![32, 16, 64].into_iter().any(fit),
            (false, keys) => fit(keys),
        })
    }
}

pub(crate) struct FlashAttention;

impl Kernel for FlashAttention {
    type Step = MpsStep;
    type Buffers = Encoding;
    type Config = crate::codegen::attention::mps::Tuning;

    fn configs(&self, step: &MpsStep) -> Vec<Self::Config> {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            return Vec::new();
        };

        let strides = crate::runtime::kernel::mps::attention_strides(step, body);

        match crate::graph_compiler::passes::attention_forward::of_body_strided(body, &strides) {
            Some(a) => crate::codegen::attention::mps::tunings(&a),
            None => Vec::new(),
        }
    }

    fn accepts(&self, step: &MpsStep, tuning: &Self::Config) -> bool {
        let Primitive::Fusion { body, .. } = &step.primitive else {
            return false;
        };

        let strides = crate::runtime::kernel::mps::attention_strides(step, body);

        crate::graph_compiler::passes::attention_forward::of_body_strided(body, &strides)
            .is_some_and(|a| {
                !crate::codegen::attention::mps::decodes(&a)
                    && crate::codegen::attention::mps::fits(&a, tuning)
            })
    }

    fn prepare(&self, step: &MpsStep, tunings: &[Self::Config]) -> Result<(), String> {
        variants_of(step, tunings).map(|_| ())
    }

    fn run(
        &self,
        step: &MpsStep,
        tuning: Option<&Self::Config>,
        e: &Encoding,
    ) -> Result<(), String> {
        let Some(&tuning) = tuning else {
            return crate::runtime::kernel::mps::encode(
                step,
                &e.inputs,
                e.output,
                e.scratch,
                e.keep.clone(),
            );
        };

        let Primitive::Fusion { name: fusion, .. } = &step.primitive else {
            unreachable!("an attention fusion")
        };

        let name = variants_of(step, &[tuning])?.remove(0);

        crate::runtime::kernel::mps::encode_with(
            step,
            fusion,
            None,
            Some((name.as_str(), tuning)),
            &e.inputs,
            e.output,
            e.scratch,
            e.keep.clone(),
        )
    }
}

fn variants_of(step: &MpsStep, tunings: &[Tuning]) -> Result<Vec<String>, String> {
    let Primitive::Fusion { body, .. } = &step.primitive else {
        unreachable!("an attention fusion")
    };

    let strides = crate::runtime::kernel::mps::attention_strides(step, body);
    let a = crate::graph_compiler::passes::attention_forward::of_body_strided(body, &strides)
        .expect("an attention it was tuned for");

    let generate = |&tuning: &Tuning| {
        crate::codegen::attention::mps::forward_with(body, &a, tuning)
            .expect("a tuning generates as the untuned forward does")
    };

    variants(step, tunings, generate, compile_routed)
}

pub(crate) fn runs(step: &StepBase) -> bool {
    let Primitive::Fusion { body, .. } = &step.primitive else {
        return false;
    };

    let strides = crate::runtime::kernel::mps::attention_strides(step, body);

    crate::graph_compiler::passes::attention_forward::of_body_strided(body, &strides)
        .is_some_and(|a| !crate::codegen::attention::mps::decodes(&a))
}

pub(crate) fn attention_reads_strided(body: &Graph, strides: &[usize]) -> bool {
    strides.last().is_none_or(|&s| s == 1)
        && (attention::of_body(body).is_some()
            || crate::graph_compiler::passes::attention_backward::backward_of_body(body).is_some())
}
