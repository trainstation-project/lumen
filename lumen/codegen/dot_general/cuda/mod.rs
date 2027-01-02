mod cross_entropy;
mod dot_row;

pub(crate) use cross_entropy::*;
pub(crate) use dot_row::*;

use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::DType;
use crate::Tensor;
use crate::codegen::devices::cuda::{Cuda, cute_type, unsigned};
use crate::codegen::dot_general::GemmCodegen;
use crate::codegen::elementwise::cuda::Layouts;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::cuda::Emitter;
use crate::codegen::kernel::Kernel;
use crate::codegen::kinds::gemm_dot;
use crate::codegen::regions::{Region, gemm_expanded, gemm_regions};
use crate::codegen::store::triton::gather_index;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::plan::CudaStep;
use crate::plan::step::Tensors;
use crate::runtime::kernel::Output;

const VECTOR_BYTES: usize = 16;

pub(crate) fn matmul(graph: &Graph, node: &Node) -> bool {
    use crate::DType::{BF16, F16, F32};

    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        rhs_batch,
        accum_dtype,
        ..
    } = &node.primitive
    else {
        return false;
    };

    let (lhs, rhs) = (graph.type_of(node.inputs[0]), graph.type_of(node.inputs[1]));
    let out = graph.type_of(node.output);
    let rank = lhs.shape.len();

    let batched = match rank {
        2 => lhs_batch.is_empty() && rhs_batch.is_empty(),
        3 => lhs_batch.len() == 1 && rhs_batch.len() == 1,
        _ => false,
    };

    let (l, r) = match (lhs_contracting.as_slice(), rhs_contracting.as_slice()) {
        ([l], [r])
            if *l < rank && *r < rank && !lhs_batch.contains(l) && !rhs_batch.contains(r) =>
        {
            (*l, *r)
        }
        _ => return false,
    };

    let typed = lhs.dtype == rhs.dtype && matches!(lhs.dtype, F16 | BF16) && *accum_dtype == F32;
    let free = |batch: &[usize], k: usize| (0..rank).find(|d| !batch.contains(d) && *d != k);
    let extents = [
        free(lhs_batch, l).map(|d| lhs.shape[d]),
        Some(lhs.shape[l]),
        free(rhs_batch, r).map(|d| rhs.shape[d]),
        Some(rhs.shape[r]),
    ];

    batched
        && rhs.shape.len() == rank
        && typed
        && matches!(out.dtype, F16 | BF16 | F32)
        && extents.into_iter().all(|d| d.is_some_and(|x| x > 0))
}

fn lanes(dtype: DType) -> usize {
    VECTOR_BYTES / dtype.size_of()
}

pub(crate) fn epilogue(graph: &Graph, dot: &Node) -> bool {
    if !matmul(graph, dot) {
        return false;
    }

    let product = graph.type_of(dot.output);
    let (rank, lanes) = (product.shape.len(), lanes(product.dtype));

    if !product.shape[rank - 1].is_multiple_of(lanes) && gemm_regions(graph, dot).is_some() {
        return false;
    }

    gemm_regions(graph, dot).is_none_or(|regions| {
        regions.iter().all(|c| {
            let fits = match &c.region {
                Region::Plain(_) => true,
                Region::Group(members) => {
                    members[0].inputs[0] != dot.output && lanes.is_multiple_of(members.len())
                }
            };

            c.axis + 1 == rank
                && c.offset.is_multiple_of(lanes)
                && c.width.is_multiple_of(lanes)
                && fits
        })
    })
}

fn depends(body: &Graph, v: Var, on: &[Var]) -> bool {
    let producer = body.nodes().iter().find(|n| n.output == v);
    on.contains(&v) || producer.is_some_and(|n| n.inputs.iter().any(|&u| depends(body, u, on)))
}

fn stored(value: String, dtype: DType) -> String {
    match dtype {
        DType::Bool => format!("cutlass.Boolean({value}).to(cutlass.Uint8)"),
        _ => value,
    }
}

fn used(code: &str, prefix: &str, count: usize) -> Vec<usize> {
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';

    (0..count)
        .filter(|&k| {
            let name = format!("{prefix}{k}");
            let mut rest = code;

            while let Some(pos) = rest.find(&name) {
                let before = rest[..pos].chars().next_back();
                let after = rest[pos + name.len()..].chars().next();

                if before.is_none_or(|c| !is_ident(c)) && after.is_none_or(|c| !is_ident(c)) {
                    return true;
                }

                rest = &rest[pos + name.len()..];
            }

            false
        })
        .collect()
}

impl GemmCodegen for Cuda {
    type Code = (String, String);
    type Options = Layouts;

    fn gemm(
        body: &Graph,
        dot: &Node,
        by_value: &[bool],
        layouts: &Layouts,
    ) -> Result<(String, String), String> {
        if !epilogue(body, dot) {
            return Err(format!(
                "{}: the CUDA GEMM runs no epilogue after this matmul",
                dot.primitive.name()
            ));
        }

        Ok(emit_epilogue(
            body,
            dot.output,
            gemm_regions(body, dot),
            gemm_expanded(body, dot).map(|(parts, _)| parts),
            by_value,
            layouts,
        ))
    }
}

pub(crate) fn emit_epilogue(
    body: &Graph,
    value: Var,
    regions: Option<Vec<crate::codegen::regions::Columns<'_>>>,
    expanded: Option<[Var; 2]>,
    by_value: &[bool],
    layouts: &Layouts,
) -> (String, String) {
    let product = body.type_of(value);
    let shape = &product.shape;
    let rank = shape.len();
    let (rows, cols) = (shape[rank - 2], shape[rank - 1]);
    let lanes = lanes(product.dtype);
    let wide = layouts.spans.iter().any(|&n| n >= 1 << 31) || product.numel() >= 1 << 31;
    let at = |i: &str| match wide {
        true => format!("cutlass.Int64({i})"),
        false => i.to_string(),
    };

    let outputs = body.outputs();
    let mut code = String::new();
    let mut locals = 0;

    match regions {
        None => {
            let mut emitter = Emitter::new(body, by_value);
            emitter.strides = layouts.inputs.clone();
            emitter.indent = " ".repeat(8);
            emitter.values.insert((value, "j".into()), "a".into());
            let partial = !cols.is_multiple_of(lanes);
            let mut bias_read: Vec<usize> = Vec::new();

            if !partial {
                let is_row_bias = |v: Var| {
                    let readers: Vec<&Node> = body
                        .nodes()
                        .iter()
                        .filter(|n| n.inputs.contains(&v))
                        .collect();

                    !readers.is_empty()
                        && readers.iter().all(|n| match &n.primitive {
                            Primitive::BroadcastInDim {
                                broadcast_dimensions,
                                ..
                            } => {
                                let out_rank = body.type_of(n.output).shape.len();
                                broadcast_dimensions.as_slice() == [out_rank - 1]
                                    && body.type_of(n.output).shape.last() == Some(&cols)
                            }
                            _ => false,
                        })
                };

                for (k, &v) in body.inputs().iter().enumerate() {
                    let ty = body.type_of(v);

                    if !by_value[k]
                        && ty.shape == [cols]
                        && layouts.inputs[k] == [1]
                        && ty.dtype.size_of() == product.dtype.size_of()
                        && is_row_bias(v)
                    {
                        let expr = match ty.dtype {
                            DType::Bool => format!("fin{k}[vb] != 0"),
                            DType::U8 | DType::U16 | DType::U32 | DType::U64 => format!(
                                "fin{k}[vb].bitcast({})",
                                cute_type(ty.dtype).expect("a CuTe dtype")
                            ),
                            _ => format!("fin{k}[vb]"),
                        };

                        emitter.fixed.insert(v, expr);
                        bias_read.push(k);
                    }
                }
            }

            let mut stores = String::new();
            let mut written = Vec::new();

            for (k, &v) in outputs.iter().enumerate() {
                let ty = body.type_of(v);

                // An expansion (as on Triton) stores its two dot-shaped operands into their slots of the
                // concatenation, `width` elements apart in runs of `width`.
                if let (0, Some(parts)) = (k, expanded.as_ref()) {
                    let concat = body.nodes().iter().find(|n| n.output == v);

                    let Some(Primitive::Concatenate { dimension, .. }) =
                        concat.map(|n| &n.primitive)
                    else {
                        unreachable!("an expansion's concatenation")
                    };

                    let width: usize = shape[(*dimension).min(rank)..].iter().product();

                    writeln!(
                            stores,
                            "        jx0 = (j // {width}) * {} + j % {width}\n        jx1 = jx0 + {width}",
                            2 * width
                        )
                        .unwrap();

                    for (&part, jx) in parts.iter().zip(["jx0", "jx1"]) {
                        let value = stored(emitter.value(part, "j".into()), ty.dtype);
                        let at = gather_index(jx, &ty.shape, &layouts.outputs[k]);
                        writeln!(stores, "        out{k}[{at}] = {value}").unwrap();
                    }

                    continue;
                }

                let value = stored(emitter.value(v, "j".into()), ty.dtype);

                match gather_index("j", &ty.shape, &layouts.outputs[k]).as_str() {
                    "j" => {
                        written.push(k);
                        writeln!(stores, "        fout{k}[v] = {value}").unwrap();
                    }
                    at => writeln!(stores, "        out{k}[{at}] = {value}").unwrap(),
                }
            }

            // A row of the product not whole vectors: its rows don't start on a vector, so nothing moves by vectors,
            // and the last vector's lanes past the row are skipped.
            let moved = match partial {
                true => "cutlass.const_expr(False)",
                false => "cutlass.const_expr(aligned)",
            };

            let lane = format!("{}{stores}", emitter.lines);
            bias_read.retain(|&k| lane.contains(&format!("fin{k}[vb]")));
            let read: Vec<usize> = emitter.fragments.iter().copied().collect();
            writeln!(code, "    j0 = ({} * {rows} + m) * {cols} + n", at("l")).unwrap();
            writeln!(code, "    if {moved}:").unwrap();

            for &k in &read {
                writeln!(
                        code,
                        "        fin{k} = cute.make_rmem_tensor((VECTOR,), in{k}.element_type)\n        fin{k}.store(vectors(in{k}, VECTOR)[(None, j0 // VECTOR)].load())"
                    )
                    .unwrap();
            }

            for &k in &bias_read {
                writeln!(
                        code,
                        "        fin{k} = cute.make_rmem_tensor((VECTOR,), in{k}.element_type)\n        fin{k}.store(vectors(in{k}, VECTOR)[(None, n // VECTOR)].load())"
                    )
                    .unwrap();
            }

            for &k in &written {
                writeln!(
                    code,
                    "        fout{k} = cute.make_rmem_tensor((VECTOR,), out{k}.element_type)"
                )
                .unwrap();
            }

            writeln!(code, "        pass\n    else:").unwrap();

            for &k in &read {
                writeln!(code, "        fin{k} = in{k}").unwrap();
            }

            for &k in &bias_read {
                writeln!(code, "        fin{k} = in{k}").unwrap();
            }

            for &k in &written {
                writeln!(code, "        fout{k} = out{k}").unwrap();
            }

            let lane = match partial {
                true => {
                    let indented: String = lane.lines().map(|l| format!("    {l}\n")).collect();
                    format!("        if n + lane < {cols}:\n{indented}")
                }
                false => lane,
            };

            let vb = match bias_read.is_empty() {
                true => "",
                false => "\n        vb = lane if {moved} else n + lane",
            };

            let vb_line = vb.replace("{moved}", moved);

            write!(
                    code,
                    "        pass\n\n    for lane in cutlass.range_constexpr(VECTOR):\n        j = j0 + lane\n        v = lane if {moved} else j{vb_line}\n        a = acc[lane]\n{lane}\n    if {moved}:\n"
                )
                .unwrap();

            for &k in &written {
                writeln!(
                    code,
                    "        vectors(out{k}, VECTOR)[(None, j0 // VECTOR)].store(fout{k}.load())"
                )
                .unwrap();
            }

            writeln!(code, "        pass").unwrap();
        }
        Some(regions) => {
            // Each region's block, nested as `if n < end: … else: …` so a vector runs the one it lies in.
            let last = regions.len() - 1;

            for (r, c) in regions.iter().enumerate() {
                let depth = 4 * (1 + r + usize::from(r < last));
                let pad = " ".repeat(depth);
                let members = c.members();
                let (k, size) = (members.len(), c.size());

                if r < last {
                    writeln!(
                        code,
                        "{}if n < {}:",
                        " ".repeat(depth - 4),
                        c.offset + c.width
                    )
                    .unwrap();
                }

                let mut emitter = Emitter::new(body, by_value);
                emitter.strides = layouts.inputs.clone();
                emitter.indent = " ".repeat(depth + 4);
                emitter.locals = locals;
                let index = format!("r{r}_j");

                writeln!(
                        code,
                        "{pad}for t in cutlass.range_constexpr(VECTOR // {k}):\n{pad}    {index} = {} * {size} + (n - {}) // {k} + t",
                        at("m"),
                        c.offset
                    )
                    .unwrap();

                for (member, &v) in members.iter().enumerate() {
                    let name = format!("r{r}_a{member}");
                    writeln!(code, "{pad}    {name} = acc[t * {k} + {member}]").unwrap();
                    emitter.values.insert((v, index.clone()), name);
                }

                let mut stores = String::new();

                for (o, &v) in outputs.iter().enumerate() {
                    if !depends(body, v, &members) {
                        continue;
                    }

                    let ty = body.type_of(v);
                    let value = stored(emitter.value(v, index.clone()), ty.dtype);
                    let at = gather_index(&index, &ty.shape, &layouts.outputs[o]);
                    writeln!(stores, "{pad}    out{o}[{at}] = {value}").unwrap();
                }

                locals = emitter.locals;
                write!(code, "{}{stores}", emitter.lines).unwrap();

                if r < last {
                    writeln!(code, "{}else:", " ".repeat(depth - 4)).unwrap();
                }
            }
        }
    }

    let used_ins = used(&code, "in", body.inputs().len());
    let used_outs = used(&code, "out", outputs.len());

    let unpack = |prefix: &str, indices: &[usize]| -> String {
        indices
            .iter()
            .enumerate()
            .map(|(i, k)| format!("    {prefix}{k} = {prefix}s[{i}]\n"))
            .collect()
    };

    let used_vars: Vec<Var> = used_ins
        .iter()
        .map(|&k| body.inputs()[k])
        .chain(used_outs.iter().map(|&k| outputs[k]))
        .collect();

    let used_spans: Vec<usize> = used_ins
        .iter()
        .map(|&k| layouts.spans[k])
        .chain(
            used_outs
                .iter()
                .map(|&k| layouts.spans[body.inputs().len() + k]),
        )
        .collect();

    let indices = |ks: &[usize]| -> String { ks.iter().map(|k| format!("{k}, ")).collect() };

    let source = format!(
        r#"import cutlass
import cutlass.cute as cute

from lumen.codegen.elementwise.cuda.kernel import FAST_MATH, vectors

# The math functions EPILOGUE calls: CuTe's, or their fast approximations under config.compiler.fast_math.
math = {math}

# The CuTe type each tensor is stored as (a bool's a byte) and the elements it spans: the fusion's used inputs,
# then its used outputs.
TYPES = ({types})
SPANS = ({spans})
INPUTS = {inputs}
ALL_INPUTS = {all_inputs}
ALL_OUTPUTS = {all_outputs}
USED_INS = ({used_in_indices})
USED_OUTS = ({used_out_indices})

# Elements of the product in a vector EPILOGUE takes.
VECTOR = {lanes}


@cute.jit
def EPILOGUE(ins, outs, acc, l, m, n, aligned: cutlass.Constexpr):
    """The fusion's outputs at the product's `VECTOR` elements `acc`, of batch `l`, row `m` and columns `n` on, its
    tensors `ins` and `outs` moved by vectors where they are read or written as the product when `aligned`."""
{unpack_ins}{unpack_outs}{code}"#,
        math = match crate::graph_compiler::config::config().fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
        types = used_vars
            .iter()
            .map(|&v| match body.type_of(v).dtype {
                DType::Bool => format!("{}, ", unsigned(8)),
                d => format!("{}, ", cute_type(d).expect("a CuTe dtype")),
            })
            .collect::<String>(),
        spans = used_spans
            .iter()
            .map(|n| format!("{n}, "))
            .collect::<String>(),
        inputs = used_ins.len(),
        all_inputs = body.inputs().len(),
        all_outputs = outputs.len(),
        used_in_indices = indices(&used_ins),
        used_out_indices = indices(&used_outs),
        unpack_ins = unpack("in", &used_ins),
        unpack_outs = unpack("out", &used_outs),
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    (format!("cuda_gemm_{:016x}", hasher.finish()), source)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub warps: usize,
    /// 0 for as many pipeline stages as fit at `warps`' default occupancy.
    pub stages: usize,
}

pub(crate) const CONFIGS: [Config; 24] = [
    Config {
        tile_m: 128,
        tile_n: 256,
        tile_k: 32,
        warps: 8,
        stages: 3,
    },
    Config {
        tile_m: 128,
        tile_n: 256,
        tile_k: 32,
        warps: 8,
        stages: 4,
    },
    Config {
        tile_m: 128,
        tile_n: 256,
        tile_k: 32,
        warps: 8,
        stages: 5,
    },
    Config {
        tile_m: 128,
        tile_n: 256,
        tile_k: 32,
        warps: 8,
        stages: 0,
    },
    Config {
        tile_m: 128,
        tile_n: 256,
        tile_k: 64,
        warps: 8,
        stages: 3,
    },
    Config {
        tile_m: 128,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 3,
    },
    Config {
        tile_m: 128,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 4,
    },
    Config {
        tile_m: 128,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 5,
    },
    Config {
        tile_m: 128,
        tile_n: 128,
        tile_k: 64,
        warps: 4,
        stages: 3,
    },
    Config {
        tile_m: 128,
        tile_n: 128,
        tile_k: 64,
        warps: 4,
        stages: 4,
    },
    Config {
        tile_m: 128,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 3,
    },
    Config {
        tile_m: 128,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 4,
    },
    Config {
        tile_m: 128,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 5,
    },
    Config {
        tile_m: 128,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 0,
    },
    Config {
        tile_m: 64,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 3,
    },
    Config {
        tile_m: 64,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 4,
    },
    Config {
        tile_m: 64,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 5,
    },
    Config {
        tile_m: 64,
        tile_n: 128,
        tile_k: 32,
        warps: 4,
        stages: 0,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 3,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 4,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 5,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        tile_k: 32,
        warps: 4,
        stages: 0,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        tile_k: 64,
        warps: 4,
        stages: 3,
    },
    Config {
        tile_m: 64,
        tile_n: 64,
        tile_k: 64,
        warps: 4,
        stages: 4,
    },
];

/// Below this, compile time per candidate dwarfs kernel runtime.
pub(crate) const TUNED_MACS: usize = 1 << 30;

const WIDE: Config = Config {
    tile_m: 128,
    tile_n: 256,
    tile_k: 32,
    warps: 8,
    stages: 0,
};

const NARROW: Config = Config {
    tile_m: 128,
    tile_n: 128,
    tile_k: 32,
    warps: 4,
    stages: 0,
};

pub(crate) fn untuned(batch: usize, m: usize, n: usize, sms: usize) -> Config {
    let tiles = batch * m.div_ceil(WIDE.tile_m) * n.div_ceil(WIDE.tile_n);

    match tiles >= sms {
        true => WIDE,
        false => NARROW,
    }
}

crate::autotune::python::config_class! {
    PyCudaGemmConfig(Config) = "CudaGemmConfig" {
        tile_m: usize,
        tile_n: usize,
        tile_k: usize,
        warps: usize,
        stages: usize = 0,
    }

    #[staticmethod]
    fn candidates() -> Vec<Self> {
        CONFIGS.iter().copied().map(PyCudaGemmConfig).collect()
    }
}

pub(crate) struct Gemm;

impl Kernel for Gemm {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = Config;

    fn configs(&self, step: &CudaStep) -> Vec<Config> {
        match macs(step) {
            Some(macs) if macs >= TUNED_MACS => CONFIGS.to_vec(),
            _ => Vec::new(),
        }
    }

    fn run(
        &self,
        step: &CudaStep,
        config: Option<&Config>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        let fused = match &step.primitive {
            Primitive::Fusion { body, .. } => gemm_dot(body).map(|dot| (body, dot)),
            _ => None,
        };

        let (dot, [lhs, rhs]) = match (&step.primitive, fused) {
            (p @ Primitive::DotGeneral { .. }, _) => (p, [0, 1]),
            (_, Some((body, dot))) => {
                let position = |v| {
                    body.inputs()
                        .iter()
                        .position(|&i| i == v)
                        .expect("an input")
                };
                (
                    &dot.primitive,
                    [position(dot.inputs[0]), position(dot.inputs[1])],
                )
            }
            _ => unreachable!("a matmul step or a GEMM fusion"),
        };

        let Primitive::DotGeneral {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            ..
        } = dot
        else {
            unreachable!("a matmul")
        };

        let gemm = crate::graph_compiler::python::cuda_gemm;

        let outputs: Vec<Tensor> = std::iter::once(out).chain(outs).cloned().collect();

        if outputs.iter().all(|t| t.numel() == 0) {
            return Ok(());
        }

        let rank = inputs[lhs].ndim();

        let order = |batch: &[usize], k: usize, lhs_side: bool| {
            let free = (0..rank)
                .find(|d| !batch.contains(d) && *d != k)
                .expect("a free dim");
            let mut dims = batch.to_vec();

            if lhs_side {
                dims.extend([free, k]);
            } else {
                dims.extend([k, free]);
            }

            dims
        };

        let a_order = order(lhs_batch, lhs_contracting[0], true);
        let b_order = order(rhs_batch, rhs_contracting[0], false);

        let a = match a_order.iter().enumerate().all(|(i, &d)| i == d) {
            true => inputs[lhs].clone(),
            false => inputs[lhs].permute(&a_order),
        };

        let b = match b_order.iter().enumerate().all(|(i, &d)| i == d) {
            true => inputs[rhs].clone(),
            false => inputs[rhs].permute(&b_order),
        };

        let Some((body, dot)) = fused else {
            return gemm(&a, &b, Output::Product(out), config);
        };

        let tensors: Vec<Tensor> = inputs.iter().chain(&outputs).map(Tensor::flat).collect();
        let (ins, outs) = tensors.split_at(inputs.len());

        let layouts = Layouts {
            inputs: inputs.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: outputs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: tensors.iter().map(Tensor::numel).collect(),
        };

        let code =
            crate::codegen::elementwise::cuda::generated(step, layouts, out.device().index())?;

        let output = Output::Epilogue {
            code: code.as_ref(),
            dtype: body.type_of(dot.output).dtype,
            inputs: ins,
            outputs: outs,
        };

        gemm(&a, &b, output, config)
    }
}

fn macs(step: &CudaStep) -> Option<usize> {
    let (dot, lhs, product) = match &step.primitive {
        p @ Primitive::DotGeneral { .. } => (p, &step.inputs[0].1, step.output.1.numel()),
        Primitive::Fusion { body, .. } => {
            let dot = gemm_dot(body)?;
            (
                &dot.primitive,
                body.type_of(dot.inputs[0]),
                body.type_of(dot.output).numel(),
            )
        }
        _ => return None,
    };

    let Primitive::DotGeneral {
        lhs_contracting, ..
    } = dot
    else {
        return None;
    };

    Some(product * lhs.shape[lhs_contracting[0]])
}
