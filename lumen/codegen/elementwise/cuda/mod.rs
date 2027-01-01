use std::collections::HashMap;
use std::fmt::Write;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::ElementwiseCodegen;
use crate::codegen::devices::cuda::{Cuda, cute_type, unsigned};
use crate::codegen::dot_general::GemmCodegen;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::cuda::Emitter;
use crate::codegen::kernel::Kernel;
use crate::codegen::kinds::gemm_dot;
use crate::codegen::store::triton::gather_index;
use crate::graph::Graph;
use crate::graph::{Primitive, TensorType, Var};
use crate::graph_compiler::passes::horizontal::segments;
use crate::plan::CudaStep;
use crate::plan::StepBase;
use crate::plan::step::Tensors;
use crate::{DType, Tensor};
use std::sync::Arc;

/// `(threads, step_bytes)`.
pub(crate) type Shape = (usize, usize);

pub(crate) const UNTUNED: Shape = (256, 16);

pub(crate) fn shapes() -> Vec<Shape> {
    let threads = (1..=8).map(|k| 128 * k);
    threads.flat_map(|t| [16, 32, 64].map(|b| (t, b))).collect()
}

pub(crate) struct Layouts {
    pub inputs: Vec<Vec<usize>>,
    pub outputs: Vec<Vec<usize>>,
    pub spans: Vec<usize>,
}

fn cuda_segments(body: &Graph) -> Vec<(usize, Vec<usize>)> {
    let grouped = segments(body);

    // A large single-segment grid already saturates the GPU and can keep shared loads together.
    let mut out = Vec::new();
    let mut producer: HashMap<Var, usize> = HashMap::new();

    for (i, node) in body.nodes().iter().enumerate() {
        producer.insert(node.output, i);
    }

    for (n, outs) in grouped {
        if n == 0 {
            continue;
        }

        if outs.len() == 1 || n >= 1 << 18 {
            out.push((n, outs));
            continue;
        }

        // Split independent outputs into separate segments so small horizontal fusions fill all SMs.
        let mut input_sets: Vec<std::collections::BTreeSet<Var>> = Vec::with_capacity(outs.len());

        for &k in &outs {
            let mut ins = std::collections::BTreeSet::new();
            let mut stack = vec![body.outputs()[k]];
            let mut seen = std::collections::BTreeSet::new();

            while let Some(v) = stack.pop() {
                if !seen.insert(v) {
                    continue;
                }

                match producer.get(&v) {
                    Some(&p) => stack.extend(&body.nodes()[p].inputs),
                    None => {
                        ins.insert(v);
                    }
                }
            }

            input_sets.push(ins);
        }

        let mut clusters: Vec<(std::collections::BTreeSet<Var>, Vec<usize>)> = Vec::new();

        for (k, ins) in outs.into_iter().zip(input_sets) {
            let mut merged = vec![k];
            let mut all_ins = ins;
            let mut idx = 0;

            while idx < clusters.len() {
                let shares = !all_ins.is_disjoint(&clusters[idx].0);

                if shares {
                    let (other_ins, other_ks) = clusters.swap_remove(idx);
                    all_ins.extend(other_ins);
                    merged.extend(other_ks);
                } else {
                    idx += 1;
                }
            }

            clusters.push((all_ins, merged));
        }

        for (_, ks) in clusters {
            out.push((n, ks));
        }
    }

    out
}

struct SharedGroup {
    /// Per-segment `(input_indices, output_index, numel)`.
    segments: Vec<(Vec<usize>, usize, usize)>,
    /// Canonical single-segment body (inputs match segment 0's input order, 1 output).
    template: Graph,
    in_types: Vec<DType>,
    out_type: DType,
}

/// Detects isomorphic contiguous pointwise segments so horizontal fusions share one body.
fn shared_group(
    body: &Graph,
    segs: &[(usize, Vec<usize>)],
    layouts: &Layouts,
) -> Option<SharedGroup> {
    if segs.len() < 2 || segs.iter().any(|(_, outs)| outs.len() != 1) {
        return None;
    }

    let mut producer: HashMap<Var, usize> = HashMap::new();

    for (i, node) in body.nodes().iter().enumerate() {
        producer.insert(node.output, i);
    }

    let is_layout = |p: &Primitive| {
        matches!(
            p,
            Primitive::Reshape { .. }
                | Primitive::BroadcastInDim { .. }
                | Primitive::Transpose { .. }
                | Primitive::Slice { .. }
                | Primitive::Iota { .. }
                | Primitive::SwapPairs { .. }
                | Primitive::Gather { .. }
                | Primitive::Concatenate { .. }
        )
    };

    #[derive(PartialEq, Eq)]
    enum Ref {
        Input(usize),
        Node(usize),
    }

    #[derive(PartialEq, Eq)]
    struct Sig {
        kind: String,
        dtype: DType,
        args: Vec<Ref>,
    }

    let mut ref_sig: Option<(Vec<Sig>, Vec<DType>, DType)> = None;
    let mut template: Option<Graph> = None;
    let mut out_segs: Vec<(Vec<usize>, usize, usize)> = Vec::with_capacity(segs.len());

    for &(n, ref outs) in segs {
        let out_idx = outs[0];
        let out_var = body.outputs()[out_idx];
        let out_ty = body.type_of(out_var);

        if layouts.outputs[out_idx] != crate::tensor::contiguous_strides(&out_ty.shape) {
            return None;
        }

        // Collect reachable nodes in post-order (deterministic by DFS over operand order).
        let mut visited: HashMap<Var, bool> = HashMap::new();
        let mut order: Vec<usize> = Vec::new();
        let mut inputs: Vec<Var> = Vec::new();

        fn visit(
            body: &Graph,
            producer: &HashMap<Var, usize>,
            v: Var,
            visited: &mut HashMap<Var, bool>,
            order: &mut Vec<usize>,
            inputs: &mut Vec<Var>,
        ) {
            if visited.contains_key(&v) {
                return;
            }
            visited.insert(v, true);

            match producer.get(&v) {
                Some(&p) => {
                    for &u in &body.nodes()[p].inputs {
                        visit(body, producer, u, visited, order, inputs);
                    }
                    order.push(p);
                }
                None => {
                    inputs.push(v);
                }
            }
        }

        visit(
            body,
            &producer,
            out_var,
            &mut visited,
            &mut order,
            &mut inputs,
        );

        if order.is_empty() {
            return None;
        }

        let mut in_indices = Vec::with_capacity(inputs.len());
        let mut in_dtypes = Vec::with_capacity(inputs.len());
        let mut in_pos: HashMap<Var, usize> = HashMap::new();

        for (pos, &v) in inputs.iter().enumerate() {
            let k = body.inputs().iter().position(|&iv| iv == v)?;
            let ty = body.type_of(v);

            if ty.numel() != n || layouts.inputs[k] != crate::tensor::contiguous_strides(&ty.shape)
            {
                return None;
            }

            in_pos.insert(v, pos);
            in_indices.push(k);
            in_dtypes.push(ty.dtype);
        }

        let mut node_pos: HashMap<Var, usize> = HashMap::new();
        let mut sigs = Vec::with_capacity(order.len());

        for (pos, &ni) in order.iter().enumerate() {
            let node = &body.nodes()[ni];

            if is_layout(&node.primitive) {
                return None;
            }

            let args = node
                .inputs
                .iter()
                .map(|v| {
                    if let Some(&p) = in_pos.get(v) {
                        Some(Ref::Input(p))
                    } else {
                        node_pos.get(v).map(|&p| Ref::Node(p))
                    }
                })
                .collect::<Option<Vec<Ref>>>()?;

            let ty = body.type_of(node.output);

            if ty.numel() != n
                && !(ty.numel() == 1 && matches!(node.primitive, Primitive::Full { .. }))
            {
                return None;
            }

            node_pos.insert(node.output, pos);
            sigs.push(Sig {
                kind: format!("{:?}", node.primitive),
                dtype: ty.dtype,
                args,
            });
        }

        match &ref_sig {
            None => {
                // Build canonical single-segment body from segment 0.
                let mut g = Graph::new();
                let mut var_map: HashMap<Var, Var> = HashMap::new();

                for &v in &inputs {
                    var_map.insert(v, g.input(body.type_of(v).clone()));
                }

                for &ni in &order {
                    let node = &body.nodes()[ni];
                    let mapped: Vec<Var> = node.inputs.iter().map(|v| var_map[v]).collect();
                    let nv = g
                        .apply(node.primitive.clone(), &mapped)
                        .expect("a valid canonical op");
                    var_map.insert(node.output, nv);
                }

                g.set_outputs(&[var_map[&out_var]])
                    .expect("a single canonical output");
                template = Some(g);
                ref_sig = Some((sigs, in_dtypes, out_ty.dtype));
            }
            Some((r_sigs, r_in, r_out)) => {
                if &sigs != r_sigs || &in_dtypes != r_in || out_ty.dtype != *r_out {
                    return None;
                }
            }
        }

        out_segs.push((in_indices, out_idx, n));
    }

    let (_, in_types, out_type) = ref_sig?;

    Some(SharedGroup {
        segments: out_segs,
        template: template?,
        in_types,
        out_type,
    })
}

fn emit_shared(
    group: &SharedGroup,
    by_value: &[bool],
    total_ins: usize,
    total_outs: usize,
) -> Result<(String, String), String> {
    let arity = group.in_types.len();
    let seg_count = group.segments.len();
    let seg_by_value: Vec<bool> = group.segments[0].0.iter().map(|&k| by_value[k]).collect();

    let mut emitter = Emitter::new(&group.template, &seg_by_value);
    emitter.indent = " ".repeat(4);
    let out_v = group.template.outputs()[0];
    let raw = emitter.value(out_v, "j".into());
    let value = match group.out_type {
        DType::Bool => format!("cutlass.Boolean({raw}).to(cutlass.Uint8)"),
        _ => raw,
    };

    let mut select = String::new();
    let mut counts = String::new();
    let mut prev = String::new();

    for (s, (_, _, n)) in group.segments.iter().enumerate() {
        write!(counts, "{n}, ").unwrap();
        let blocks_s = format!("(({n} + tile - 1) // tile)");

        if s + 1 < seg_count {
            match s {
                0 => writeln!(select, "    b{s} = {blocks_s}").unwrap(),
                _ => writeln!(select, "    b{s} = {prev} + {blocks_s}").unwrap(),
            }
            prev = format!("b{s}");
        }
    }

    for (s, (in_ks, out_k, n)) in group.segments.iter().enumerate() {
        let in_list: String = in_ks.iter().map(|k| format!("ins[{k}], ")).collect();

        if s == 0 {
            writeln!(select, "    sel_ins = [{in_list}]").unwrap();
            writeln!(select, "    sel_out = outs[{out_k}]").unwrap();
            writeln!(select, "    seg_n = Index({n})").unwrap();
            writeln!(select, "    local_block = bid").unwrap();
            writeln!(select, "    if bid < b0:\n        pass").unwrap();
        } else {
            let cond = if s + 1 == seg_count {
                "else:".to_string()
            } else {
                format!("elif bid < b{s}:")
            };
            writeln!(select, "    {cond}").unwrap();
            for (pos, &k) in in_ks.iter().enumerate() {
                writeln!(select, "        sel_ins[{pos}] = ins[{k}]").unwrap();
            }
            writeln!(select, "        sel_out = outs[{out_k}]").unwrap();
            writeln!(select, "        seg_n = Index({n})").unwrap();
            writeln!(select, "        local_block = bid - b{}", s - 1).unwrap();
        }
    }

    // Rewrite `fin{k}[v]` -> `fin{k}[j]` because SharedElementwiseKernel passes element index directly.
    let body_code = format!("{}    fout0[j] = {value}\n", emitter.lines).replace("[v]", "[j]");

    let unpack = |prefix: &str, count: usize| -> String {
        (0..count)
            .map(|k| format!("    {prefix}{k} = {prefix}s[{k}]\n"))
            .collect()
    };

    let names = |prefix: &str, count: usize| -> Vec<String> {
        (0..count).map(|k| format!("{prefix}{k}")).collect()
    };

    let (ins, outs) = (names("in", total_ins), names("out", total_outs));
    let type_str = |d: DType| match d {
        DType::Bool => unsigned(8),
        d => cute_type(d).expect("a CuTe dtype"),
    };
    let in_types_str: String = group
        .in_types
        .iter()
        .map(|&d| format!("{}, ", type_str(d)))
        .collect();
    let out_type_str = type_str(group.out_type);

    let source = format!(
        r#"import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from lumen.codegen.elementwise.cuda.kernel import FAST_MATH, SharedElementwiseKernel

math = {math}


@cute.jit
def SELECT(ins, outs, bid, tile, Index):
{select}    return sel_ins, sel_out, seg_n, local_block


@cute.jit
def BODY(fins, fout0, j):
{unpack_fins}{body_code}

@cute.jit
def launch(
    {tensors},
    blocks: Int32,
    stream: cuda.CUstream,
    vectorized: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    step_bytes: cutlass.Constexpr,
):
    kernel = SharedElementwiseKernel(SELECT, BODY, ({counts}), ({in_types_str}), {out_type_str}, vectorized, threads, step_bytes)
    kernel.launch([{ins}], [{outs}], blocks, stream)
"#,
        math = match crate::graph_compiler::config::config().fast_math {
            true => "FAST_MATH",
            false => "cute.math",
        },
        unpack_fins = unpack("fin", arity),
        tensors = [ins.clone(), outs.clone()].concat().join(", "),
        ins = ins.join(", "),
        outs = outs.join(", "),
    );

    let mut hasher = DefaultHasher::new();
    source.hash(&mut hasher);

    Ok((format!("cuda_shared_ew_{:016x}", hasher.finish()), source))
}

impl ElementwiseCodegen for Cuda {
    type Code = (String, String);
    type Schedule = Layouts;

    fn elementwise(
        body: &Graph,
        by_value: &[bool],
        _: &HashMap<usize, (usize, Vec<usize>)>,
        layouts: &Layouts,
    ) -> Result<(String, String), String> {
        let mut emitter = Emitter::new(body, by_value);
        emitter.strides = layouts.inputs.clone();
        emitter.indent = " ".repeat(8);

        let segments: Vec<(usize, Vec<usize>)> = cuda_segments(body);

        if let Some(group) = shared_group(body, &segments, layouts) {
            return emit_shared(&group, by_value, body.inputs().len(), body.outputs().len());
        }

        let mut code = String::new();
        let (mut fragments_in, mut fragments_out) = (String::new(), String::new());
        let mut contiguous = String::new();

        for (s, (_, outputs)) in segments.iter().enumerate() {
            // Values computed in another segment's branch aren't defined in this one.
            emitter.values.clear();
            emitter.indices.clear();
            emitter.lines.clear();
            emitter.fragments.clear();
            emitter.scattered = false;

            let mut stores = String::new();
            let mut written = Vec::new();

            for &k in outputs {
                let v = body.outputs()[k];
                let value = emitter.value(v, "j".into());

                let value = match body.type_of(v).dtype {
                    DType::Bool => format!("cutlass.Boolean({value}).to(cutlass.Uint8)"),
                    _ => value,
                };

                let at = gather_index("j", &body.type_of(v).shape, &layouts.outputs[k]);

                match at == "j" {
                    true => {
                        written.push(k);
                        writeln!(stores, "        fout{k}[v] = {value}").unwrap();
                    }
                    false => writeln!(stores, "        out{k}[{at}] = {value}").unwrap(),
                }
            }

            let listed = |ks: &mut dyn Iterator<Item = usize>| -> String {
                format!("({}), ", ks.map(|k| format!("{k}, ")).collect::<String>())
            };

            fragments_in += &listed(&mut emitter.fragments.iter().copied());
            fragments_out += &listed(&mut written.into_iter());
            contiguous += if emitter.scattered {
                "False, "
            } else {
                "True, "
            };

            write!(
                code,
                "    if cutlass.const_expr(SEGMENT == {s}):\n{}{stores}",
                emitter.lines
            )
            .unwrap();
        }

        let unpack = |prefix: &str, count: usize| -> String {
            (0..count)
                .map(|k| format!("    {prefix}{k} = {prefix}s[{k}]\n"))
                .collect::<String>()
        };

        let names = |prefix: &str, count: usize| -> Vec<String> {
            (0..count).map(|k| format!("{prefix}{k}")).collect()
        };

        let (ins, outs) = (
            names("in", body.inputs().len()),
            names("out", body.outputs().len()),
        );
        let counts: Vec<String> = segments.iter().map(|(n, _)| format!("{n}, ")).collect();

        let source = format!(
            r#"import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from lumen.codegen.elementwise.cuda.kernel import FAST_MATH, ElementwiseKernel

# The math functions BODY calls: CuTe's, or their fast approximations under config.compiler.fast_math.
math = {math}


@cute.jit
def BODY(ins, outs, fins, fouts, j, v, SEGMENT: cutlass.Constexpr):
    """Every output of segment `SEGMENT` at flat index `j`, the tensors read and written at `j` through
    `fins` and `fouts` at `v`."""
{unpack_ins}{unpack_outs}{unpack_fins}{unpack_fouts}{code}

@cute.jit
def launch(
    {tensors},
    blocks: Int32,
    stream: cuda.CUstream,
    vectorized: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    step_bytes: cutlass.Constexpr,
):
    """Runs the fusion's `ElementwiseKernel` on `blocks` blocks on `stream`, with vector loads and stores
    when `vectorized` (every tensor 16-byte aligned), its blocks of `threads` threads each moving `step_bytes`
    of its widest tensor a step."""
    kernel = ElementwiseKernel(BODY, ({counts}), ({types}), ({spans}), ({fragments_in}), ({fragments_out}), ({contiguous}), vectorized, threads, step_bytes)
    kernel.launch([{ins}], [{outs}], blocks, stream)
"#,
            math = match crate::graph_compiler::config::config().fast_math {
                true => "FAST_MATH",
                false => "cute.math",
            },
            unpack_ins = unpack("in", ins.len()),
            unpack_outs = unpack("out", outs.len()),
            unpack_fins = unpack("fin", ins.len()),
            unpack_fouts = unpack("fout", outs.len()),
            fragments_in = fragments_in,
            fragments_out = fragments_out,
            contiguous = contiguous,
            types = body
                .inputs()
                .iter()
                .chain(body.outputs())
                .map(|&v| match body.type_of(v).dtype {
                    DType::Bool => format!("{}, ", unsigned(8)),
                    d => format!("{}, ", cute_type(d).expect("a CuTe dtype")),
                })
                .collect::<String>(),
            spans = layouts
                .spans
                .iter()
                .map(|n| format!("{n}, "))
                .collect::<String>(),
            tensors = [ins.clone(), outs.clone()].concat().join(", "),
            counts = counts.concat(),
            ins = ins.join(", "),
            outs = outs.join(", "),
        );

        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);

        Ok((format!("cuda_elementwise_{:016x}", hasher.finish()), source))
    }
}

pub(crate) fn blocks(n: usize, widest: usize, (threads, step_bytes): Shape) -> usize {
    let per_thread = (step_bytes / widest).max(1);
    n.div_ceil(threads * per_thread).max(1)
}

pub(crate) fn total_blocks(segments: &[usize], widest: usize, shape: Shape) -> usize {
    segments.iter().map(|&n| blocks(n, widest, shape)).sum()
}

pub(crate) struct Elementwise;

impl Kernel for Elementwise {
    type Step = CudaStep;
    type Buffers = Tensors;
    type Config = ();

    fn run(
        &self,
        step: &CudaStep,
        _: Option<&()>,
        (inputs, out, outs, _scratch): &Tensors,
    ) -> Result<(), String> {
        let launch = crate::graph_compiler::python::cuda_launch;

        let outputs: Vec<&Tensor> = std::iter::once(out).chain(outs).collect();
        let seg_counts: Vec<usize> = match &step.primitive {
            Primitive::Fusion { body, .. } if gemm_dot(body).is_none() => {
                cuda_segments(body).into_iter().map(|(n, _)| n).collect()
            }
            _ => {
                let n = outputs.iter().map(|t| t.numel()).max().unwrap_or(0);
                if n > 0 { vec![n] } else { Vec::new() }
            }
        };

        if seg_counts.is_empty() {
            return Ok(());
        }

        let tensors: Vec<Tensor> = inputs
            .iter()
            .chain(outputs.iter().copied())
            .map(Tensor::flat)
            .collect();

        let layouts = Layouts {
            inputs: inputs.iter().map(|t| t.strides().to_vec()).collect(),
            outputs: outputs.iter().map(|t| t.strides().to_vec()).collect(),
            spans: tensors.iter().map(Tensor::numel).collect(),
        };

        let code = crate::codegen::elementwise::cuda::generated(step, layouts)?;
        let (name, source) = code.as_ref();
        launch(name, source, &tensors, outputs.len(), &seg_counts)
    }
}

pub(crate) fn generated(
    step: &StepBase,
    layouts: Layouts,
) -> Result<Arc<(String, String)>, String> {
    let key = layouts
        .inputs
        .iter()
        .chain(&layouts.outputs)
        .chain(std::iter::once(&layouts.spans))
        .fold(0u64, |h, s| {
            use std::hash::{Hash, Hasher};

            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            (h, s).hash(&mut hasher);
            hasher.finish()
        });

    step.memo.get(key, || {
        let by_value = vec![false; layouts.inputs.len()];

        let body = match &step.primitive {
            Primitive::Fusion { body, .. } => match gemm_dot(body) {
                Some(dot) => return Cuda::gemm(body, dot, &by_value, &layouts),
                None => body.clone(),
            },
            Primitive::Reshape { new_sizes } => copy_body(&step.inputs[0].1, new_sizes),
            p => {
                return Err(format!(
                    "{}: the CUDA backend has no kernel for it yet",
                    p.name()
                ));
            }
        };

        Cuda::elementwise(&body, &by_value, &Default::default(), &layouts)
    })
}

pub(crate) fn extent(shape: &[usize], strides: &[usize]) -> usize {
    match shape.contains(&0) {
        true => 0,
        false => {
            shape
                .iter()
                .zip(strides)
                .map(|(&n, &s)| (n - 1) * s)
                .sum::<usize>()
                + 1
        }
    }
}

pub(crate) fn copy_body(x: &TensorType, shape: &[usize]) -> Graph {
    let mut body = Graph::new();
    let input = body.input(x.clone());

    let output = body
        .apply(
            Primitive::Reshape {
                new_sizes: shape.to_vec(),
            },
            &[input],
        )
        .expect("a reshape of the copied value");

    body.set_outputs(&[output]).expect("the copied value");
    body
}
