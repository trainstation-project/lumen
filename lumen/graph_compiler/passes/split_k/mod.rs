#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use crate::graph::{Graph, Primitive, TensorType, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

pub(crate) const MAX_SPLIT: usize = 8;
const MIN_CHUNK: usize = 256;
const MIN_K: usize = 2048;
/// Whole 16-byte vector of 2-byte elements (M4 Pro, f32 300x20000x200: 32 chunks of 625 are 25% slower than 4 of 5000).
const CHUNK_ALIGN: usize = 8;

pub(crate) struct Rules<'a> {
    pub(crate) tiles: &'a dyn Fn(usize, usize) -> usize,
    pub(crate) target: usize,
    pub(crate) unsplit: &'a dyn Fn(&Primitive, &TensorType, &TensorType, &TensorType) -> bool,
    pub(crate) chunks: Option<&'a dyn Fn(usize, usize, usize) -> Option<usize>>,
}

pub(crate) fn split_k(graph: &Graph, rules: &Rules) -> Graph {
    let nodes = graph.nodes();

    let sliced = |v: Var| {
        nodes
            .iter()
            .any(|n| n.output == v && matches!(n.primitive, Primitive::Slice { .. }))
    };

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for node in nodes {
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        let apply =
            |out: &mut Graph, p: Primitive, ins: &[Var]| out.apply(p, ins).expect("well typed");

        let Primitive::DotGeneral {
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            accum_dtype,
            output_dtype,
            ..
        } = &node.primitive
        else {
            map[node.output] = apply(&mut out, node.primitive.clone(), &inputs);
            out.set_label(map[node.output], node.label);
            continue;
        };

        let (lhs, rhs) = (graph.type_of(node.inputs[0]), graph.type_of(node.inputs[1]));

        let split = match (&lhs_contracting[..], &rhs_contracting[..]) {
            (&[l], &[r])
                if lhs_batch.is_empty()
                    && accum_dtype.is_float()
                    && !node.inputs.iter().any(|&v| sliced(v))
                    && !(rules.unsplit)(&node.primitive, lhs, rhs, graph.type_of(node.output)) =>
            {
                let m = lhs.numel() / lhs.shape[l];
                let n = rhs.numel() / rhs.shape[r];
                let k = lhs.shape[l];

                let base = chunks((rules.tiles)(m, n), rules.target, k);
                let wanted = rules.chunks.and_then(|f| f(m, n, k));

                match (base, wanted) {
                    (Some(b), Some(w)) => divides(b.max(w), k),
                    (b, _) => b,
                }
                .map(|s| (l, r, s))
            }
            _ => None,
        };

        let Some((l, r, s)) = split else {
            map[node.output] = apply(&mut out, node.primitive.clone(), &inputs);
            out.set_label(map[node.output], node.label);
            continue;
        };

        let reshaped = |shape: &[usize], d: usize| {
            let mut shape = shape.to_vec();
            let k = shape[d];
            shape.splice(d..=d, [s, k / s]);
            Primitive::Reshape { new_sizes: shape }
        };

        let a = apply(&mut out, reshaped(&lhs.shape, l), &[inputs[0]]);
        let b = apply(&mut out, reshaped(&rhs.shape, r), &[inputs[1]]);

        let dot = Primitive::DotGeneral {
            lhs_contracting: vec![l + 1],
            rhs_contracting: vec![r + 1],
            lhs_batch: vec![l],
            rhs_batch: vec![r],
            accum_dtype: *accum_dtype,
            output_dtype: *accum_dtype,
        };

        let sum = Primitive::ReduceSum {
            axes: vec![0],
            accum_dtype: *accum_dtype,
        };

        let partials = apply(&mut out, dot, &[a, b]);
        out.set_label(partials, Some("dot_general (split-K)"));
        let mut value = apply(&mut out, sum, &[partials]);
        out.set_label(value, Some("reduce_sum (split-K)"));

        if output_dtype != accum_dtype {
            value = apply(
                &mut out,
                Primitive::Cast {
                    new_dtype: *output_dtype,
                },
                &[value],
            );
        }

        map[node.output] = value;
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

fn chunks(groups: usize, target: usize, k: usize) -> Option<usize> {
    if groups == 0 || 2 * groups >= target || k < MIN_K {
        return None;
    }

    let s = target.div_ceil(groups).next_power_of_two().min(MAX_SPLIT);
    divides(s, k)
}

pub(crate) fn divides(mut s: usize, k: usize) -> Option<usize> {
    while s >= 2 && (!k.is_multiple_of(s * CHUNK_ALIGN) || k / s < MIN_CHUNK) {
        s /= 2;
    }

    (s >= 2).then_some(s)
}

pub(crate) fn split<D: SplitRules>(graph: &Graph) -> Graph {
    let rules = Rules {
        tiles: &|m, n| D::tiles(m, n),
        target: D::TARGET,
        unsplit: &|dot, lhs, rhs, out| D::unsplit(dot, lhs, rhs, out),
        chunks: Some(&|m, n, k| D::chunks(m, n, k)),
    };

    split_k(graph, &rules)
}

pub(crate) trait SplitRules {
    const TARGET: usize;
    fn tiles(m: usize, n: usize) -> usize;
    fn unsplit(
        dot: &crate::graph::Primitive,
        lhs: &crate::graph::TensorType,
        rhs: &crate::graph::TensorType,
        out: &crate::graph::TensorType,
    ) -> bool;
    fn chunks(_m: usize, _n: usize, _k: usize) -> Option<usize> {
        None
    }
}

pub(crate) trait SplitsK {
    fn rewrite(graph: &mut Graph);
}

impl<D: SplitRules> SplitsK for D {
    fn rewrite(graph: &mut Graph) {
        *graph = split::<D>(graph);
    }
}

pub(crate) struct SplitK;

impl<D: SplitsK> CompilerPass<DeviceModule<'_, D>> for SplitK {
    fn name(&self) -> &'static str {
        crate::graph_compiler::passes::names::SPLIT_K
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::rewrite(m.graph_mut());
        Ok(())
    }
}
