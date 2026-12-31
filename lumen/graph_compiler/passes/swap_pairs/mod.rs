use super::names::SWAP_PAIRS;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::passes::{CompilerPass, IdentityPass, Module};
use crate::{DType, Scalar};

mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

pub(crate) struct SwapPairs;

impl<D: Device + IdentityPass<SwapPairs>> CompilerPass<DeviceModule<'_, D>> for SwapPairs {
    fn name(&self) -> &'static str {
        SWAP_PAIRS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::rewrite(m.graph_mut());
        Ok(())
    }
}

fn swap_of(graph: &Graph, producer: &[Option<usize>], node: &Node) -> Option<(Var, usize, bool)> {
    let Primitive::Concatenate { dimension, .. } = node.primitive else {
        return None;
    };

    let [a, b] = node.inputs[..] else {
        return None;
    };

    let part = |v: Var, negated: bool| {
        let mut slice = &graph.nodes()[producer[v]?];
        let mut sign = false;

        // A negated part is undone by a sign multiply, so only for floats.
        if negated
            && matches!(slice.primitive, Primitive::Neg)
            && graph.type_of(slice.output).dtype.is_float()
        {
            slice = &graph.nodes()[producer[slice.inputs[0]]?];
            sign = true;
        }

        let Primitive::Slice {
            start_indices,
            limit_indices,
            ..
        } = &slice.primitive
        else {
            return None;
        };

        let p = slice.inputs[0];
        let shape = &graph.type_of(p).shape;
        let last = shape.len().checked_sub(1)?;
        let half = shape[last] / 2;

        let whole = (0..last).all(|d| start_indices[d] == 0 && limit_indices[d] == shape[d]);
        let fits = dimension == last && whole && half.is_power_of_two() && shape[last] == 2 * half;
        let from = start_indices[last];

        (fits && limit_indices[last] == from + half).then_some((p, from / half.max(1), half, sign))
    };

    let (p, high, half, negated) = part(a, true)?;
    let (q, low, _, _) = part(b, false)?;

    (p == q && high == 1 && low == 0).then_some((p, half, negated))
}

pub(crate) fn swapped(graph: &Graph) -> Option<Graph> {
    let mut producer = vec![None; graph.types.len()];

    for (i, node) in graph.nodes().iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let swaps: Vec<Option<(Var, usize, bool)>> = graph
        .nodes()
        .iter()
        .map(|node| swap_of(graph, &producer, node))
        .collect();

    if swaps.iter().all(Option::is_none) {
        return None;
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for (node, swap) in graph.nodes().iter().zip(&swaps) {
        out.set_origin(node);

        let Some(&(p, distance, negated)) = swap.as_ref() else {
            let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

            map[node.output] = out
                .apply(node.primitive.clone(), &inputs)
                .expect("a node of the graph");

            continue;
        };

        let swapped = out
            .apply(Primitive::SwapPairs { distance }, &[map[p]])
            .expect("a swap keeps its operand's type");

        map[node.output] = match negated {
            false => swapped,
            true => signed(&mut out, swapped, distance),
        };
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("the graph's outputs");
    Some(out.prune().0)
}

fn signed(out: &mut Graph, x: Var, distance: usize) -> Var {
    let ty = out.type_of(x).clone();
    let last = ty.shape.len() - 1;
    let mut apply = |p: Primitive, args: &[Var]| out.apply(p, args).expect("the sign's nodes");
    let mut row = vec![1; last];
    row.push(ty.shape[last]);

    let full = |value: Scalar, dtype: DType| Primitive::Full {
        shape: row.clone(),
        fill_value: value,
        dtype,
    };

    let at = apply(
        Primitive::Iota {
            dtype: DType::I32,
            shape: row.clone(),
            dimension: last,
        },
        &[],
    );

    let bound = apply(full(Scalar::Int(distance as i64), DType::I32), &[]);
    let first = apply(Primitive::Lt, &[at, bound]);
    let minus = apply(full(Scalar::Float(-1.0), ty.dtype), &[]);
    let plus = apply(full(Scalar::Float(1.0), ty.dtype), &[]);
    let sign = apply(Primitive::Select, &[first, minus, plus]);

    let spread = apply(
        Primitive::BroadcastInDim {
            shape: ty.shape.clone(),
            broadcast_dimensions: (0..=last).collect(),
        },
        &[sign],
    );

    apply(Primitive::Mul, &[x, spread])
}
