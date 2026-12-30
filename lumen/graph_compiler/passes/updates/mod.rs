#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use crate::DType;
use crate::graph::{Graph, Node, Primitive, UPDATES, Var, intern};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};
use crate::tensor::scalar::Scalar;

fn constant(graph: &Graph, producer: &[Option<usize>], v: Var) -> bool {
    producer[v].is_some_and(|p| {
        matches!(
            &graph.nodes()[p].primitive,
            Primitive::Full { shape, fill_value: Scalar::Int(_), dtype: DType::I32 } if shape.is_empty()
        )
    })
}

fn chains(graph: &Graph, most: usize) -> Vec<Vec<usize>> {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];
    let mut readers = vec![0usize; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
        node.inputs.iter().for_each(|&v| readers[v] += 1);
    }

    let fixed = |node: &Node| {
        matches!(node.primitive, Primitive::DynamicUpdateSlice)
            && node.inputs[2..]
                .iter()
                .all(|&v| constant(graph, &producer, v))
    };

    let mut chain_of: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut chains: Vec<Vec<usize>> = Vec::new();

    for (i, node) in nodes.iter().enumerate() {
        if !fixed(node) {
            continue;
        }

        let operand = node.inputs[0];

        let joined = producer[operand].filter(|&p| {
            fixed(&nodes[p])
                && readers[operand] == 1
                && !graph.outputs().contains(&operand)
                && graph.type_of(nodes[p].inputs[1]) == graph.type_of(node.inputs[1])
        });

        match joined
            .and_then(|p| chain_of[p])
            .filter(|&c| chains[c].len() < most)
        {
            Some(c) => {
                chains[c].push(i);
                chain_of[i] = Some(c);
            }
            None => {
                chain_of[i] = Some(chains.len());
                chains.push(vec![i]);
            }
        }
    }

    chains
}

fn body(graph: &Graph, chain: &[usize]) -> Graph {
    let nodes = graph.nodes();
    let mut out = Graph::new();
    let mut value = out.input(graph.type_of(nodes[chain[0]].inputs[0]).clone());

    let updates: Vec<Var> = chain
        .iter()
        .map(|&d| out.input(graph.type_of(nodes[d].inputs[1]).clone()))
        .collect();

    let producer = |v: Var| nodes.iter().find(|n| n.output == v).expect("a constant");

    for (&d, &u) in chain.iter().zip(&updates) {
        let mut operands = vec![value, u];

        for &v in &nodes[d].inputs[2..] {
            operands.push(
                out.apply(producer(v).primitive.clone(), &[])
                    .expect("a start"),
            );
        }

        value = out
            .apply(Primitive::DynamicUpdateSlice, &operands)
            .expect("an update");
    }

    out.set_outputs(&[value]).expect("the updated operand");
    out
}

pub(crate) fn starts(body: &Graph) -> Vec<(Var, Vec<i64>)> {
    let producer = |v: Var| body.nodes().iter().find(|n| n.output == v);

    body.nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::DynamicUpdateSlice))
        .map(|n| {
            let starts = n.inputs[2..]
                .iter()
                .map(|&v| match producer(v).map(|p| &p.primitive) {
                    Some(Primitive::Full {
                        fill_value: Scalar::Int(i),
                        ..
                    }) => *i,
                    _ => unreachable!("a constant start"),
                })
                .collect();

            (n.inputs[1], starts)
        })
        .collect()
}

pub(crate) trait Merges {
    const LEAST: usize;
    const MOST: usize = usize::MAX;
}

pub(crate) struct Updates {
    pub(crate) least: usize,
    pub(crate) most: usize,
}

impl Updates {
    pub(crate) fn of<D: Merges>() -> Self {
        Updates {
            least: D::LEAST,
            most: D::MOST,
        }
    }
}

impl<D> CompilerPass<DeviceModule<'_, D>> for Updates {
    fn name(&self) -> &'static str {
        "dynamic_update_slices"
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        let graph = m.graph();
        let (least, most) = (self.least, self.most);

        let mut chains = chains(graph, most);
        chains.retain(|c| c.len() >= least);

        if chains.is_empty() {
            return Ok(());
        }

        let nodes = graph.nodes();
        let mut last: Vec<Option<usize>> = vec![None; nodes.len()];
        let mut merged = vec![false; nodes.len()];

        for (c, chain) in chains.iter().enumerate() {
            chain.iter().for_each(|&d| merged[d] = true);
            last[*chain.last().expect("a chain")] = Some(c);
        }

        let mut out = Graph::new();
        let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

        for &v in graph.inputs() {
            map[v] = out.input(graph.type_of(v).clone());
        }

        for (i, node) in nodes.iter().enumerate() {
            if merged[i] && last[i].is_none() {
                continue;
            }

            out.set_origin(node);

            if let Some(c) = last[i] {
                let chain = &chains[c];

                let reads: Vec<Var> = std::iter::once(nodes[chain[0]].inputs[0])
                    .chain(chain.iter().map(|&d| nodes[d].inputs[1]))
                    .map(|v| map[v])
                    .collect();

                let fused = Primitive::Fusion {
                    name: UPDATES.into(),
                    label: intern(format!("{}x dynamic_update_slice", chain.len())),
                    body: body(graph, chain),
                };

                map[node.output] = out.apply(fused, &reads).expect("the updated operand");
                continue;
            }

            let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

            map[node.output] = out
                .apply(node.primitive.clone(), &inputs)
                .expect("a node of the graph");

            out.set_label(map[node.output], node.label);
        }

        let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
        out.set_outputs(&outputs).expect("values of the graph");

        *m.graph_mut() = out;
        Ok(())
    }
}

/// Returns `(clamped starts, overlapping later updates)` so parallel writes match sequential order.
pub(crate) fn overlaps(
    x: &[usize],
    update: &[usize],
    starts: &[Vec<i64>],
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let clamped: Vec<Vec<usize>> = starts
        .iter()
        .map(|s| {
            s.iter()
                .zip(x.iter().zip(update))
                .map(|(&s, (&n, &k))| s.clamp(0, (n - k) as i64) as usize)
                .collect()
        })
        .collect();

    let meet = |a: &[usize], b: &[usize]| {
        a.iter()
            .zip(b)
            .zip(update)
            .all(|((&a, &b), &k)| a < b + k && b < a + k)
    };

    clamped
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let later = (k + 1..clamped.len())
                .filter(|&l| meet(s, &clamped[l]))
                .collect();

            (s.clone(), later)
        })
        .collect()
}
