mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
pub(crate) mod tpu;
mod triton;

use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::passes::CompilerPass;
use crate::graph_compiler::passes::alone::wrapped;

/// Cheap elementwise/layout ops fuse into consumers anyway, so only standalone kernels are worth placing.
pub(crate) fn worth(producer: &Node) -> bool {
    let layout = matches!(
        producer.primitive,
        Primitive::Reshape { .. }
            | Primitive::Transpose { .. }
            | Primitive::BroadcastInDim { .. }
            | Primitive::Slice { .. }
    );

    !(layout || crate::graph_compiler::elementwise(&producer.primitive))
}

pub(crate) fn in_place_concats(
    graph: &Graph,
    writes: impl Fn(&Node, usize, &Node, usize) -> bool,
    worth: impl Fn(&Node, usize, &Node, usize) -> bool,
) -> Vec<usize> {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let mut live = vec![false; graph.types.len()];
    graph.outputs().iter().for_each(|&v| live[v] = true);
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate().rev() {
        if live[node.output] {
            for &v in &node.inputs {
                live[v] = true;
                readers[v].push(i);
            }
        }
    }

    let mut concats = Vec::new();

    for (c, node) in nodes.iter().enumerate() {
        if !live[node.output] || !matches!(node.primitive, Primitive::Concatenate { .. }) {
            continue;
        }

        let placed = node
            .inputs
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                let other =
                    |r: &&usize| !matches!(nodes[**r].primitive, Primitive::FusionOutput { .. });

                let alone =
                    readers[v].iter().filter(other).eq([&c]) && !graph.outputs().contains(&v);

                let once = node.inputs.iter().filter(|&&u| u == v).count() == 1;
                let p = producer[v].filter(|_| alone && once)?;

                // An operand a fusion makes as its output `index` is that fusion's to write.
                let (f, index) = match nodes[p].primitive {
                    Primitive::FusionOutput { index, .. } => (producer[nodes[p].inputs[0]]?, index),
                    _ => (p, 0),
                };

                writes(node, k, &nodes[f], index).then(|| worth(node, k, &nodes[f], index))
            })
            .collect::<Option<Vec<bool>>>();

        if placed.is_some_and(|worth| worth.contains(&true)) {
            concats.push(c);
        }
    }

    concats
}

pub(crate) trait Slots: crate::graph_compiler::passes::Module {
    fn writes(
        &self,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
        index: usize,
    ) -> bool;

    fn worth(
        &self,
        _concat: &crate::graph::Node,
        _k: usize,
        producer: &crate::graph::Node,
        _index: usize,
    ) -> bool {
        crate::graph_compiler::passes::place_concats::worth(producer)
    }
}

pub(crate) trait Rechecks: Slots + crate::graph_compiler::passes::alone::Lone {
    fn written(
        &self,
        concat: &crate::graph::Node,
        k: usize,
        producer: &crate::graph::Node,
        index: usize,
    ) -> bool;
}

pub(crate) struct PlaceConcats;

impl<M: Slots> CompilerPass<M> for PlaceConcats {
    fn name(&self) -> &'static str {
        super::names::PLACE_CONCATS
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        let concats = in_place_concats(
            m.graph(),
            |c, k, p, index| m.writes(c, k, p, index),
            |c, k, p, index| m.worth(c, k, p, index),
        );

        for c in concats {
            if let Primitive::Concatenate { in_place, .. } = &mut m.graph_mut().nodes[c].primitive {
                *in_place = true;
            }
        }

        Ok(())
    }
}

pub(crate) struct Concats;

impl<M: Rechecks> CompilerPass<M> for Concats {
    fn name(&self) -> &'static str {
        super::names::CONCATS
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        let valid = in_place_concats(
            m.graph(),
            |c, k, p, index| m.written(c, k, p, index),
            |_, _, p, _| worth(p),
        );

        let mut unmarked = false;

        for (i, node) in m.graph_mut().nodes.iter_mut().enumerate() {
            if let Primitive::Concatenate { in_place, .. } = &mut node.primitive
                && *in_place
                && !valid.contains(&i)
            {
                *in_place = false;
                unmarked = true;
            }
        }

        if unmarked {
            let copying = |n: &Node| {
                matches!(
                    n.primitive,
                    Primitive::Concatenate {
                        in_place: false,
                        ..
                    }
                )
            };

            let graph = m.graph().clone();
            *m.graph_mut() = wrapped(&graph, &[], copying, M::kernel);
        }

        Ok(())
    }
}
