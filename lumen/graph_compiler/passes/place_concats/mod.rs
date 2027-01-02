mod cpu;
pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod tpu;
pub(crate) mod triton;

use crate::graph::{Graph, Node, Primitive};
use crate::graph_compiler::passes::CompilerPass;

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

                let mut cur = v;
                let mut reader = c;

                let mut p = loop {
                    let alone = readers[cur].iter().filter(other).eq([&reader])
                        && !graph.outputs().contains(&cur);
                    let once = cur != v || node.inputs.iter().filter(|&&u| u == v).count() == 1;
                    let idx = producer[cur].filter(|_| alone && once)?;

                    if matches!(node.primitive, Primitive::Concatenate { dimension: 0, .. })
                        && matches!(nodes[idx].primitive, Primitive::Reshape { .. })
                    {
                        reader = idx;
                        cur = nodes[idx].inputs[0];
                        continue;
                    }

                    break idx;
                };

                // An operand a fusion makes as its output `index` is that fusion's to write.
                let (f, index) = match nodes[p].primitive {
                    Primitive::FusionOutput { index, .. } => (producer[nodes[p].inputs[0]]?, index),
                    _ => (p, 0),
                };

                p = f;
                writes(node, k, &nodes[p], index).then(|| worth(node, k, &nodes[p], index))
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
