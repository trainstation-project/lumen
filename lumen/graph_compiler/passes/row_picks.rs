//! Rewrites flat row picks into one-hot selects and row sums so `x` stays unflattened (exact except `-0.0` -> `+0.0`).

use crate::Scalar;
use crate::graph::{Graph, Node, Primitive, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::CompilerPass;
use crate::graph_compiler::passes::linear_cross_entropy::row_offsets_plus;

fn picked(graph: &Graph, producer: &[Option<usize>], node: &Node) -> Option<(Var, Var)> {
    let Primitive::Gather { axis: 0 } = node.primitive else {
        return None;
    };

    let flat = &graph.nodes()[producer[node.inputs[0]]?];

    let Primitive::Reshape { .. } = flat.primitive else {
        return None;
    };

    let x = graph.type_of(flat.inputs[0]);

    let [b, v] = x.shape[..] else {
        return None;
    };

    let target = row_offsets_plus(graph, producer, node.inputs[1], b, v)?;

    x.dtype.is_float().then_some((flat.inputs[0], target))
}

pub(crate) fn row_picks(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    if !nodes.iter().any(|n| picked(graph, &producer, n).is_some()) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for node in nodes {
        out.set_origin(node);

        let v = match picked(graph, &producer, node) {
            Some((x, target)) => {
                let (shape, dtype) = (graph.type_of(x).shape.clone(), graph.type_of(x).dtype);
                let mut apply =
                    |p: Primitive, args: &[Var]| out.apply(p, args).expect("a row pick");

                let column = apply(
                    Primitive::Iota {
                        dtype: graph.type_of(target).dtype,
                        shape: shape.clone(),
                        dimension: 1,
                    },
                    &[],
                );

                // TPU broadcasts `[b, 1]` along rows.
                let classes = apply(
                    Primitive::Reshape {
                        new_sizes: vec![shape[0], 1],
                    },
                    &[map[target]],
                );

                let class = apply(
                    Primitive::BroadcastInDim {
                        shape: shape.clone(),
                        broadcast_dimensions: vec![0, 1],
                    },
                    &[classes],
                );

                let hit = apply(Primitive::Eq, &[column, class]);

                let zero = apply(
                    Primitive::Full {
                        shape,
                        fill_value: Scalar::Float(0.0),
                        dtype,
                    },
                    &[],
                );

                let entry = apply(Primitive::Select, &[hit, map[x], zero]);

                apply(
                    Primitive::ReduceSum {
                        axes: vec![1],
                        accum_dtype: dtype,
                    },
                    &[entry],
                )
            }
            None => {
                let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

                out.apply(node.primitive.clone(), &inputs)
                    .expect("a node of the graph")
            }
        };

        out.set_label(v, node.label);
        map[node.output] = v;
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out.prune().0
}

pub(crate) struct RowPicks;

impl<D> CompilerPass<DeviceModule<'_, D>> for RowPicks {
    fn name(&self) -> &'static str {
        "row_picks"
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        m.graph = row_picks(&m.graph);
        Ok(())
    }
}
