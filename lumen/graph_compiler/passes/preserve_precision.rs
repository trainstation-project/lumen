use super::names::PRESERVE_PRECISION;
use crate::graph::{Graph, Primitive, Var};
use crate::graph_compiler::passes::{CompilerPass, Module};

/// Maps `cast(cast(x, b), a)` (float, `a != b`) to `(x, b narrower than a)`.
fn round_trips(graph: &Graph) -> Vec<Option<(Var, bool)>> {
    let nodes = graph.nodes();
    let mut producer = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let mut trips = vec![None; graph.types.len()];

    for node in nodes {
        let Primitive::Cast { new_dtype: a } = node.primitive else {
            continue;
        };

        let Some(inner) = producer[node.inputs[0]].map(|p| &nodes[p]) else {
            continue;
        };

        let Primitive::Cast { new_dtype: b } = inner.primitive else {
            continue;
        };

        let x = inner.inputs[0];

        if graph.type_of(x).dtype == a && a.is_float() && b.is_float() && a != b {
            trips[node.output] = Some((x, b.size_of() < a.size_of()));
        }
    }

    trips
}

pub(crate) struct PreservePrecision;

impl<M: Module> CompilerPass<M> for PreservePrecision {
    fn name(&self) -> &'static str {
        PRESERVE_PRECISION
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        let graph = m.graph();

        let trips = round_trips(graph);

        if trips.iter().all(Option::is_none) {
            return Ok(());
        }

        let mut out = Graph::new();
        let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

        for &v in graph.inputs() {
            map[v] = out.input(graph.type_of(v).clone());
        }

        // Backward readers keep narrower round-trips (saved activations).
        let read = |v: Var, backward: bool| match trips[v] {
            Some((_, narrower)) if backward && narrower => v,
            Some((x, _)) => x,
            None => v,
        };

        for node in graph.nodes() {
            out.set_origin(node);
            let inputs: Vec<Var> = node
                .inputs
                .iter()
                .map(|&v| map[read(v, node.backward)])
                .collect();
            map[node.output] = out
                .apply(node.primitive.clone(), &inputs)
                .expect("well typed");
        }

        let outputs: Vec<Var> = graph
            .outputs()
            .iter()
            .map(|&v| map[read(v, false)])
            .collect();
        out.set_outputs(&outputs).expect("values of the graph");

        *m.graph_mut() = out.prune().0;
        Ok(())
    }
}
