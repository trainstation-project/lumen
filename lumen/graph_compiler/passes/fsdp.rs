use std::collections::HashMap;

use super::names::FSDP;
use crate::graph::{Graph, Primitive, Var};
use crate::graph_compiler::passes::{CompilerPass, Module};

type SeenPost = HashMap<(&'static str, Vec<Var>), Vec<(Primitive, Var)>>;

/// Deduplicates repeated `AllGather` unshard chains (matching TorchTitan's
/// `deduplicate_fsdp_unshard_chains_pass`): merges identical `(AllGather, ranks, src)`
/// calls, their `DeviceWait`s, and identical post-wait unary view/cast ops.
pub(crate) struct Fsdp;

impl<M: Module> CompilerPass<M> for Fsdp {
    fn name(&self) -> &'static str {
        FSDP
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        if !m
            .graph()
            .nodes()
            .iter()
            .any(|n| matches!(n.primitive, Primitive::AllGather { .. }))
        {
            return Ok(());
        }

        let Some(deduped) = deduplicate_unshard_chains(m.graph()) else {
            return Ok(());
        };

        *m.graph_mut() = deduped;
        Ok(())
    }
}

pub(crate) fn deduplicate_unshard_chains(graph: &Graph) -> Option<Graph> {
    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![0; graph.types.len()];
    let mut is_gather: Vec<bool> = Vec::with_capacity(graph.types.len());
    let mut is_unsharded: Vec<bool> = Vec::with_capacity(graph.types.len());
    let mut gathers: HashMap<(Var, Vec<usize>), Var> = HashMap::new();
    let mut waits: HashMap<Var, Var> = HashMap::new();
    let mut seen_post: SeenPost = HashMap::new();
    let mut changed = false;

    let mark = |v: Var, g: bool, u: bool, ig: &mut Vec<bool>, iu: &mut Vec<bool>| {
        if v >= ig.len() {
            ig.resize(v + 1, false);
            iu.resize(v + 1, false);
        }

        ig[v] = g;
        iu[v] = u;
    };

    for &v in graph.inputs() {
        let mapped = out.input(graph.type_of(v).clone());
        map[v] = mapped;
        mark(mapped, false, false, &mut is_gather, &mut is_unsharded);
    }

    for node in graph.nodes() {
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        match &node.primitive {
            Primitive::AllGather { ranks } => {
                let key = (inputs[0], ranks.clone());

                if let Some(&existing) = gathers.get(&key) {
                    map[node.output] = existing;
                    changed = true;
                    continue;
                }

                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, true, false, &mut is_gather, &mut is_unsharded);
                gathers.insert(key, v);
                map[node.output] = v;
            }
            Primitive::DeviceWait if is_gather.get(inputs[0]).copied().unwrap_or(false) => {
                if let Some(&existing) = waits.get(&inputs[0]) {
                    map[node.output] = existing;
                    changed = true;
                    continue;
                }

                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, false, true, &mut is_gather, &mut is_unsharded);
                waits.insert(inputs[0], v);
                map[node.output] = v;
            }
            Primitive::Slice { .. }
            | Primitive::Reshape { .. }
            | Primitive::Transpose { .. }
            | Primitive::Cast { .. }
                if inputs.len() == 1 && is_unsharded.get(inputs[0]).copied().unwrap_or(false) =>
            {
                let earlier = seen_post
                    .entry((node.primitive.name(), inputs.clone()))
                    .or_default();

                if let Some(&(_, existing)) = earlier.iter().find(|(p, _)| *p == node.primitive) {
                    map[node.output] = existing;
                    changed = true;
                    continue;
                }

                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, false, true, &mut is_gather, &mut is_unsharded);
                earlier.push((node.primitive.clone(), v));
                map[node.output] = v;
            }
            _ => {
                let v = out
                    .apply(node.primitive.clone(), &inputs)
                    .expect("the node's own operands");

                out.set_label(v, node.label);
                mark(v, false, false, &mut is_gather, &mut is_unsharded);
                map[node.output] = v;
            }
        }
    }

    if !changed {
        return None;
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    Some(out)
}
