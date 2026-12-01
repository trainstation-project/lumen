//! Layout assignment: for each group of values joined by steps that only move elements (reshapes and transposes, the
//! "links"), which one is stored. On a TPU a value's layout is its logical shape (rows of 128-lane tiles over its last
//! two dims), so a link is a copy; the pass picks a stored form whose producer kernel writes it (through the chain from
//! its own form, appended to its body) and whose every reader kernel reads it (through the chain to the form it read,
//! put before its first reader in its body), so the group's links go and nothing copies. As XLA's layout assignment
//! picks layouts around kernels whose operand layouts are fixed, but here the kernels absorb the chains.
//!
//! - Runs after `fusion`, when every reader and writer is a kernel: a `Fusion` (named, with a body) or a bare step.
//! - A group: a root value (a non-link's, or a graph input) and the values links make from it, a tree; its uses are
//!   the non-link readers of its members and the graph outputs among them. `FusionOutput{index}` is output `index` of
//!   its fusion, not a reader.
//! - Candidate forms: the members. A form is taken when the root's producer (a fusion) writes it as `takes`, every use
//!   reads it directly or as `takes` through the chain, and a graph output among the members is the form itself. The
//!   cheapest form (`bytes`) wins, ties keeping the root. Otherwise the group stays as it is.
//! - Chains are simplified: reshapes merge, transposes compose, identities drop (a round trip reads its root as is).
//!
//! Devices: TPU (`tpu.rs`), with `Forms` answered by its kernels' own checks.

mod tpu;

use std::collections::HashMap;

use crate::graph::{Graph, Primitive, TensorType, Var};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

/// A device's kernels' answers: which bodies they take, and what storing a value costs.
pub(crate) trait Forms {
    /// Whether the kernel running fusion `name` takes `body` (built by `read_through` or `written_through`).
    fn takes(name: &str, body: &Graph) -> bool;

    /// Bytes a value of `t` takes stored.
    fn bytes(t: &TensorType) -> usize;
}

/// The primitives a link node applies, in order, when node `i` only moves elements: a bare reshape or transpose, or
/// an `elementwise` fusion of one input and output whose body is a chain of them.
fn link(graph: &Graph, i: usize) -> Option<Vec<Primitive>> {
    let node = &graph.nodes()[i];
    let moves =
        |p: &Primitive| matches!(p, Primitive::Reshape { .. } | Primitive::Transpose { .. });

    match &node.primitive {
        p if moves(p) => Some(vec![p.clone()]),
        Primitive::Fusion { name, body, .. }
            if name == "elementwise"
                && body.inputs().len() == 1
                && body.outputs().len() == 1
                && !body.nodes().is_empty() =>
        {
            let mut v = body.inputs()[0];
            let mut chain = Vec::new();

            for n in body.nodes() {
                if !moves(&n.primitive) || n.inputs != [v] {
                    return None;
                }

                chain.push(n.primitive.clone());
                v = n.output;
            }

            (body.outputs() == [v]).then_some(chain)
        }
        _ => None,
    }
}

/// The type `chain` makes of `t`.
fn through(t: &TensorType, chain: &[Primitive]) -> TensorType {
    chain
        .iter()
        .fold(t.clone(), |t, p| p.infer(&[&t]).expect("a layout step"))
}

/// The chain undoing `chain` applied to `t`.
fn inverse(t: &TensorType, chain: &[Primitive]) -> Vec<Primitive> {
    let mut types = vec![t.clone()];

    for p in chain {
        let next = through(types.last().expect("a type"), std::slice::from_ref(p));
        types.push(next);
    }

    chain
        .iter()
        .zip(&types)
        .rev()
        .map(|(p, before)| match p {
            Primitive::Transpose { permutation } => {
                let mut back = vec![0; permutation.len()];
                permutation
                    .iter()
                    .enumerate()
                    .for_each(|(i, &d)| back[d] = i);
                Primitive::Transpose { permutation: back }
            }
            _ => Primitive::Reshape {
                new_sizes: before.shape.clone(),
            },
        })
        .collect()
}

/// `chain` applied to `t` with adjacent reshapes merged, adjacent transposes composed and identities dropped.
fn simplified(t: &TensorType, chain: &[Primitive]) -> Vec<Primitive> {
    let mut out: Vec<Primitive> = Vec::new();

    for p in chain {
        let merged = match (out.last(), p) {
            (Some(Primitive::Reshape { .. }), Primitive::Reshape { .. }) => Some(p.clone()),
            (
                Some(Primitive::Transpose { permutation: a }),
                Primitive::Transpose { permutation: b },
            ) => Some(Primitive::Transpose {
                permutation: b.iter().map(|&i| a[i]).collect(),
            }),
            _ => None,
        };

        if let Some(m) = merged {
            out.pop();
            out.push(m);
        } else {
            out.push(p.clone());
        }

        // Drop the last step when it changes nothing.
        let before = through(t, &out[..out.len() - 1]);

        let identity = match out.last().expect("a step") {
            Primitive::Transpose { permutation } => {
                permutation.iter().enumerate().all(|(i, &d)| i == d)
            }
            Primitive::Reshape { new_sizes } => *new_sizes == before.shape,
            _ => false,
        };

        if identity {
            out.pop();
        }
    }

    out
}

/// `body` with input `k` of type `from`, turned into its old type by `chain` right before the first node reading it,
/// every input keeping its position.
pub(crate) fn read_through(
    body: &Graph,
    k: usize,
    from: &TensorType,
    chain: &[Primitive],
) -> Graph {
    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; body.types.len()];
    let old = body.inputs()[k];
    let mut fresh = Var::MAX;

    for (j, &v) in body.inputs().iter().enumerate() {
        let ty = if j == k {
            from.clone()
        } else {
            body.type_of(v).clone()
        };
        let x = out.input(ty);

        if j == k {
            fresh = x;
        } else {
            map[v] = x;
        }
    }

    let turn = |out: &mut Graph, map: &mut Vec<Var>| {
        if map[old] == usize::MAX {
            map[old] = chain
                .iter()
                .fold(fresh, |x, p| out.apply(p.clone(), &[x]).expect("the chain"));
        }
    };

    for node in body.nodes() {
        if node.inputs.contains(&old) {
            turn(&mut out, &mut map);
        }

        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the body");
    }

    if body.outputs().contains(&old) {
        turn(&mut out, &mut map);
    }

    let outputs: Vec<Var> = body.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("the body's values");
    out
}

/// `body` with output `j` turned by `chain`.
pub(crate) fn written_through(body: &Graph, j: usize, chain: &[Primitive]) -> Graph {
    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; body.types.len()];

    for &v in body.inputs() {
        map[v] = out.input(body.type_of(v).clone());
    }

    for node in body.nodes() {
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the body");
    }

    let mut outputs: Vec<Var> = body.outputs().iter().map(|&v| map[v]).collect();

    outputs[j] = chain.iter().fold(outputs[j], |x, p| {
        out.apply(p.clone(), &[x]).expect("the chain")
    });

    out.set_outputs(&outputs).expect("the body's values");
    out
}

/// A group: its members (`members[0]` the root) with each one's chain from the root, its link nodes, and its uses as
/// (reading node, input position, member).
struct Group {
    members: Vec<Var>,
    from_root: Vec<Vec<Primitive>>,
    links: Vec<usize>,
    uses: Vec<(usize, usize, usize)>,
}

/// The groups of `graph`: one per value not made by a link that a link reads.
fn groups(graph: &Graph) -> Vec<Group> {
    let nodes = graph.nodes();
    let chains: Vec<Option<Vec<Primitive>>> = (0..nodes.len()).map(|i| link(graph, i)).collect();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);

        if !matches!(node.primitive, Primitive::FusionOutput { .. }) {
            node.inputs.iter().for_each(|&v| {
                if !readers[v].contains(&i) {
                    readers[v].push(i);
                }
            });
        }
    }

    let linked = |v: Var| producer[v].is_some_and(|p| chains[p].is_some());
    let mut out = Vec::new();

    for root in 0..graph.types.len() {
        if linked(root) || !readers[root].iter().any(|&r| chains[r].is_some()) {
            continue;
        }

        let mut group = Group {
            members: vec![root],
            from_root: vec![Vec::new()],
            links: Vec::new(),
            uses: Vec::new(),
        };

        let mut m = 0;

        while m < group.members.len() {
            let v = group.members[m];

            for &r in &readers[v] {
                match &chains[r] {
                    Some(chain) => {
                        group.links.push(r);
                        group.members.push(nodes[r].output);
                        group
                            .from_root
                            .push([group.from_root[m].clone(), chain.clone()].concat());
                    }
                    None => nodes[r]
                        .inputs
                        .iter()
                        .enumerate()
                        .filter(|&(_, &u)| u == v)
                        .for_each(|(k, _)| group.uses.push((r, k, m))),
                }
            }

            m += 1;
        }

        out.push(group);
    }

    out
}

/// `graph` with each group stored in its cheapest form its kernels write and read through (`Forms`).
pub(crate) fn assign<D: Forms>(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    // The fusion writing value `v` and the output it is: the fusion's own value, or a `FusionOutput`'s.
    let writer = |v: Var| -> Option<(usize, usize)> {
        let p = producer[v]?;

        match &nodes[p].primitive {
            Primitive::Fusion { .. } => Some((p, 0)),
            Primitive::FusionOutput { index, .. } => Some((producer[nodes[p].inputs[0]]?, *index)),
            _ => None,
        }
    };

    // Bodies rewritten so far, by node, and the members each rewritten group stores as its root.
    let mut bodies: HashMap<usize, Graph> = HashMap::new();
    let mut stored: HashMap<Var, Var> = HashMap::new();
    let mut dropped = vec![false; nodes.len()];
    let mut retyped: HashMap<usize, TensorType> = HashMap::new();

    let body_of = |bodies: &HashMap<usize, Graph>, i: usize| -> Option<(String, Graph)> {
        match &nodes[i].primitive {
            Primitive::Fusion { name, body, .. } => {
                Some((name.clone(), bodies.get(&i).unwrap_or(body).clone()))
            }
            _ => None,
        }
    };

    for group in groups(graph) {
        let root = group.members[0];
        let root_ty = graph.type_of(root);
        let ty = |m: usize| graph.type_of(group.members[m]);

        // The chain from member `a` to member `b`, through the root.
        let chain = |a: usize, b: usize| {
            let up = inverse(root_ty, &group.from_root[a]);
            simplified(ty(a), &[up, group.from_root[b].clone()].concat())
        };

        // The rewritten bodies storing form `p`, or `None` when some kernel doesn't take it.
        let plan = |p: usize| -> Option<Vec<(usize, Graph)>> {
            let mut changed: HashMap<usize, Graph> = HashMap::new();
            let current = |changed: &HashMap<usize, Graph>, i: usize| match changed.get(&i) {
                Some(b) => Some((String::new(), b.clone())),
                None => body_of(&bodies, i),
            };

            if p != 0 {
                let (f, j) = writer(root)?;
                let (name, body) = body_of(&bodies, f)?;
                let written = written_through(&body, j, &chain(0, p));

                if !D::takes(&name, &written) {
                    return None;
                }

                changed.insert(f, written);
            }

            if group
                .members
                .iter()
                .enumerate()
                .any(|(m, v)| graph.outputs().contains(v) && m != p && !chain(p, m).is_empty())
            {
                return None;
            }

            for &(r, k, m) in &group.uses {
                let c = chain(p, m);

                if c.is_empty() {
                    continue;
                }

                let name = match &nodes[r].primitive {
                    Primitive::Fusion { name, .. } => name.clone(),
                    _ => return None,
                };

                let (_, body) = current(&changed, r)?;
                let read = read_through(&body, k, ty(p), &c);

                if !D::takes(&name, &read) {
                    return None;
                }

                changed.insert(r, read);
            }

            Some(changed.into_iter().collect())
        };

        let best = (0..group.members.len())
            .filter_map(|p| plan(p).map(|changed| (D::bytes(ty(p)), p != 0, p, changed)))
            .min_by_key(|(bytes, moved, p, _)| (*bytes, *moved, *p));

        let Some((_, _, p, changed)) = best else {
            continue;
        };

        for (i, body) in changed {
            bodies.insert(i, body);
        }

        group.links.iter().for_each(|&l| dropped[l] = true);
        group.members.iter().for_each(|&m| {
            stored.insert(m, root);
        });

        if p != 0 {
            retyped.insert(root, ty(p).clone());
        }
    }

    if !dropped.contains(&true) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let read = |map: &[Var], v: Var| map[*stored.get(&v).unwrap_or(&v)];

    for (i, node) in nodes.iter().enumerate() {
        if dropped[i] {
            continue;
        }

        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| read(&map, v)).collect();

        let primitive = match (&node.primitive, bodies.get(&i)) {
            (Primitive::Fusion { name, label, .. }, Some(body)) => Primitive::Fusion {
                name: name.clone(),
                label,
                body: body.clone(),
            },
            (Primitive::FusionOutput { index, .. }, _) if retyped.contains_key(&node.output) => {
                Primitive::FusionOutput {
                    index: *index,
                    ty: retyped[&node.output].clone(),
                }
            }
            (p, _) => p.clone(),
        };

        map[node.output] = out.apply(primitive, &inputs).expect("a node of the graph");
        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| read(&map, v)).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out.prune().0
}

/// Stores each group of values joined by reshapes and transposes in one form its kernels write and read through.
pub(crate) struct LayoutAssignment {
    pub(crate) assign: fn(&Graph) -> Graph,
}

impl LayoutAssignment {
    /// The pass, asking device `D`'s kernels.
    pub(crate) fn of<D: Forms>() -> Self {
        LayoutAssignment {
            assign: assign::<D>,
        }
    }
}

impl<D> CompilerPass<DeviceModule<'_, D>> for LayoutAssignment {
    /// Pass name used in profiler ranges and dumps.
    fn name(&self) -> &'static str {
        "layout_assignment"
    }

    /// Stores each group of the module's graph in its chosen form.
    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        *m.graph_mut() = (self.assign)(m.graph());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{inverse, simplified, through};
    use crate::DType;
    use crate::graph::{Primitive, TensorType};

    /// The heads chain of an attention output: `[b, h, s, d]` to `[b * s, h * d]`.
    fn heads() -> Vec<Primitive> {
        vec![
            Primitive::Transpose {
                permutation: vec![0, 2, 1, 3],
            },
            Primitive::Reshape {
                new_sizes: vec![64, 640],
            },
        ]
    }

    /// A chain and its inverse simplify to nothing: a round trip reads its root as is.
    #[test]
    fn a_round_trip_simplifies_to_nothing() {
        let t = TensorType::new(DType::BF16, &[2, 5, 32, 128]);
        let back = inverse(&t, &heads());
        let to = through(&t, &heads());

        assert_eq!(to.shape, [64, 640]);
        assert_eq!(through(&to, &back).shape, t.shape);
        assert!(simplified(&t, &[heads(), back].concat()).is_empty());
    }

    /// Adjacent reshapes merge into the last; adjacent transposes compose; a reshape to the same shape drops.
    #[test]
    fn steps_merge_and_compose() {
        let t = TensorType::new(DType::F32, &[4, 6]);
        let reshape = |s: &[usize]| Primitive::Reshape {
            new_sizes: s.to_vec(),
        };
        let swap = Primitive::Transpose {
            permutation: vec![1, 0],
        };

        assert_eq!(
            simplified(&t, &[reshape(&[24]), reshape(&[6, 4])]),
            [reshape(&[6, 4])]
        );
        assert!(simplified(&t, &[swap.clone(), swap.clone()]).is_empty());
        assert!(simplified(&t, &[reshape(&[4, 6])]).is_empty());
    }
}
