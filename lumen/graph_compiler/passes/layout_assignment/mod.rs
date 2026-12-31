mod tpu;

use std::collections::HashMap;

use super::names::LAYOUT_ASSIGNMENT;
use crate::graph::{Graph, Primitive, TensorType, Var};
use crate::graph_compiler::passes::{CompilerPass, Module};

pub(crate) trait Forms: Sized {
    fn takes(_: &str, _: &Graph) -> bool {
        false
    }

    fn bytes(_: &TensorType) -> usize {
        usize::MAX
    }

    fn rewrite(_: &mut Graph) {}
}

impl Forms for crate::graph_compiler::device::Cpu {}
impl Forms for crate::graph_compiler::device::Cuda {}
#[cfg(lumen_mps_linked)]
impl Forms for crate::codegen::devices::mps::Mps {}
impl Forms for crate::graph_compiler::device::Triton {}

fn link(graph: &Graph, i: usize) -> Option<Vec<Primitive>> {
    let node = &graph.nodes()[i];
    let moves =
        |p: &Primitive| matches!(p, Primitive::Reshape { .. } | Primitive::Transpose { .. });

    match &node.primitive {
        p if moves(p) => Some(vec![p.clone()]),
        Primitive::Fusion { name, body, .. }
            if name == crate::codegen::fusion::ELEMENTWISE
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

fn through(t: &TensorType, chain: &[Primitive]) -> TensorType {
    chain
        .iter()
        .fold(t.clone(), |t, p| p.infer(&[&t]).expect("a layout step"))
}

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

struct Group {
    members: Vec<Var>,
    from_root: Vec<Vec<Primitive>>,
    links: Vec<usize>,
    uses: Vec<(usize, usize, usize)>,
}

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

pub(crate) fn assign<D: Forms>(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let writer = |v: Var| -> Option<(usize, usize)> {
        let p = producer[v]?;

        match &nodes[p].primitive {
            Primitive::Fusion { .. } => Some((p, 0)),
            Primitive::FusionOutput { index, .. } => Some((producer[nodes[p].inputs[0]]?, *index)),
            _ => None,
        }
    };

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

        let chain = |a: usize, b: usize| {
            let up = inverse(root_ty, &group.from_root[a]);
            simplified(ty(a), &[up, group.from_root[b].clone()].concat())
        };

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

pub(crate) struct LayoutAssignment {
    pub(crate) assign: fn(&Graph) -> Graph,
}

impl LayoutAssignment {
    pub(crate) fn of<D: Forms>() -> Self {
        LayoutAssignment {
            assign: |graph| {
                let mut out = graph.clone();
                D::rewrite(&mut out);
                out
            },
        }
    }
}

impl<M: Module> CompilerPass<M> for LayoutAssignment {
    fn name(&self) -> &'static str {
        LAYOUT_ASSIGNMENT
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        *m.graph_mut() = (self.assign)(m.graph());
        Ok(())
    }
}

#[cfg(test)]
mod tests;
