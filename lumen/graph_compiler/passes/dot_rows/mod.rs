mod tpu;

use crate::graph::{FUSION_SEPARATOR, Graph, Node, Primitive, Var, intern};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::elementwise;
use crate::graph_compiler::passes::CompilerPass;

pub(crate) type Joins = fn(&Graph, usize) -> bool;

fn plain(graph: &Graph, dot: &Node) -> bool {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        ..
    } = &dot.primitive
    else {
        return false;
    };

    let (lhs, rhs) = (graph.type_of(dot.inputs[0]), graph.type_of(dot.inputs[1]));

    lhs_batch.is_empty()
        && lhs.shape.len() >= 2
        && *lhs_contracting == [lhs.shape.len() - 1]
        && rhs.shape.len() == 2
        && rhs_contracting.len() == 1
}

/// Prepends size-1 dims directly onto plain dots read only by a unit-prepending reshape (so `dot_rows` can join through a residual add).
pub(crate) fn unit_results(graph: &Graph) -> Graph {
    let nodes = graph.nodes();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        node.inputs.iter().for_each(|&v| readers[v].push(i));
    }

    let prepended = |d: &Node| -> Option<usize> {
        let [r] = readers[d.output][..] else {
            return None;
        };

        let to = &graph.type_of(nodes[r].output).shape;
        let from = &graph.type_of(d.output).shape;
        let extra = to.len().checked_sub(from.len()).filter(|&e| e > 0)?;

        (matches!(nodes[r].primitive, Primitive::Reshape { .. })
            && plain(graph, d)
            && !graph.outputs().contains(&d.output)
            && to[..extra].iter().all(|&s| s == 1)
            && to[extra..] == from[..])
            .then_some(extra)
    };

    if !nodes.iter().any(|n| prepended(n).is_some()) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    let made = |v: Var| nodes.iter().find(|n| n.output == v);

    for node in nodes {
        out.set_origin(node);
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        if matches!(node.primitive, Primitive::Reshape { .. })
            && made(node.inputs[0]).is_some_and(|d| prepended(d).is_some())
        {
            map[node.output] = inputs[0];
            continue;
        }

        let (primitive, inputs) = match (prepended(node), &node.primitive) {
            (
                Some(extra),
                Primitive::DotGeneral {
                    lhs_contracting,
                    rhs_contracting,
                    lhs_batch,
                    rhs_batch,
                    accum_dtype,
                    output_dtype,
                },
            ) => {
                let lhs = &graph.type_of(node.inputs[0]).shape;
                let mut shape = vec![1; extra];
                shape.extend(lhs);

                // A reshaped lhs is reshaped once, from its operand.
                let from = match made(node.inputs[0]) {
                    Some(r) if matches!(r.primitive, Primitive::Reshape { .. }) => map[r.inputs[0]],
                    _ => inputs[0],
                };

                let reshaped = out
                    .apply(Primitive::Reshape { new_sizes: shape }, &[from])
                    .expect("the lhs with size-1 dims");

                let dot = Primitive::DotGeneral {
                    lhs_contracting: lhs_contracting.iter().map(|&d| d + extra).collect(),
                    rhs_contracting: rhs_contracting.clone(),
                    lhs_batch: lhs_batch.clone(),
                    rhs_batch: rhs_batch.clone(),
                    accum_dtype: *accum_dtype,
                    output_dtype: *output_dtype,
                };

                (dot, vec![reshaped, inputs[1]])
            }
            (_, p) => (p.clone(), inputs),
        };

        map[node.output] = out.apply(primitive, &inputs).expect("a node of the graph");
        out.set_label(map[node.output], node.label);
    }

    let outputs: Vec<Var> = graph.outputs().iter().map(|&v| map[v]).collect();
    out.set_outputs(&outputs).expect("values of the graph");
    out
}

type Joined = (usize, Option<usize>, usize);

fn joined(
    graph: &Graph,
    producer: &[Option<usize>],
    (r, row): (usize, &Node),
    joins: Joins,
    through: bool,
) -> Option<Joined> {
    let Primitive::Fusion { name, body, .. } = &row.primitive else {
        return None;
    };

    if name != crate::codegen::fusion::ROW {
        return None;
    }

    let nodes = graph.nodes();

    let readers = |v: Var| {
        nodes
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.inputs.contains(&v))
    };

    let only =
        |v: Var, by: usize| readers(v).all(|(k, _)| k == by) && !graph.outputs().contains(&v);

    row.inputs.iter().enumerate().find_map(|(at, &v)| {
        if !joins(body, at) {
            return None;
        }

        let k = producer[v]?;

        if plain(graph, &nodes[k]) && only(v, r) {
            return Some((k, None, at));
        }

        let e = &nodes[k];
        let fed = |&u: &Var| producer[u].is_some_and(|d| plain(graph, &nodes[d]) && only(u, k));
        let dot = e.inputs.iter().find(|u| fed(u))?;
        let later = readers(v).all(|(k, _)| k >= r);
        let same = graph.type_of(*dot).shape == graph.type_of(v).shape;

        (through && elementwise(&e.primitive) && later && same)
            .then(|| (producer[*dot].expect("a dot"), Some(k), at))
    })
}

fn reads(graph: &Graph, (d, link, at): Joined, row: &Node) -> Vec<Var> {
    let nodes = graph.nodes();
    let dot = &nodes[d];

    let linked = link
        .into_iter()
        .flat_map(|e| nodes[e].inputs.iter().copied().filter(|&u| u != dot.output));

    [dot.inputs[0], dot.inputs[1]]
        .into_iter()
        .chain(linked)
        .chain(
            row.inputs
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != at)
                .map(|(_, &v)| v),
        )
        .collect()
}

fn kept(graph: &Graph, link: Option<usize>, row: &Node) -> Option<Var> {
    let v = graph.nodes()[link?].output;

    let outside = graph
        .nodes()
        .iter()
        .any(|n| n.inputs.contains(&v) && !std::ptr::eq(n, row));

    (outside || graph.outputs().contains(&v)).then_some(v)
}

fn product(out: &mut Graph, graph: &Graph, (d, link, _): Joined, inputs: &[Var]) -> (Var, usize) {
    let nodes = graph.nodes();
    let dot = &nodes[d];

    let mut product = out
        .apply(dot.primitive.clone(), &inputs[..2])
        .expect("the dot");

    let mut next = 2;

    if let Some(e) = link {
        let operands: Vec<Var> = nodes[e]
            .inputs
            .iter()
            .map(|&u| match u == dot.output {
                true => product,
                false => {
                    next += 1;
                    inputs[next - 1]
                }
            })
            .collect();

        product = out
            .apply(nodes[e].primitive.clone(), &operands)
            .expect("the linking op");
    }

    (product, next)
}

fn body(graph: &Graph, (d, link, at): Joined, row: &Node) -> Graph {
    let Primitive::Fusion { body: rows, .. } = &row.primitive else {
        unreachable!("a row fusion")
    };

    let mut out = Graph::new();
    let read = reads(graph, (d, link, at), row);

    let inputs: Vec<Var> = read
        .iter()
        .map(|&v| out.input(graph.type_of(v).clone()))
        .collect();

    let (product, next) = product(&mut out, graph, (d, link, at), &inputs);
    let linked = product;
    let others: Vec<Var> = inputs[next..].to_vec();
    let mut map: Vec<Var> = vec![usize::MAX; rows.types.len()];
    let mut others = others.into_iter();

    for (k, &v) in rows.inputs().iter().enumerate() {
        map[v] = match k == at {
            true => product,
            false => others.next().expect("a row's operand"),
        };
    }

    for node in rows.nodes() {
        let inputs: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();

        map[node.output] = out
            .apply(node.primitive.clone(), &inputs)
            .expect("a node of the row");
    }

    let outputs: Vec<Var> = rows
        .outputs()
        .iter()
        .map(|&v| map[v])
        .chain(kept(graph, link, row).map(|_| linked))
        .collect();

    out.set_outputs(&outputs).expect("the row's values");
    out
}

pub(crate) fn dot_rows(
    graph: &Graph,
    joins: Joins,
    fits: fn(&Graph) -> bool,
    through: bool,
) -> Graph {
    let nodes = graph.nodes();
    let mut producer: Vec<Option<usize>> = vec![None; graph.types.len()];

    for (i, node) in nodes.iter().enumerate() {
        producer[node.output] = Some(i);
    }

    let mut dot_of: Vec<Option<Joined>> = vec![None; nodes.len()];
    let mut taken = vec![false; nodes.len()];

    for (r, row) in nodes.iter().enumerate() {
        if let Some((d, link, at)) = joined(graph, &producer, (r, row), joins, through)
            && !taken[d]
            && link.is_none_or(|e| !taken[e])
            && fits(&body(graph, (d, link, at), row))
        {
            taken[d] = true;
            link.into_iter().for_each(|e| taken[e] = true);
            dot_of[r] = Some((d, link, at));
        }
    }

    if dot_of.iter().all(Option::is_none) {
        return graph.clone();
    }

    let mut out = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; graph.types.len()];

    for &v in graph.inputs() {
        map[v] = out.input(graph.type_of(v).clone());
    }

    for (i, node) in nodes.iter().enumerate() {
        if taken[i] {
            continue;
        }

        out.set_origin(node);

        if let Some(pair @ (d, link, _)) = dot_of[i] {
            let read: Vec<Var> = reads(graph, pair, node).iter().map(|&v| map[v]).collect();

            let label = std::iter::once(&nodes[d])
                .chain(link.map(|e| &nodes[e]))
                .chain([node])
                .map(|n| graph.label(n))
                .collect::<Vec<_>>()
                .join(FUSION_SEPARATOR);

            let fused = Primitive::Fusion {
                name: crate::codegen::fusion::DOT_ROW.into(),
                label: intern(label),
                body: body(graph, pair, node),
            };

            let value = out.apply(fused, &read).expect("a fusion typed as its row");
            map[node.output] = value;

            if let Some(v) = kept(graph, link, node) {
                let Primitive::Fusion { body: rows, .. } = &node.primitive else {
                    unreachable!("a row fusion")
                };

                let ty = graph.type_of(v).clone();
                let index = rows.outputs().len();

                map[v] = out
                    .apply(Primitive::FusionOutput { index, ty }, &[value])
                    .expect("the linking op's value");
            }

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
    out
}

pub(crate) trait FullRows: Sized {
    fn full(_: &crate::graph::Graph, _: usize) -> bool {
        false
    }

    fn apply(_: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        Ok(())
    }
}

impl FullRows for crate::graph_compiler::device::Cpu {}
impl FullRows for crate::graph_compiler::device::Cuda {}
#[cfg(lumen_mps_linked)]
impl FullRows for crate::codegen::devices::mps::Mps {}
impl FullRows for crate::graph_compiler::device::Triton {}

pub(crate) fn apply<D: FullRows>(m: &mut DeviceModule<'_, D>) -> Result<(), String> {
    if m.options.config.contraction_epilogues {
        m.graph = dot_rows(&unit_results(&m.graph), D::full, |_| true, true);
    }

    Ok(())
}

pub(crate) struct DotRows;

impl<D: FullRows> CompilerPass<DeviceModule<'_, D>> for DotRows {
    fn name(&self) -> &'static str {
        crate::graph_compiler::passes::names::DOT_ROWS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::apply(m)
    }
}
