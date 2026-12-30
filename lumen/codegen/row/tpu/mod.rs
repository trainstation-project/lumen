#[cfg(lumen_tpu_linked)]
use std::collections::HashMap;

use crate::DType;
#[cfg(lumen_tpu_linked)]
use crate::codegen::devices::tpu::Tpu;
#[cfg(lumen_tpu_linked)]
use crate::codegen::devices::tpu::{Kernel, Rows};
#[cfg(lumen_tpu_linked)]
use crate::codegen::dot_general::tpu::block;
#[cfg(lumen_tpu_linked)]
use crate::codegen::row::RowCodegen;
use crate::device::tpu::layout::Layout;
use crate::graph::{Graph, Node, Primitive, TensorType, Var};
#[cfg(lumen_tpu_linked)]
use crate::plan::StepBase;

pub(crate) const ROW_BYTES: usize = 1 << 21;
const GATHER_BYTES: usize = 4 << 20;
const GATHER_IDS: usize = 8192;

pub(crate) struct Gathered {
    pub(crate) body: Graph,
    pub(crate) table: TensorType,
    pub(crate) count: usize,
    pub(crate) flat: bool,
}

impl Gathered {
    fn tile(&self) -> Option<usize> {
        Layout::new(self.table.dtype, &[1, 1]).ok().map(|l| l.rows)
    }

    fn row_bytes(&self) -> usize {
        self.tile().unwrap_or(8) * self.table.shape[1] * self.table.dtype.size_of()
    }
}

pub(crate) fn gathered(body: &Graph) -> Option<Gathered> {
    let nodes = body.nodes();
    let first = nodes.first()?;
    let inputs = body.inputs();

    let reshaped = nodes.get(1).is_some_and(|n| {
        matches!(n.primitive, Primitive::Reshape { .. })
            && n.inputs == [first.output]
            && body.type_of(n.output).shape.last() == body.type_of(first.output).shape.last()
            && !body.outputs().contains(&first.output)
            && nodes[2..].iter().all(|m| !m.inputs.contains(&first.output))
    });

    let (rows, more) = match reshaped {
        true => (nodes[1].output, nodes[2..].iter()),
        false => (first.output, nodes[1..].iter()),
    };

    let opens = matches!(first.primitive, Primitive::Gather { axis: 0 })
        && inputs.len() >= 2
        && first.inputs == inputs[..2]
        && !more
            .clone()
            .any(|n| matches!(n.primitive, Primitive::Gather { .. }));

    if !opens {
        return None;
    }

    let (table, ids) = (body.type_of(inputs[0]), body.type_of(inputs[1]));
    let rank = ids.shape.len();

    if table.shape.len() != 2
        || ids.dtype != DType::I32
        || rank == 0
        || ids.shape[..rank - 1].iter().any(|&d| d != 1)
    {
        return None;
    }

    let mut rest = Graph::new();
    let mut map: Vec<Var> = vec![usize::MAX; body.types.len()];
    map[rows] = rest.input(body.type_of(rows).clone());

    for &v in &inputs[2..] {
        map[v] = rest.input(body.type_of(v).clone());
    }

    for node in more {
        let args: Vec<Var> = node.inputs.iter().map(|&v| map[v]).collect();
        map[node.output] = rest.apply(node.primitive.clone(), &args).ok()?;
    }

    let outputs: Vec<Var> = body.outputs().iter().map(|&v| map[v]).collect();
    rest.set_outputs(&outputs).ok()?;

    Some(Gathered {
        body: rest,
        table: table.clone(),
        count: ids.numel(),
        flat: rank == 1,
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Kind {
    Full,
    PerRow,
    Lanes,
    Scalar,
}

impl Kind {
    #[cfg(lumen_tpu_linked)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Full => "full",
            Kind::PerRow => "row",
            Kind::Lanes => "lanes",
            Kind::Scalar => "scalar",
        }
    }
}

pub(crate) fn fusible(graph: &Graph, node: &Node) -> bool {
    use Primitive::*;

    let narrow = node
        .inputs
        .iter()
        .chain([&node.output])
        .all(|&v| graph.type_of(v).dtype.bits() <= 32);

    let lanes = |dimension: usize| dimension + 1 == graph.type_of(node.output).shape.len();

    let row_op = crate::codegen::devices::tpu::fusible(&node.primitive)
        || matches!(
            node.primitive,
            Reshape { .. } | BroadcastInDim { .. } | ReduceSum { .. } | ReduceMax { .. }
        )
        || matches!(node.primitive, Iota { dimension, .. } if lanes(dimension));

    narrow && row_op
}

fn reduction(p: &Primitive) -> Option<&[usize]> {
    match p {
        Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } => Some(axes),
        _ => None,
    }
}

pub(crate) fn rows(body: &Graph) -> Option<(usize, usize)> {
    let node = body
        .nodes()
        .iter()
        .find(|n| reduction(&n.primitive).is_some())?;

    let x = body.type_of(node.inputs[0]);
    let n = *x.shape.last()?;
    Some((x.numel() / n.max(1), n))
}

pub(crate) fn kinds(body: &Graph) -> Option<Vec<Kind>> {
    let (rows, n) = rows(body)?;
    let nodes = body.nodes();
    let full = |t: &TensorType| t.numel() == rows * n && t.shape.last() == Some(&n);

    let by_size = |t: &TensorType| match t.numel() {
        1 => Some(Kind::Scalar),
        _ if full(t) => Some(Kind::Full),
        m if m == rows => Some(Kind::PerRow),
        m if m == n => Some(Kind::Lanes),
        _ => None,
    };

    let mut kind: Vec<Option<Kind>> = vec![None; body.types.len()];

    for node in nodes.iter().rev() {
        match &node.primitive {
            p if reduction(p).is_some() => kind[node.inputs[0]] = Some(Kind::Full),
            Primitive::BroadcastInDim {
                broadcast_dimensions,
                ..
            } => {
                let (x, out) = (node.inputs[0], body.type_of(node.output));
                let xt = body.type_of(x);
                let last = out.shape.len().saturating_sub(1);

                let onto_last = broadcast_dimensions
                    .iter()
                    .position(|&d| d == last)
                    .is_some_and(|k| xt.shape[k] == n);

                kind[x] = Some(match xt.numel() {
                    1 => Kind::Scalar,
                    _ if full(out) && onto_last && xt.numel() == n => Kind::Lanes,
                    _ if full(out) => Kind::PerRow,
                    _ => kind[node.output].or(by_size(xt))?,
                });
            }
            _ => {
                if let Some(k) = kind[node.output] {
                    for &v in &node.inputs {
                        if body.type_of(v).numel() > 1 && kind[v].is_none() {
                            kind[v] = Some(k);
                        }
                    }
                }
            }
        }
    }

    let sized = |k: Kind| match k {
        Kind::Full => rows * n,
        Kind::PerRow => rows,
        Kind::Lanes => n,
        Kind::Scalar => 1,
    };

    for node in nodes {
        let out = body.type_of(node.output);

        let k = match &node.primitive {
            p if reduction(p).is_some() => Kind::PerRow,
            Primitive::BroadcastInDim { .. } if full(out) => Kind::Full,
            Primitive::BroadcastInDim { .. } if out.numel() == 1 => Kind::Scalar,
            Primitive::BroadcastInDim { .. } => match kind[node.inputs[0]] {
                Some(Kind::Scalar) | None => kind[node.output].or(by_size(out))?,
                Some(k) => k,
            },
            Primitive::Reshape { .. } => kind[node.inputs[0]].or(by_size(out))?,
            _ => {
                let from = node
                    .inputs
                    .iter()
                    .filter_map(|&v| kind[v])
                    .filter(|&k| sized(k) == out.numel())
                    .max_by_key(|&k| match k {
                        Kind::Full => 3,
                        Kind::PerRow => 2,
                        Kind::Lanes => 1,
                        Kind::Scalar => 0,
                    });

                kind[node.output].or(from).or(by_size(out))?
            }
        };

        kind[node.output] = Some(k);
    }

    for &v in body.inputs() {
        if kind[v].is_none() {
            kind[v] = by_size(body.type_of(v));
        }
    }

    let size = sized;

    let mut known = Vec::with_capacity(kind.len());

    for (v, k) in kind.iter().enumerate() {
        let used = body.inputs().contains(&v) || nodes.iter().any(|n| n.output == v);

        match k {
            Some(k) if body.type_of(v).numel() == size(*k) => known.push(*k),
            None if !used => known.push(Kind::Scalar),
            _ => return None,
        }
    }

    for node in nodes {
        let out = known[node.output];
        let operands: Vec<Kind> = node.inputs.iter().map(|&v| known[v]).collect();

        let consistent = match &node.primitive {
            p if reduction(p).is_some() => {
                let x = body.type_of(node.inputs[0]);
                reduction(p) == Some(&[x.shape.len() - 1][..]) && operands == [Kind::Full]
            }
            Primitive::BroadcastInDim { .. } => match (operands[0], out) {
                (Kind::Scalar, _) => true,
                (Kind::PerRow | Kind::Lanes, Kind::Full) => true,
                (a, b) => a == b,
            },
            Primitive::Reshape { .. } => operands[0] == out,
            _ => operands.iter().all(|&k| k == out || k == Kind::Scalar),
        };

        if !consistent {
            return None;
        }
    }

    Some(known)
}

pub(crate) fn readable(t: &TensorType, kind: Kind) -> bool {
    let Ok(layout) = Layout::new(t.dtype, &t.shape) else {
        return false;
    };

    let rank = t.shape.len();

    let stacked = rank <= 2
        || t.shape[..rank - 2].iter().product::<usize>() == 1
        || t.shape[rank - 2].is_multiple_of(layout.rows);

    match kind {
        Kind::Full => rank >= 2 && stacked,
        // One element sits at its buffer's start in any layout: a one-row value of any rank.
        Kind::PerRow => (rank >= 2 && t.shape[rank - 1] == 1 && stacked) || t.numel() == 1,
        Kind::Lanes => rank == 1,
        Kind::Scalar => rank == 0,
    }
}

fn flat(t: &TensorType, kind: Kind) -> bool {
    kind == Kind::PerRow && t.shape.len() == 1 && t.numel() > 1
}

fn flat_rows(dtype: DType) -> usize {
    Layout::new(dtype, &[1]).map_or(128, |l| 128 * l.pack)
}

pub(crate) fn unflattened(body: &Graph) -> bool {
    kinds(body).is_some_and(|kinds| {
        body.inputs()
            .iter()
            .chain(body.outputs())
            .all(|&v| !flat(body.type_of(v), kinds[v]))
    })
}

fn stored(t: &TensorType, kind: Kind) -> bool {
    readable(t, kind) || flat(t, kind)
}

pub(crate) fn fits(body: &Graph) -> bool {
    if body
        .nodes()
        .iter()
        .any(|n| matches!(n.primitive, Primitive::Gather { .. }))
    {
        return gathered(body).is_some_and(|g| gather_fits(&g) && fits(&g.body));
    }

    let Some((rows, n)) = rows(body) else {
        return false;
    };

    let Some(kinds) = kinds(body) else {
        return false;
    };

    let outer = body.inputs().iter().chain(body.outputs());

    let tile = outer
        .clone()
        .filter(|&&v| flat(body.type_of(v), kinds[v]))
        .map(|&v| flat_rows(body.type_of(v).dtype))
        .max();

    let unit = tile.unwrap_or(16).min(rows);

    outer.clone().all(|&v| stored(body.type_of(v), kinds[v]))
        && tile.is_none_or(|_| unit == rows || rows.is_multiple_of(unit))
        && body
            .outputs()
            .iter()
            .all(|&v| matches!(kinds[v], Kind::Full | Kind::PerRow))
        && unit * n * 4 <= ROW_BYTES
}

fn gather_fits(g: &Gathered) -> bool {
    let n = g.table.shape[1];

    let full = kinds(&g.body).is_some_and(|k| k[g.body.inputs()[0]] == Kind::Full)
        && rows(&g.body) == Some((g.count, n));

    matches!(g.table.dtype, DType::F32 | DType::BF16 | DType::I32)
        && n.is_multiple_of(128)
        && g.count <= GATHER_IDS
        && full
        && g.row_bytes() <= GATHER_BYTES
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn row_node(node: &Node, args: &[usize], kind: Kind) -> String {
    let named = |params: String| {
        format!(
            "{{\"name\": \"{}\", \"params\": {{{params}}}, \"args\": {args:?}, \"kind\": \"{}\"}}",
            node.primitive.name(),
            kind.name()
        )
    };

    match &node.primitive {
        Primitive::ReduceSum { accum_dtype, .. } => {
            named(format!("\"accum_dtype\": \"{}\"", accum_dtype.full_name()))
        }
        Primitive::ReduceMax { .. }
        | Primitive::Reshape { .. }
        | Primitive::BroadcastInDim { .. } => named(String::new()),
        Primitive::Iota { dtype, .. } => named(format!("\"dtype\": \"{}\"", dtype.full_name())),
        // Splice the kind into the plain node's closing brace.
        p => {
            let plain = crate::codegen::devices::tpu::node(p, args);

            format!(
                "{}, \"kind\": \"{}\"}}",
                &plain[..plain.len() - 1],
                kind.name()
            )
        }
    }
}

#[cfg(lumen_tpu_linked)]
impl RowCodegen for Tpu {
    type Code = (String, String);
    type Options = ();

    fn row(body: &Graph, _: &[bool], _: &()) -> Result<(String, String), String> {
        let failed = |why: &str| format!("a row fusion on TPU: {why}");
        let gather = gathered(body);
        let body = gather.as_ref().map_or(body, |g| &g.body);
        let (rows, n) = rows(body).ok_or_else(|| failed("no reduction over rows"))?;
        let kinds = kinds(body).ok_or_else(|| failed("values not of whole rows"))?;

        let mut value: HashMap<Var, usize> = body
            .inputs()
            .iter()
            .enumerate()
            .map(|(k, &v)| (v, k))
            .collect();

        let mut nodes = Vec::new();

        for node in body.nodes() {
            let args: Vec<usize> = node.inputs.iter().map(|v| value[v]).collect();
            nodes.push(row_node(node, &args, kinds[node.output]));
            value.insert(node.output, body.inputs().len() + nodes.len() - 1);
        }

        let named = |v: &Var| match flat(body.type_of(*v), kinds[*v]) {
            true => "flat",
            false => kinds[*v].name(),
        };

        let operand = |v: &Var| {
            format!(
                "[\"{}\", \"{}\"]",
                body.type_of(*v).dtype.full_name(),
                named(v)
            )
        };

        let operands: Vec<String> = body.inputs().iter().map(operand).collect();

        let outputs: Vec<String> = body
            .outputs()
            .iter()
            .map(|v| {
                format!(
                    "[{}, \"{}\", \"{}\"]",
                    value[v],
                    body.type_of(*v).dtype.full_name(),
                    named(v)
                )
            })
            .collect();

        // Block rows come in multiples of the tallest tile among the operand dtypes: a flat per-row value's 1-D tile.
        let unit = body
            .inputs()
            .iter()
            .chain(body.outputs())
            .filter_map(|&v| {
                let t = body.type_of(v);

                match flat(t, kinds[v]) {
                    true => Some(flat_rows(t.dtype)),
                    false => Layout::new(t.dtype, &[1, 1]).ok().map(|l| l.rows),
                }
            })
            .max()
            .unwrap_or(8);

        let most = gather
            .as_ref()
            .map_or(usize::MAX, |g| (GATHER_BYTES / g.row_bytes()).max(1));

        let bm = block_rows(rows, n, unit, most).map_err(|e| failed(&e))?;

        let fetched = gather.as_ref().map(|g| {
            format!(
                ", \"gather\": {{\"vocab\": {}, \"dtype\": \"{}\", \"flat\": {}}}",
                g.table.shape[0],
                g.table.dtype.full_name(),
                g.flat,
            )
        });

        let spec = format!(
            "\"height\": {rows}, \"n\": {n}, \"block\": {bm}, \"inputs\": [{}], \"nodes\": [{}], \"outputs\": [{}]{}",
            operands.join(", "),
            nodes.join(", "),
            outputs.join(", "),
            fetched.as_deref().unwrap_or(""),
        );

        let kernel = match gather {
            Some(_) => format!("row_gather_{rows}x{n}_{bm}"),
            None => format!("row_{rows}x{n}_{bm}"),
        };

        Ok((kernel, spec))
    }
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn block_rows(rows: usize, n: usize, unit: usize, most: usize) -> Result<usize, String> {
    if rows < unit {
        return Ok(rows);
    }

    let cap = (ROW_BYTES / (n * 4)).min(most).max(unit);

    block(rows, unit, cap)
        .or_else(|| (rows * n * 4 <= 2 * ROW_BYTES && rows <= 2 * most).then_some(rows))
        .ok_or_else(|| "its rows have no block of whole tiles".into())
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn kernel(step: &StepBase) -> Result<Kernel, String> {
    let Primitive::Fusion { body, .. } = &step.primitive else {
        unreachable!("a row fusion")
    };

    let (kernel, spec) = Tpu::row(body, &[], &()).map_err(|e| format!("{}: {e}", step.label))?;

    Ok(Kernel::new(
        "lumen.codegen.row.tpu.kernel",
        kernel,
        spec,
        Rows::Split,
    ))
}
