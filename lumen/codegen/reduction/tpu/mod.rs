#[cfg(lumen_tpu_linked)]
use std::collections::HashMap;

#[cfg(lumen_tpu_linked)]
use crate::DType;
#[cfg(lumen_tpu_linked)]
use crate::codegen::devices::tpu::{Kernel, Rows};
#[cfg(lumen_tpu_linked)]
use crate::codegen::devices::tpu::{Tpu, node};
#[cfg(lumen_tpu_linked)]
use crate::codegen::dot_general::tpu::block;
#[cfg(lumen_tpu_linked)]
use crate::codegen::reduction::ReductionCodegen;
#[cfg(lumen_tpu_linked)]
use crate::device::tpu::layout::Layout as Tiles;
#[cfg(lumen_tpu_linked)]
use crate::graph::Var;
use crate::graph::{Graph, Node, Primitive, TensorType};
#[cfg(lumen_tpu_linked)]
use crate::plan::StepBase;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Layout {
    Rows {
        rank: usize,
        lead: usize,
        h: usize,
        m: usize,
        n: usize,
    },
    Columns {
        lead: usize,
        m: usize,
        n: usize,
    },
    /// Leading reduced slabs (`lead`) of kept slabs (`keep`) of `[m, n]`.
    Slabs {
        lead: usize,
        keep: usize,
        m: usize,
        n: usize,
    },
    Total {
        lead: usize,
        m: usize,
        n: usize,
        flat: bool,
    },
}

pub(crate) fn axes(p: &Primitive) -> Option<&[usize]> {
    match p {
        Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } => Some(axes),
        _ => None,
    }
}

pub(crate) fn layout(x: &TensorType, axes: &[usize]) -> Option<Layout> {
    let r = x.shape.len();
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    let s = &x.shape;

    if r == 1 && sorted == [0] {
        return Some(Layout::Total {
            lead: 1,
            m: 1,
            n: s[0],
            flat: true,
        });
    }

    if r < 2 {
        return None;
    }

    let (lead, m, n) = (s[..r - 2].iter().product(), s[r - 2], s[r - 1]);

    if sorted == [r - 1] {
        let h = if r >= 3 { s[r - 3] } else { 1 };
        let lead = s[..r.saturating_sub(3)].iter().product();

        return Some(Layout::Rows {
            rank: r,
            lead,
            h,
            m,
            n,
        });
    }

    if sorted.iter().copied().eq(0..r) {
        return Some(Layout::Total {
            lead,
            m,
            n,
            flat: false,
        });
    }

    if sorted.iter().copied().eq(0..r - 1) {
        return Some(Layout::Columns { lead, m, n });
    }

    let k = sorted.len();

    if k > 0 && k <= r - 2 && sorted.iter().copied().eq(0..k) {
        return Some(Layout::Slabs {
            lead: s[..k].iter().product(),
            keep: s[k..r - 2].iter().product(),
            m,
            n,
        });
    }

    None
}

pub(crate) fn reducible(graph: &Graph, node: &Node) -> bool {
    let Some(axes) = axes(&node.primitive) else {
        return false;
    };

    let (x, out) = (graph.type_of(node.inputs[0]), graph.type_of(node.output));
    let narrow = |t: &TensorType| t.dtype.bits() <= 32 && t.dtype != crate::DType::Bool;
    narrow(x) && narrow(out) && x.numel() > 0 && layout(x, axes).is_some()
}

#[cfg(lumen_tpu_linked)]
fn reduced(p: &Primitive) -> String {
    match p {
        Primitive::ReduceSum { accum_dtype, .. } => {
            format!(
                "{{\"name\": \"sum\", \"accum\": \"{}\"}}",
                accum_dtype.full_name()
            )
        }
        _ => "{\"name\": \"max\"}".into(),
    }
}

#[cfg(lumen_tpu_linked)]
fn shown(layout: &Layout) -> String {
    match *layout {
        Layout::Rows {
            rank,
            lead,
            h,
            m,
            n,
        } => format!(
            "\"layout\": \"rows\", \"rank\": {rank}, \"lead\": {lead}, \"h\": {h}, \"m\": {m}, \"n\": {n}"
        ),
        Layout::Columns { lead, m, n } => {
            format!("\"layout\": \"columns\", \"lead\": {lead}, \"m\": {m}, \"n\": {n}")
        }
        Layout::Slabs { lead, keep, m, n } => format!(
            "\"layout\": \"slabs\", \"lead\": {lead}, \"keep\": {keep}, \"m\": {m}, \"n\": {n}"
        ),
        Layout::Total { lead, m, n, flat } => format!(
            "\"layout\": \"total\", \"lead\": {lead}, \"m\": {m}, \"n\": {n}, \"flat\": {flat}"
        ),
    }
}

#[cfg(lumen_tpu_linked)]
pub(crate) struct Spec {
    pub(crate) kernel: String,
    pub(crate) spec: String,
}

#[cfg(lumen_tpu_linked)]
impl ReductionCodegen for Tpu {
    type Code = Spec;

    fn reduction(body: &Graph, _: &[bool], root: &Node) -> Result<Spec, String> {
        let failed = |why: &str| format!("a reduction on TPU: {why}");
        let nodes = body.nodes();

        let at = nodes
            .iter()
            .position(|n| n.output == root.output)
            .ok_or_else(|| failed("no reduction"))?;

        let reduce = &nodes[at];
        let (x, out) = (body.type_of(reduce.inputs[0]), body.type_of(reduce.output));

        let layout = layout(x, axes(&reduce.primitive).expect("a reduction"))
            .ok_or_else(|| failed("a reduction over axes no layout takes"))?;

        let mut feeds = vec![false; body.types.len()];
        feeds[reduce.inputs[0]] = true;

        for n in nodes[..at].iter().rev() {
            if feeds[n.output] {
                n.inputs.iter().for_each(|&v| feeds[v] = true);
            }
        }

        let k = body.inputs().len();

        let mut value: HashMap<Var, usize> = body
            .inputs()
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i))
            .collect();

        let mut prologue = Vec::new();

        for n in nodes.iter().filter(|n| feeds[n.output]) {
            let args: Vec<usize> = n.inputs.iter().map(|v| value[v]).collect();
            prologue.push(node(&n.primitive, &args));
            value.insert(n.output, k + prologue.len() - 1);
        }

        // The reduction's result takes the value slot right after the prologue.
        value.insert(reduce.output, k + prologue.len());
        let mut epilogue = Vec::new();
        let mut copied: HashMap<Var, usize> = HashMap::new();

        for (i, n) in nodes.iter().enumerate() {
            if i == at || feeds[n.output] {
                continue;
            }

            let mut args = Vec::new();

            for &v in &n.inputs {
                // Constants shared with the prologue are re-emitted in the epilogue; other prologue values aren't kept.
                let shared = feeds[v] && v != reduce.inputs[0];
                let made = nodes.iter().find(|m| m.output == v);

                match made {
                    Some(m) if shared && m.inputs.is_empty() => {
                        let at = *copied.entry(v).or_insert_with(|| {
                            epilogue.push(node(&m.primitive, &[]));
                            k + prologue.len() + epilogue.len()
                        });

                        args.push(at);
                    }
                    Some(_) if shared => return Err(failed("its epilogue reads its prologue")),
                    _ => args.push(value[&v]),
                }
            }

            epilogue.push(node(&n.primitive, &args));
            value.insert(n.output, k + prologue.len() + epilogue.len());
        }

        let kinds: Vec<String> = body
            .inputs()
            .iter()
            .map(|&v| {
                let t = body.type_of(v);

                let kind = match () {
                    _ if t.shape.is_empty() => "scalar",
                    _ if t.shape == x.shape => "in",
                    _ if t.shape == out.shape => "out",
                    _ => {
                        return Err(failed(&format!(
                            "an operand {t} of neither its input's nor its output's shape"
                        )));
                    }
                };

                Ok(format!("[\"{}\", \"{kind}\"]", t.dtype.full_name()))
            })
            .collect::<Result<_, _>>()?;

        let result = body.type_of(body.outputs()[0]);

        let dtypes = |kind: &str| -> Vec<DType> {
            body.inputs()
                .iter()
                .map(|&v| body.type_of(v))
                .filter(|t| match kind {
                    "in" => t.shape == x.shape,
                    _ => t.shape == out.shape && !t.shape.is_empty(),
                })
                .map(|t| t.dtype)
                .chain(match kind {
                    "in" => vec![x.dtype],
                    _ => vec![out.dtype, result.dtype],
                })
                .collect()
        };

        let blocks = blocks(&layout, &dtypes("in"), &dtypes("out")).map_err(|e| failed(&e))?;

        let spec = format!(
            "{}, \"blocks\": {blocks:?}, \"inputs\": [{}], \"prologue\": [{}], \"operand\": {}, \"reduce\": {}, \
             \"epilogue\": [{}], \"result\": {}, \"accum\": \"{}\", \"output\": \"{}\"",
            shown(&layout),
            kinds.join(", "),
            prologue.join(", "),
            value[&reduce.inputs[0]],
            reduced(&reduce.primitive),
            epilogue.join(", "),
            value[&body.outputs()[0]],
            out.dtype.full_name(),
            result.dtype.full_name(),
        );

        let kind = match layout {
            Layout::Rows { .. } => "rows",
            Layout::Columns { .. } => "columns",
            Layout::Slabs { .. } => "slabs",
            Layout::Total { .. } => "total",
        };

        let shown: Vec<String> = blocks.iter().map(usize::to_string).collect();

        Ok(Spec {
            kernel: format!("reduce_{kind}_{}_{}", x.dtype, shown.join("x")),
            spec,
        })
    }
}

#[cfg(lumen_tpu_linked)]
const BLOCK_BYTES: usize = 1 << 21;

#[cfg(lumen_tpu_linked)]
fn tile_rows(dtypes: &[DType]) -> Result<usize, String> {
    dtypes
        .iter()
        .map(|&d| Tiles::new(d, &[1, 1]).map(|l| l.rows))
        .try_fold(8, |most, rows| rows.map(|r| most.max(r)))
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn blocks(layout: &Layout, ins: &[DType], outs: &[DType]) -> Result<Vec<usize>, String> {
    let failed = |what: &str| format!("{what} has no block of whole tiles");
    let rows_in = tile_rows(ins)?;
    let lanes = |n: usize, cap: usize| block(n, 128, cap).unwrap_or(n);

    match *layout {
        Layout::Rows { rank, h, m, n, .. } => {
            let bh = match rank {
                2 => 1,
                _ => {
                    let unit = tile_rows(outs)?;
                    block(h, unit, unit).ok_or_else(|| failed("its rows' rows"))?
                }
            };

            let bn = lanes(n, 512);
            let unit_m = (if rank == 2 { 1024 } else { 128 }).max(rows_in);
            let cap = 1024.min((BLOCK_BYTES / (bh * bn)).max(unit_m));
            let bm = block(m, unit_m, cap).ok_or_else(|| failed("its rows"))?;
            Ok(vec![bh, bm, bn])
        }
        Layout::Columns { m, n, .. } => {
            let bn = block(n, 1024, 2048).unwrap_or(n);
            // Accumulator is f32 or wider.
            let cap = (BLOCK_BYTES / (4 * bn)).max(rows_in);
            let bm = block(m, rows_in, cap).ok_or_else(|| failed("its rows"))?;
            Ok(vec![bm, bn])
        }
        Layout::Slabs { m, n, .. } => {
            let rows = rows_in.max(tile_rows(outs)?);
            let bn = lanes(n, 2048);
            let cap = (BLOCK_BYTES / (4 * bn)).max(rows);
            let bm = block(m, rows, cap).ok_or_else(|| failed("its rows"))?;
            Ok(vec![bm, bn])
        }
        Layout::Total { n, flat: true, .. } => Ok(vec![block(n, 1024, 64 * 1024).unwrap_or(n)]),
        Layout::Total { m, n, .. } => {
            let bn = lanes(n, 2048);
            let cap = (BLOCK_BYTES / (4 * bn)).max(rows_in);
            let bm = block(m, rows_in, cap).ok_or_else(|| failed("its rows"))?;
            Ok(vec![bm, bn])
        }
    }
}

#[cfg(lumen_tpu_linked)]
pub(crate) fn kernel(step: &StepBase) -> Result<Kernel, String> {
    let Primitive::Fusion { body, .. } = &step.primitive else {
        unreachable!("a reduction fusion")
    };

    let root = body
        .nodes()
        .iter()
        .find(|n| axes(&n.primitive).is_some())
        .ok_or_else(|| format!("{}: a reduction on TPU: no reduction", step.label))?;

    let code = Tpu::reduction(body, &[], root).map_err(|e| format!("{}: {e}", step.label))?;

    Ok(Kernel::new(
        "lumen.codegen.reduction.tpu.kernel",
        code.kernel,
        code.spec,
        Rows::Last,
    ))
}
