pub(crate) mod cross_entropy;
pub(crate) mod launch;
pub(crate) mod row;

use crate::codegen::dot_general::triton::launch::{DOT_ROW, is_gemm};
use crate::plan::TritonStep;
use crate::plan::step::Tensors;
use std::fmt::Write;

use indoc::formatdoc;

use crate::codegen::devices::triton::{Triton, indented, named, triton_type};
use crate::codegen::dot_general::GemmCodegen;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::codegen::regions::{Columns, Region, gemm_expanded, gemm_regions};
use crate::codegen::store::triton::{gather_index, load, stored_at};
use crate::graph::{Graph, Node, Primitive, TensorType, Var};
use crate::tensor::contiguous_strides;

pub(crate) struct GemmCode {
    /// `[batch, m, k, n]`.
    pub(crate) sizes: [usize; 4],
    pub(crate) prologue_a: (String, String),
    pub(crate) prologue_b: (String, String),
    pub(crate) epilogue: (String, String),
}

type Layout<'a> = (&'a [usize], &'a [usize]);
type Owned = (Vec<usize>, Vec<usize>);

pub(crate) struct Layouts {
    pub(crate) lhs: Owned,
    pub(crate) rhs: Owned,
    pub(crate) inputs: Vec<Owned>,
    pub(crate) outputs: Vec<Owned>,
}

fn view((shape, strides): &Owned) -> Layout<'_> {
    (shape, strides)
}

impl GemmCodegen for Triton {
    type Code = GemmCode;
    type Options = Layouts;

    fn gemm(
        body: &Graph,
        dot: &Node,
        by_value: &[bool],
        layouts: &Layouts,
    ) -> Result<GemmCode, String> {
        let product = body.type_of(dot.output);
        let contiguous = contiguous_strides(&product.shape);

        let mut code = gemm(
            &dot.primitive,
            view(&layouts.lhs),
            view(&layouts.rhs),
            (&product.shape, &contiguous),
        );

        let [_, rows, _, cols] = code.sizes;
        let inputs: Vec<Layout> = layouts.inputs.iter().map(view).collect();
        let outputs: Vec<Layout> = layouts.outputs.iter().map(view).collect();
        code.epilogue = epilogue(body, by_value, dot, &inputs, &outputs, [rows, cols]);
        Ok(code)
    }
}

pub(crate) fn gemm(dot: &Primitive, lhs: Layout, rhs: Layout, out: Layout) -> GemmCode {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        rhs_batch,
        ..
    } = dot
    else {
        unreachable!("a dot_general")
    };

    // Dims that are neither contracting nor batch, in operand order; they flatten into m or n.
    let free = |rank: usize, contracting: &[usize], batch: &[usize]| -> Vec<usize> {
        (0..rank)
            .filter(|d| !contracting.contains(d) && !batch.contains(d))
            .collect()
    };

    let lhs_free = free(lhs.0.len(), lhs_contracting, lhs_batch);
    let rhs_free = free(rhs.0.len(), rhs_contracting, rhs_batch);
    let (batch, rows) = (lhs_batch.len(), lhs_free.len());
    // The output is laid out as batch dims, then lhs free dims, then rhs free dims.
    let out_dims: Vec<usize> = (0..out.0.len()).collect();

    let (out_batch, out_rows, out_cols) = (
        &out_dims[..batch],
        &out_dims[batch..batch + rows],
        &out_dims[batch + rows..],
    );

    let size = |shape: &[usize], dims: &[usize]| dims.iter().map(|&d| shape[d]).product();

    // Flattened index offset of each logical coordinate (`l`, `m`/`n`, `k`) through the operand's strides.
    let address = |terms: [(&str, Layout, &[usize]); 3]| -> String {
        let offsets: Vec<String> = terms
            .iter()
            .filter_map(|&(idx, (shape, strides), dims)| {
                let shape: Vec<usize> = dims.iter().map(|&d| shape[d]).collect();
                let strides: Vec<usize> = dims.iter().map(|&d| strides[d]).collect();

                // A coordinate of one element is read at 0, its own index there; a broadcast one keeps
                // its tile's shape with zeros. The batch `l` is a scalar with no shape to keep, so a zero
                // offset is left out: added, it hides the pointer's alignment from Triton (a 4096
                // bfloat16 GEMM's loads are no longer vectorized: 744 vs 201 µs on an H100).
                match gather_index(idx, &shape, &strides).as_str() {
                    "0" if idx == "l" => None,
                    "0" if shape.iter().product::<usize>() == 1 => Some(idx.to_string()),
                    "0" => Some(format!("tl.zeros_like({idx})")),
                    offset => Some(offset.to_string()),
                }
            })
            .collect();
        offsets.join(" + ")
    };

    let prologue = |rows: &str, cols: &str, at: String| {
        named(
            "prologue",
            formatdoc!(
                "
                @triton.jit
                def NAME(ptr, l, {rows}, {cols}, mask):
                    return tl.load(ptr + {at}, mask=mask, other=0)
                "
            ),
        )
    };

    let a = address([
        ("l", lhs, lhs_batch),
        ("m", lhs, &lhs_free),
        ("k", lhs, lhs_contracting),
    ]);

    let b = address([
        ("l", rhs, rhs_batch),
        ("k", rhs, rhs_contracting),
        ("n", rhs, &rhs_free),
    ]);

    let d = address([
        ("l", out, out_batch),
        ("m", out, out_rows),
        ("n", out, out_cols),
    ]);

    GemmCode {
        sizes: [
            size(lhs.0, lhs_batch),
            size(lhs.0, &lhs_free),
            size(lhs.0, lhs_contracting),
            size(rhs.0, &rhs_free),
        ],
        prologue_a: prologue("m", "k", a),
        prologue_b: prologue("k", "n", b),
        epilogue: named(
            "epilogue",
            formatdoc!(
                "
                @triton.jit
                def NAME(ptr, EXTRA, l, m, n, value, mask):
                    tl.store(ptr + {d}, value.to(ptr.dtype.element_ty), mask=mask)
                "
            ),
        ),
    }
}

pub(crate) use crate::codegen::kinds::gemm_dot;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EpilogueFlags {
    pub(crate) interleaved: bool,
    pub(crate) group: usize,
    pub(crate) rows: bool,
}

impl EpilogueFlags {
    fn halves(&self) -> bool {
        self.group > 1 && !self.interleaved
    }
}

pub(crate) fn gemm_flags(body: &Graph, dot: &Node) -> EpilogueFlags {
    let rank = body.type_of(dot.output).shape.len();

    let Some(regions) = gemm_regions(body, dot) else {
        return EpilogueFlags {
            group: 1,
            ..EpilogueFlags::default()
        };
    };

    let halves =
        |c: &Columns| matches!(&c.region, Region::Group(m) if m[0].inputs[0] == dot.output);

    match regions.as_slice() {
        [c] if halves(c) => EpilogueFlags {
            interleaved: false,
            group: c.k(),
            rows: c.axis + 1 != rank,
        },
        _ => EpilogueFlags {
            interleaved: true,
            group: 1,
            rows: regions[0].axis + 1 != rank,
        },
    }
}

pub(crate) fn updated(body: &Graph, v: Var) -> Option<&Node> {
    body.nodes().iter().find(|n| {
        n.output == v
            && matches!(n.primitive, Primitive::DynamicUpdateSlice)
            && body.inputs().contains(&n.inputs[0])
    })
}

fn slot(emitter: &mut Emitter, body: &Graph, update: &Node) -> (String, String) {
    let (x, written) = (
        body.type_of(update.inputs[0]),
        body.type_of(update.inputs[1]),
    );
    let (spans, strides) = (
        contiguous_strides(&written.shape),
        contiguous_strides(&x.shape),
    );
    let value = emitter.value(update.inputs[1], "j".into());

    let terms: Vec<String> = (0..x.shape.len())
        .filter(|&d| x.shape[d] != 1)
        .map(|d| {
            let start = emitter.value(update.inputs[2 + d], "0".into());
            let most = x.shape[d] - written.shape[d];

            format!(
                "((j // {}) % {} + tl.minimum(tl.maximum(({start}).to(tl.int64), 0), {most})) * {}",
                spans[d], written.shape[d], strides[d]
            )
        })
        .collect();

    let at = match terms.is_empty() {
        true => "j".to_string(),
        false => terms.join(" + "),
    };

    (value, at)
}

fn depends(body: &Graph, v: Var, on: &[Var]) -> bool {
    let producer = body.nodes().iter().find(|n| n.output == v);
    on.contains(&v) || producer.is_some_and(|n| n.inputs.iter().any(|&u| depends(body, u, on)))
}

fn split(code: &mut String, x: &str, k: usize, columns: bool, name: &str) -> Vec<String> {
    let bits = k.ilog2() as usize;
    let twos = vec!["2"; bits].join(", ");

    match columns {
        true => writeln!(
            code,
            "    {name} = tl.reshape({x}, ({x}.shape[0], {x}.shape[1] // {k}, {twos}))"
        ),
        // Rows: move the k-sized split axes after the column axis so `tl.split` peels them off.
        false => {
            let order: Vec<String> = std::iter::once(0)
                .chain(std::iter::once(bits + 1))
                .chain(1..=bits)
                .map(|d| d.to_string())
                .collect();

            writeln!(
                code,
                "    {name} = tl.permute(tl.reshape({x}, ({x}.shape[0] // {k}, {twos}, {x}.shape[1])), ({}))",
                order.join(", ")
            )
        }
    }
    .unwrap();

    // Each split level halves every part; the bit set at `level` becomes part of the member index.
    let mut parts = vec![(name.to_string(), 0)];

    for level in 0..bits {
        parts = parts
            .into_iter()
            .flat_map(|(p, member)| {
                writeln!(code, "    {p}_0, {p}_1 = tl.split({p})").unwrap();

                [
                    (format!("{p}_0"), member),
                    (format!("{p}_1"), member + (1 << level)),
                ]
            })
            .collect();
    }

    parts.sort_by_key(|&(_, member)| member);
    parts.into_iter().map(|(p, _)| p).collect()
}

pub(crate) fn epilogue(
    body: &Graph,
    by_value: &[bool],
    dot: &Node,
    inputs: &[Layout],
    outputs: &[Layout],
    [rows, cols]: [usize; 2],
) -> (String, String) {
    let loads: String = inputs
        .iter()
        .enumerate()
        .filter(|&(k, _)| !by_value[k])
        .map(|(k, &(shape, strides))| {
            let (name, source) = load(shape, strides);
            source.replace(&format!("def {name}("), &format!("def LOAD{k}(")) + "\n\n"
        })
        .collect();

    // Extra inputs and secondary output pointers arrive packed in the `EXTRA` tuple.
    let mut code: String = (0..inputs.len())
        .map(|k| format!("    in{k} = EXTRA[{k}]\n"))
        .collect();

    let pointers: Vec<String> = (0..outputs.len())
        .map(|o| match o {
            0 => "ptr".to_string(),
            _ => {
                writeln!(code, "    out{o} = EXTRA[{}]", inputs.len() + o - 1).unwrap();
                format!("out{o}")
            }
        })
        .collect();

    let store = |o: usize, index: &str, value: &str, mask: &str| {
        let (shape, strides) = outputs[o];
        format!(
            "tl.store({} + {}, {value}, mask={mask})",
            pointers[o],
            stored_at(index, shape, strides)
        )
    };

    let product = Product {
        value: dot.output,
        regions: gemm_regions(body, dot),
        flags: gemm_flags(body, dot),
        expanded: gemm_expanded(body, dot),
    };

    code += &product.stores(body, by_value, [rows, cols], &store);

    named(
        "epilogue",
        formatdoc!(
            "
            {loads}@triton.jit
            def NAME(ptr, EXTRA, l, m, n, value, mask):
            {code}"
        ),
    )
}

pub(crate) struct Product<'a> {
    pub(crate) value: Var,
    pub(crate) regions: Option<Vec<Columns<'a>>>,
    pub(crate) flags: EpilogueFlags,
    pub(crate) expanded: Option<([Var; 2], crate::codegen::regions::Expansion)>,
}

impl Product<'_> {
    pub(crate) fn stores(
        &self,
        body: &Graph,
        by_value: &[bool],
        [rows, cols]: [usize; 2],
        store: &dyn Fn(usize, &str, &str, &str) -> String,
    ) -> String {
        let t = triton_type(body.type_of(self.value).dtype).expect("a Triton dtype");
        let rank = body.type_of(self.value).shape.len();
        let flags = self.flags;
        let mut code = String::new();

        let regions: Vec<(usize, usize, usize, Vec<Var>, bool)> = match &self.regions {
            Some(regions) => regions
                .iter()
                .map(|c| {
                    let interleaved = c.k() > 1 && !flags.halves();
                    (c.axis, c.offset, c.width, c.members(), interleaved)
                })
                .collect(),
            None => vec![(rank - 1, 0, cols, vec![self.value], false)],
        };

        // The value itself, when an output besides its regions (a split-K combine's sum read whole), stored once.
        if self.regions.is_some() && !flags.halves() {
            for (o, _) in body
                .outputs()
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v == self.value)
            {
                let index = format!("l * {} + m * {cols} + n", rows * cols);
                let value = format!("value.to({t})");
                writeln!(code, "    {}", store(o, &index, &value, "mask")).unwrap();
            }
        }

        let mut locals = 0;

        for (r, (axis, offset, width, members, interleaved)) in regions.into_iter().enumerate() {
            let columns = axis + 1 == rank;
            let k = members.len();
            let (coord, end) = (if columns { "n" } else { "m" }, offset + width);
            let size = width / k;
            let mut seeds = Vec::new();

            if flags.halves() {
                writeln!(code, "    r{r}_c = {coord}\n    r{r}_keep = mask").unwrap();

                for (member, &v) in members.iter().enumerate() {
                    writeln!(code, "    r{r}_a{member} = value[{member}].to({t})").unwrap();
                    seeds.push((v, format!("r{r}_a{member}")));
                }

                writeln!(code, "    r{r}_local = r{r}_c").unwrap();
            } else if interleaved {
                let tiles = split(&mut code, "value", k, columns, &format!("r{r}_value"));
                let c = split(&mut code, coord, k, columns, &format!("r{r}_coord"));
                let keep = split(&mut code, "mask", k, columns, &format!("r{r}_mask"));

                writeln!(
                    code,
                    "    r{r}_c = {}\n    r{r}_keep = {} & (r{r}_c >= {offset}) & (r{r}_c < {end})\n    r{r}_local = (r{r}_c - {offset}) // {k}",
                    c[0], keep[0]
                )
                .unwrap();

                for (member, &v) in members.iter().enumerate() {
                    writeln!(code, "    r{r}_a{member} = {}.to({t})", tiles[member]).unwrap();
                    seeds.push((v, format!("r{r}_a{member}")));
                }
            } else {
                writeln!(
                    code,
                    "    r{r}_c = {coord}\n    r{r}_keep = mask & (r{r}_c >= {offset}) & (r{r}_c < {end})\n    r{r}_local = r{r}_c - {offset}\n    r{r}_a0 = value.to({t})"
                )
                .unwrap();

                seeds.push((members[0], format!("r{r}_a0")));
            }

            // Flat index of the tile within the region's own (narrower) output.
            let index = match columns {
                true => format!("l * {} + m * {size} + r{r}_local", rows * size),
                false => format!("l * {} + r{r}_local * {cols} + n", size * cols),
            };

            let mut emitter = Emitter::new(body, by_value);
            emitter.locals = locals;
            emitter.mask = format!("r{r}_keep");

            for (v, tile) in seeds {
                emitter.registers.insert(v);
                emitter.values.insert((v, "j".into()), tile);
            }

            writeln!(emitter.lines, "    j = {index}").unwrap();
            let mut stores = String::new();

            for (o, &v) in body.outputs().iter().enumerate() {
                if !depends(body, v, &members) {
                    continue;
                }

                // An update writes the region's values into its operand's slot (`pos` of a KV cache), the
                // operand's other elements left as they are (the output holds the operand).
                if let Some(update) = updated(body, v) {
                    let (value, at) = slot(&mut emitter, body, update);
                    let keep = format!("r{r}_keep");
                    writeln!(stores, "    {}", store(o, &at, &value, &keep)).unwrap();
                    continue;
                }

                // An expansion (as on MPS) stores its two dot-shaped operands into their slots of the
                // concatenation, `width` elements apart in runs of `width`.
                let parts = match (o, self.expanded) {
                    (0, Some(([a, b], _))) => {
                        let concat = body.nodes().iter().find(|n| n.output == v);

                        let Some(Primitive::Concatenate { dimension, .. }) =
                            concat.map(|n| &n.primitive)
                        else {
                            unreachable!("an expansion's concatenation")
                        };

                        let product = &body.type_of(self.value).shape;
                        let width: usize =
                            product[(*dimension).min(product.len())..].iter().product();

                        writeln!(
                            stores,
                            "    jx0 = (j // {width}) * {} + j % {width}\n    jx1 = jx0 + {width}",
                            2 * width
                        )
                        .unwrap();

                        vec![(a, "jx0"), (b, "jx1")]
                    }
                    _ => vec![(v, "j")],
                };

                for (v, index) in parts {
                    let value = emitter.value(v, "j".into());
                    let keep = format!("r{r}_keep");
                    writeln!(stores, "    {}", store(o, index, &value, &keep)).unwrap();
                }
            }

            locals = emitter.locals;
            let block = format!("{}{stores}", emitter.lines);

            // Skip regions the tile doesn't overlap; in halves mode each tile covers every part.
            match flags.halves() {
                false => write!(
                    code,
                    "    if (tl.max(r{r}_c) >= {offset}) & (tl.min(r{r}_c) < {end}):\n{}",
                    indented(&block)
                ),
                true => write!(code, "{block}"),
            }
            .unwrap();
        }

        code
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub block_m: usize,
    pub block_n: usize,
    pub block_k: usize,
    pub group_m: usize,
    pub stages: usize,
    pub warps: usize,
}

pub(crate) const CONFIGS: [Config; 7] = [
    Config {
        block_m: 128,
        block_n: 256,
        block_k: 64,
        group_m: 8,
        stages: 3,
        warps: 8,
    },
    Config {
        block_m: 64,
        block_n: 256,
        block_k: 32,
        group_m: 8,
        stages: 4,
        warps: 4,
    },
    Config {
        block_m: 128,
        block_n: 128,
        block_k: 32,
        group_m: 8,
        stages: 4,
        warps: 4,
    },
    Config {
        block_m: 128,
        block_n: 64,
        block_k: 32,
        group_m: 8,
        stages: 4,
        warps: 4,
    },
    Config {
        block_m: 64,
        block_n: 128,
        block_k: 32,
        group_m: 8,
        stages: 4,
        warps: 4,
    },
    Config {
        block_m: 128,
        block_n: 32,
        block_k: 32,
        group_m: 8,
        stages: 4,
        warps: 4,
    },
    Config {
        block_m: 64,
        block_n: 32,
        block_k: 32,
        group_m: 8,
        stages: 5,
        warps: 2,
    },
];

pub(crate) const UNTUNED: usize = 2;

pub(crate) const GEMV_ROWS: usize = 8;

pub(crate) fn gemv(dot: &Primitive, lhs: &TensorType, rhs: &TensorType) -> bool {
    let Primitive::DotGeneral {
        lhs_contracting,
        rhs_contracting,
        lhs_batch,
        accum_dtype,
        ..
    } = dot
    else {
        return false;
    };

    let free: usize = (0..lhs.shape.len())
        .filter(|d| !lhs_contracting.contains(d) && !lhs_batch.contains(d))
        .map(|d| lhs.shape[d])
        .product();

    accum_dtype.is_float()
        && free <= GEMV_ROWS
        && rhs_contracting.as_slice() == [rhs.shape.len().saturating_sub(1)]
}

pub(crate) fn gemv_body(body: &Graph) -> bool {
    gemm_dot(body).is_some_and(|d| {
        gemv(
            &d.primitive,
            body.type_of(d.inputs[0]),
            body.type_of(d.inputs[1]),
        )
    })
}

pub(crate) fn gemv_configs(m: usize) -> Vec<Config> {
    let block_m = m.next_power_of_two();
    let mut out = Vec::new();

    for block_n in [8, 16, 32, 64] {
        for block_k in [64, 128, 256, 512] {
            for warps in [2, 4, 8] {
                if block_m * block_n * block_k <= GEMV_ELEMENTS
                    && block_n * block_k >= 32 * warps * 8
                {
                    out.push(Config {
                        block_m,
                        block_n,
                        block_k,
                        group_m: 1,
                        stages: 1,
                        warps,
                    });
                }
            }
        }
    }

    out
}

fn gemv_rows(step: &TritonStep) -> Option<usize> {
    let dot = match &step.primitive {
        Primitive::Fusion { body, .. } => {
            let dot = gemm_dot(body)?;
            (dot.primitive.clone(), body.type_of(dot.inputs[0]).clone())
        }
        p => (p.clone(), step.inputs.first()?.1.clone()),
    };

    let (
        Primitive::DotGeneral {
            lhs_contracting,
            lhs_batch,
            ..
        },
        lhs,
    ) = &dot
    else {
        return None;
    };

    Some(
        (0..lhs.shape.len())
            .filter(|d| !lhs_contracting.contains(d) && !lhs_batch.contains(d))
            .map(|d| lhs.shape[d])
            .product(),
    )
}

const GEMV_ELEMENTS: usize = 16 << 10;

pub(crate) fn untuned_gemv(m: usize) -> Config {
    let (block_m, block_n) = (m.next_power_of_two(), 16);

    Config {
        block_m,
        block_n,
        block_k: (GEMV_ELEMENTS / (block_m * block_n)).min(256),
        group_m: 1,
        stages: 1,
        warps: 4,
    }
}

/// Wider rows leave too few programs when tiled whole (H100 bf16 at 512: 121 vs 112 us).
pub(crate) const ROW_TILE: usize = 256;

const ROW_TILE_ELEMENTS: usize = 32 << 10;

pub(crate) fn row_gemm_configs(n: usize) -> Vec<Config> {
    let block_n = n.next_power_of_two().max(16);
    let mut configs = Vec::new();

    for block_m in [16, 32, 64] {
        if block_m > 16 && block_m * block_n > ROW_TILE_ELEMENTS {
            continue;
        }

        for block_k in [32, 64] {
            for warps in [4, 8] {
                configs.push(Config {
                    block_m,
                    block_n,
                    block_k,
                    group_m: 1,
                    stages: 2,
                    warps,
                });
            }
        }
    }

    configs
}

pub(crate) fn untuned_row_gemm(n: usize) -> Config {
    let block_n = n.next_power_of_two().max(16);

    Config {
        block_m: (ROW_TILE_ELEMENTS / block_n).clamp(16, 64),
        block_n,
        block_k: 32,
        group_m: 1,
        stages: 2,
        warps: 8,
    }
}

/// Matches the narrowest candidate `BLOCK_SIZE_N` so any tile writes whole partials.
pub(crate) const PARTIAL_WIDTH: usize = 32;

crate::autotune::python::config_class! {
    PyTritonGemmConfig(Config) = "TritonGemmConfig" {
        block_m: usize,
        block_n: usize,
        block_k: usize,
        stages: usize,
        warps: usize,
        group_m: usize = 8,
    }

    #[staticmethod]
    #[pyo3(signature = (row=None))]
    fn candidates(row: Option<usize>) -> Vec<Self> {
        match row {
            Some(n) => row_gemm_configs(n),
            None => CONFIGS.to_vec(),
        }
        .into_iter()
        .map(PyTritonGemmConfig)
        .collect()
    }
}

pub(crate) struct Gemm;

impl crate::codegen::kernel::Kernel for Gemm {
    type Step = TritonStep;
    type Buffers = Tensors;
    type Config = Config;

    fn configs(&self, step: &TritonStep) -> Vec<Config> {
        match &step.primitive {
            Primitive::Fusion { name, body, .. }
                if name == DOT_ROW && row::tile_scratch(body).is_none() =>
            {
                row_gemm_configs(step.output.1.shape.last().copied().unwrap_or(1))
            }
            _ if launch::runs_gemv(step) => gemv_configs(gemv_rows(step).unwrap_or(1)),
            _ if is_gemm(step) => CONFIGS.to_vec(),
            _ => Vec::new(),
        }
    }

    fn run(
        &self,
        step: &TritonStep,
        config: Option<&Config>,
        (inputs, out, outs, scratch): &Tensors,
    ) -> Result<(), String> {
        launch::gemm(step, inputs, out, outs, scratch.as_ref(), config)
    }
}
