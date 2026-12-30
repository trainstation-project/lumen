//! Triton reductions: a fused reduction (sum or max, optionally split across programs), cumulative sums,
//! and the tiles and combines they share.

use std::fmt::Write;

use indoc::formatdoc;

use super::ReductionCodegen;
use crate::DType;
use crate::codegen::devices::triton::*;
use crate::codegen::emitter::Emit;
use crate::codegen::emitter::triton::Emitter;
use crate::codegen::store::triton::gather_index;
use crate::graph::{Graph, Node, Primitive};
use crate::tensor::contiguous_strides;

/// Most lanes per output when the reduced axis is innermost.
const ROW_LANES: usize = 256;
/// Most lanes per output for a split reduction over the innermost axis.
const SPLIT_ROW_LANES: usize = 512;
/// Most lanes per output when the reduced axis is strided (outputs are contiguous instead).
const COLUMN_LANES: usize = 16;
/// Reductions with fewer outputs than this are split across programs to fill the GPU.
const SPLIT_BELOW: usize = 1024;
/// Reduced elements each split aims to cover.
const SPLIT_SPAN: usize = 8192;
/// Upper bound on splits per output.
const MOST_SPLITS: usize = 512;

/// A generated reduction kernel and its launch shape.
pub(crate) struct Reduction {
    pub name: String,
    pub source: String,
    /// Reduced elements each output processes per loop iteration.
    pub lanes: usize,
    /// Programs per output; above 1 the kernel writes partials and `NAME_final` combines them.
    pub splits: usize,
}

/// Programs `root`'s reduction is cut into: above 1 its kernel writes a partial per program and `NAME_final`
/// combines them. Reductions with few outputs are split so the whole GPU has work. The plan sizes the scratch
/// those partials need (`codegen::devices::triton::scratch_bytes`), so both read the split count from here.
pub(crate) fn splits_for(body: &Graph, root: &Node) -> usize {
    let axes = match &root.primitive {
        Primitive::ReduceSum { axes, .. } | Primitive::ReduceMax { axes } => axes,
        _ => return 1,
    };

    let x = body.type_of(root.inputs[0]);
    let count: usize = axes.iter().map(|&d| x.shape[d]).product();

    match body.type_of(root.output).numel() < SPLIT_BELOW {
        true => (count / SPLIT_SPAN).clamp(1, MOST_SPLITS),
        false => 1,
    }
}

/// Triton reductions: one kernel a fusion, small output counts splitting the reduced axis across programs
/// and a `NAME_final` kernel combining their partials.
impl ReductionCodegen for Triton {
    /// The kernel with its launch shape.
    type Code = Reduction;

    /// Generates a kernel reducing `root`'s operand (computed by the prologue part of `body`) and applying
    /// the rest of `body` to the result. Small output counts split the reduced axis across programs.
    fn reduction(body: &Graph, by_value: &[bool], root: &Node) -> Result<Reduction, String> {
        let x = body.type_of(root.inputs[0]);
        let a = body.type_of(root.output).dtype;
        let acc = triton_type(a).expect("a Triton dtype");

        let (axes, sum) = match &root.primitive {
            Primitive::ReduceSum { axes, .. } => (axes, true),
            Primitive::ReduceMax { axes } => (axes, false),
            p => unreachable!("{p} is not a reduction"),
        };

        // Flat offsets split into a kept part (`o`) and a reduced part (`r`), summed to address the input.
        let strides = contiguous_strides(&x.shape);
        let kept: Vec<usize> = (0..x.shape.len()).filter(|d| !axes.contains(d)).collect();
        let mut reduced = axes.clone();
        reduced.sort_unstable();
        let shape = |ds: &[usize]| ds.iter().map(|&d| x.shape[d]).collect::<Vec<_>>();
        let stride = |ds: &[usize]| ds.iter().map(|&d| strides[d]).collect::<Vec<_>>();
        let count: usize = shape(&reduced).iter().product();

        let splits = splits_for(body, root);

        let tile = Tile::new(&x.shape, |d| axes.contains(&d), count, splits > 1);

        // Offsets of the kept and reduced parts: an expression in `o` or `r` of its shape, or, of one element,
        // `o` or `r` itself, 0 wherever it is read.
        let at = |idx: &str, ds: &[usize]| match gather_index(idx, &shape(ds), &stride(ds)).as_str()
        {
            "0" => idx.to_string(),
            at => at.to_string(),
        };

        let (o_at, r_at) = (at("o", &kept), at("r", &reduced));

        let mut prologue = Emitter::new(body, by_value);
        let element = prologue.value(root.inputs[0], "j".into());

        let element = match x.dtype == a {
            true => element,
            false => format!("{element}.to({acc})"),
        };

        // Values the prologue computes that other kernels read too (hosted, as MPS writes them) are
        // written where it reads each element, once (by whichever split covers it).
        let extras = body.outputs().len() - 1;

        for (k, &v) in body.outputs()[1..].iter().enumerate() {
            let value = prologue.value(v, "j".into());

            writeln!(
                prologue.lines,
                "    STORE{}(out{}, j, {value}, mask)",
                k + 1,
                k + 1
            )
            .unwrap();
        }

        let outs: Vec<String> = (1..=extras).map(|k| format!("out{k}")).collect();
        // The epilogue starts with the reduced value bound at output index `o`.
        let mut epilogue = Emitter::new(body, by_value);
        epilogue.locals = prologue.locals;

        epilogue
            .values
            .insert((root.output, "o".into()), "reduced".into());

        let result = epilogue.value(body.outputs()[0], "o".into());

        let (lanes, outputs, tile_shape, axis) =
            (tile.lanes, tile.outputs(), tile.shape(), tile.axis());

        let (j, mask) = (
            tile.join("jo", "jr", "+"),
            tile.join("(o < n)", &format!("(r < {count})"), "&"),
        );

        let (combine, init) = (combine(sum, a), lowest(a));
        let init = if sum { "0".into() } else { init };

        let (whole, partials) = (
            reduce_along("acc", axis, sum, a, "NAME_combine"),
            reduce_along("partial", 1, sum, a, "NAME_combine"),
        );

        let (lines, tail) = (indented(&prologue.lines), &epilogue.lines);
        // Each split covers a whole number of lane-sized chunks.
        let per = count.div_ceil(splits).div_ceil(lanes) * lanes;

        // Split programs are numbered split-major: `s` picks the split, the remainder the output block.
        let (block, range, finish) = match splits {
            1 => (
                "tl.program_id(0)".to_string(),
                format!("0, {count}, {lanes}"),
                format!("    mask = o < n\n{tail}    STORE(out, o, {result}, mask)\n"),
            ),
            _ => (
                "tl.program_id(0) % tl.cdiv(n, {outputs})".to_string(),
                format!("s * {per}, tl.minimum((s + 1) * {per}, {count}), {lanes}"),
                format!("    tl.store(out + o * {splits} + s, reduced, mask=o < n)\n"),
            ),
        };

        let block = block.replace("{outputs}", &outputs);
        // A split's first pass stores only the extras (`STORE` stays unused), the second the result.
        let extra = (extras > 0).then(|| outs.join(",\n    "));
        let kernel_params = params(by_value, extra.as_deref(), 1 + extras);

        let mut source = formatdoc!(
            "
            @triton.jit
            def NAME_combine(a, b):
                return ({combine}).to(a.dtype)


            @triton.jit
            def NAME(
            {kernel_params}):
                s = tl.program_id(0) // tl.cdiv(n, {outputs})
                o = ({block}).to(tl.int64) * ({outputs}) + tl.arange(0, {outputs})
                jo = {o_at}
                empty = tl.full([], {init}, {acc})
                acc = tl.full({tile_shape}, {init}, {acc})
                for start in range({range}):
                    r = start + tl.arange(0, {lanes})
                    jr = {r_at}
                    j = {j}
                    mask = {mask}
            {lines}        acc = NAME_combine(acc, tl.where(mask, {element}, empty))
                reduced = {whole}
            {finish}"
        );

        // Second pass: each program combines the partials of its outputs, padded to a power of two.
        if splits > 1 {
            let parts = splits.next_power_of_two();

            let reads: Vec<&str> = outs
                .iter()
                .map(String::as_str)
                .chain(["partials"])
                .collect();

            let params = params(by_value, Some(&reads.join(",\n    ")), 1);

            source += &formatdoc!(
                "


                @triton.jit
                def NAME_final(
                {params}):
                    o = tl.program_id(0).to(tl.int64) * (BLOCK_SIZE // {parts}) + tl.arange(0, BLOCK_SIZE // {parts})
                    p = tl.arange(0, {parts})
                    empty = tl.full([], {init}, {acc})
                    mask = (o < n)[:, None] & (p < {splits})[None, :]
                    partial = tl.load(partials + o[:, None] * {splits} + p[None, :], mask=mask, other=empty)
                    reduced = {partials}
                    mask = o < n
                {tail}    STORE(out, o, {result}, mask)
                "
            );
        }

        let (name, source) = named("fusion", source);

        Ok(Reduction {
            name,
            source,
            lanes,
            splits,
        })
    }
}

/// Most rows of a split-K combine's block.
const COMBINE_ROWS: usize = 32;

/// Columns of a split-K combine's block.
const COMBINE_COLUMNS: usize = 128;

/// A split-K combine's sum (`root`'s, of `[chunks, ..]` products) viewed as the `[rows, columns]` product the
/// unsplit GEMM's epilogue sees, and the `[rows, columns]` block each program sums: as many rows as the product
/// has up to `COMBINE_ROWS`, so a decode step's single row runs its epilogue once, not for masked rows too.
fn combine_shape(body: &Graph, root: &Node) -> ([usize; 2], [usize; 2]) {
    let shape = &body.type_of(root.output).shape;
    let cols = shape.last().copied().unwrap_or(1);
    let rows = shape.iter().product::<usize>() / cols.max(1);
    let block = [rows.next_power_of_two().min(COMBINE_ROWS), COMBINE_COLUMNS];
    ([rows, cols], block)
}

/// Programs a split-K combine (`kinds::combine_root`) launches: one per block of its product.
pub(crate) fn combine_blocks(body: &Graph, root: &Node) -> usize {
    let ([rows, cols], [block_m, block_n]) = combine_shape(body, root);
    rows.div_ceil(block_m) * cols.div_ceil(block_n)
}

/// Generates a split-K combine (`kinds::combine_root`): each program sums one block of the product over its K
/// chunks, in chunk order (deterministic), then runs the epilogue the unsplit GEMM would (`Product::stores`):
/// the rounding cast, column regions (a merged projection's members), pair swaps, its outputs.
pub(crate) fn split_k_combine(
    body: &Graph,
    by_value: &[bool],
    root: &Node,
) -> Result<Reduction, String> {
    use crate::codegen::dot_general::triton::{EpilogueFlags, Product};
    use crate::codegen::regions::{combine_regions, combine_value};

    let products = body.type_of(root.inputs[0]);
    let a = body.type_of(root.output).dtype;
    let acc = triton_type(a).expect("a Triton dtype");
    let chunks = products.shape[0];
    let ([rows, cols], [block_m, block_n]) = combine_shape(body, root);

    let k = body
        .inputs()
        .iter()
        .position(|&v| v == root.inputs[0])
        .expect("the products are a body input");

    let element = match products.dtype == a {
        true => format!("LOAD{k}(in{k}, c * {} + m * {cols} + n, mask)", rows * cols),
        false => format!(
            "LOAD{k}(in{k}, c * {} + m * {cols} + n, mask).to({acc})",
            rows * cols
        ),
    };

    let value = combine_value(body, root);
    let regions = combine_regions(body, value);

    let flags = EpilogueFlags {
        interleaved: regions.is_some(),
        group: 1,
        rows: false,
    };

    let product = Product {
        value,
        regions,
        flags,
        expanded: None,
    };

    // The fusion's first output through `STORE`, the others through their own.
    let store = |o: usize, index: &str, value: &str, mask: &str| match o {
        0 => format!("STORE(out, {index}, {value}, {mask})"),
        o => format!("STORE{o}(out{o}, {index}, {value}, {mask})"),
    };

    let stores = product.stores(body, by_value, [rows, cols], &store);
    let extras = body.outputs().len() - 1;
    let outs: Vec<String> = (1..=extras).map(|o| format!("out{o}")).collect();
    let extra = (extras > 0).then(|| outs.join(",\n    "));
    let kernel_params = params(by_value, extra.as_deref(), 1 + extras);
    let blocks_n = cols.div_ceil(block_n);

    // `n` is rebound to the block's columns, as the epilogue reads them.
    let source = formatdoc!(
        "
        @triton.jit
        def NAME(
        {kernel_params}):
            block = tl.program_id(0)
            l = 0
            m = ((block // {blocks_n}) * {block_m} + tl.arange(0, {block_m})).to(tl.int64)[:, None]
            n = ((block % {blocks_n}) * {block_n} + tl.arange(0, {block_n})).to(tl.int64)[None, :]
            mask = (m < {rows}) & (n < {cols})
            value = tl.zeros([{block_m}, {block_n}], {acc})
            for c in range({chunks}):
                value += {element}
        {stores}"
    );

    let (name, source) = named("fusion", source);

    Ok(Reduction {
        name,
        source,
        lanes: 1,
        splits: 1,
    })
}

/// 2-D tile a reduction or scan program works on: outputs along one axis, reduced lanes along the other.
pub(crate) struct Tile {
    pub(crate) lanes: usize,
    /// Outputs index rows and lanes index columns (the reduced axis is innermost in memory).
    pub(crate) rows: bool,
}

impl Tile {
    /// Tile for `count` reduced elements; lanes are the next power of two capped per orientation.
    pub(crate) fn new(
        shape: &[usize],
        reduced: impl Fn(usize) -> bool,
        count: usize,
        split: bool,
    ) -> Self {
        // Lanes go along the minor axis when the innermost non-unit dim is reduced, for coalesced loads.
        let rows = shape.iter().rposition(|&n| n != 1).is_none_or(reduced);

        let most = match (rows, split) {
            (true, false) => ROW_LANES,
            (true, true) => SPLIT_ROW_LANES,
            (false, _) => COLUMN_LANES,
        };

        Tile {
            lanes: count.next_power_of_two().min(most),
            rows,
        }
    }

    /// Triton expression for the number of outputs per program.
    pub(crate) fn outputs(&self) -> String {
        format!("BLOCK_SIZE // {}", self.lanes)
    }

    /// Triton shape of the tile.
    pub(crate) fn shape(&self) -> String {
        match self.rows {
            true => format!("[{}, {}]", self.outputs(), self.lanes),
            false => format!("[{}, {}]", self.lanes, self.outputs()),
        }
    }

    /// Tile axis the lanes run along.
    pub(crate) fn axis(&self) -> usize {
        if self.rows { 1 } else { 0 }
    }

    /// Broadcasts an outputs vector and a lanes vector to the tile and combines them with `op`.
    pub(crate) fn join(&self, outer: &str, inner: &str, op: &str) -> String {
        match self.rows {
            true => format!("{outer}[:, None] {op} {inner}[None, :]"),
            false => format!("{inner}[:, None] {op} {outer}[None, :]"),
        }
    }
}

/// Combine expression of `a` and `b` for a sum or a max; bool max is `or`, float max propagates NaN.
pub(crate) fn combine(sum: bool, dtype: DType) -> &'static str {
    match (sum, dtype) {
        (true, _) => "a + b",
        (false, DType::Bool) => "a | b",
        (false, d) if d.is_float() => "tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)",
        (false, _) => "tl.maximum(a, b)",
    }
}

/// Expression reducing `x` along `axis` for a sum or a max accumulating in `dtype`: `tl.sum` (in
/// `dtype`) or `tl.max`, or `tl.reduce` with `combine` where those differ from the reduction (a float
/// max propagates NaN, a bool max is `or`).
pub(crate) fn reduce_along(x: &str, axis: usize, sum: bool, dtype: DType, combine: &str) -> String {
    let t = triton_type(dtype).expect("a Triton dtype");

    match (sum, dtype) {
        (true, d) if d != DType::Bool => format!("tl.sum({x}, {axis}, dtype={t})"),
        (false, d) if !d.is_float() && d != DType::Bool => format!("tl.max({x}, {axis})"),
        _ => format!("tl.reduce({x}, {axis}, {combine})"),
    }
}

/// Identity of max for `dtype`: `-inf` for floats, the minimum for signed ints, 0 otherwise.
pub(crate) fn lowest(dtype: DType) -> String {
    match dtype {
        d if d.is_float() => "float(\"-inf\")".into(),
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
            format!("-{}", 1u64 << (dtype.bits() - 1))
        }
        _ => "0".into(),
    }
}
