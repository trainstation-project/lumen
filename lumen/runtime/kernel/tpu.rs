//! Launching a TPU kernel: each lowered kernel chained with the others of its batch into one StableHLO program over
//! the device memory region, compiled once per launch sequence and run as a single executable.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use super::Launch;
use crate::codegen::devices::tpu::GENERATED;
use crate::codegen::devices::tpu::Tpu;
use crate::codegen::devices::tpu::lowering::lowering;
use crate::device::tpu::{error, ffi};
use crate::runtime::stream::tpu::BATCHES;

/// One TPU launch: the device it runs on, the kernel's lowering module (or generated program) and spec, its
/// buffers, extra scalars and host data.
pub(crate) struct TpuLaunch<'a> {
    /// The TPU it runs on.
    pub(crate) device: usize,
    /// Python module whose `program(spec)` lowers the kernel, or `GENERATED` for a generated program.
    pub(crate) module: &'static str,
    /// Name shown in profiles.
    pub(crate) kernel: &'a str,
    /// JSON object fields describing the kernel (without braces), to which the device fields are added; a
    /// generated program's source.
    pub(crate) spec: String,
    /// Buffers the kernel reads and writes, passed as their row offsets.
    pub(crate) rows: &'a [*const u8],
    /// Extra `i32` scalars after the row offsets.
    pub(crate) scalars: &'a [i32],
    /// Host bytes passed as whole extra rows.
    pub(crate) host: &'a [u8],
    /// Runs on the SparseCore when set.
    pub(crate) sparse: Option<SparseCore>,
    /// Its Mosaic and full spec, when the caller lowered it already (a step's kernel, lowered once per device);
    /// `spec` is then unused.
    pub(crate) lowered: Option<(Arc<str>, Arc<str>)>,
    /// The type of the VMEM window the launch before it hands it, with two DMA semaphores, if any.
    pub(crate) carry_in: Option<crate::graph::TensorType>,
    /// The type of the VMEM window it hands the launch after it, with two DMA semaphores, if any.
    pub(crate) carry_out: Option<crate::graph::TensorType>,
}

/// A TPU lowers each kernel to Mosaic once and batches it into the program it runs on flush.
impl Launch for Tpu {
    type Args<'a> = TpuLaunch<'a>;

    /// Lowers `launch` (unless its caller did) and adds it to the open batch on its device, or runs it now. A launch
    /// with host data runs on its own after flushing the batch.
    fn launch(launch: TpuLaunch<'_>) -> Result<(), String> {
        let index = launch.device;
        let scalars = launch.rows.len() + launch.scalars.len();
        let host =
            (!launch.host.is_empty()).then_some(launch.host.len() / crate::allocator::tpu::ROW);

        let (mosaic, spec) = match launch.lowered {
            Some(lowered) => lowered,
            None => lowering(index, launch.module, &launch.spec, scalars, host, "")
                .map_err(|e| format!("{}: {e}", launch.kernel))?,
        };

        let lowered = Lowered {
            mosaic,
            module: launch.module,
            spec,
            scalars: [
                crate::allocator::tpu::rows_of(index, launch.rows)?.as_slice(),
                launch.scalars,
            ]
            .concat(),
            sparse: launch.sparse.map(Box::new),
            carry: (launch.carry_in, launch.carry_out),
        };

        let (kernel, host) = (launch.kernel, launch.host);
        crate::profiler::tpu::launched(index, kernel);

        crate::profiler::launched::templated(kernel, || {
            // A generated program's script is its source, run on this device's memory.
            let template = match lowered.module {
                GENERATED => {
                    let rows = crate::allocator::tpu::rows(index).unwrap_or_default();
                    let host =
                        (!host.is_empty()).then_some(host.len() / crate::allocator::tpu::ROW);
                    let host = host.map_or("None".to_string(), |h| h.to_string());
                    let scalars = lowered.scalars.len();

                    let device = format!(
                        "{{\"scalars\": {scalars}, \"host_rows\": {host}, \"rows\": {rows}}}"
                    );

                    let script = format!("{}\nmosaic = program({device})\n", lowered.spec);
                    (GENERATED.to_owned(), script)
                }
                _ => (lowered.module.to_owned(), lowered.spec.to_string()),
            };

            (Some(lowered.mosaic.to_string()), Some(template))
        });

        let batched = BATCHES.with(|b| match b.borrow_mut().last_mut() {
            Some((i, launches)) if *i == index => match host.is_empty() {
                true => {
                    launches.push(lowered);
                    Ok(None)
                }
                false => Ok(Some((std::mem::take(launches), lowered))),
            },
            _ => Err(Box::new(lowered)),
        });

        match batched {
            Ok(None) => Ok(()),
            Ok(Some((before, lowered))) => {
                run(index, &before, &[])?;
                run(index, std::slice::from_ref(&lowered), host)
            }
            Err(lowered) => run(index, std::slice::from_ref(&*lowered), host),
        }
    }
}

/// Scoped VMEM bytes granted to each TensorCore kernel.
const VMEM_LIMIT: usize = 100 << 20;

/// SparseCore mesh: cores by subcores.
pub(crate) const SPARSE_CORE_MESH: [usize; 2] = [2, 16];

/// Where a SparseCore kernel's indices come from.
#[derive(Clone, Debug)]
pub(crate) enum Values {
    /// Read from device memory at the row in scalar `scalar`, a tensor of `shape` stored TPU-tiled.
    Rows { scalar: usize, shape: Vec<usize> },
    /// Computed: flat positions over `dims` with the given `strides`.
    Iota {
        dims: Vec<usize>,
        strides: Vec<usize>,
    },
}

/// One index operand of a SparseCore kernel.
#[derive(Clone, Debug)]
pub(crate) struct Indices {
    pub(crate) values: Values,
    /// Scalar holding the base row the indices are offset from.
    pub(crate) base: usize,
}

/// A launch that runs on the SparseCore.
#[derive(Clone, Debug)]
pub(crate) struct SparseCore {
    /// Words per row of the view the kernel indexes (a multiple of 128).
    pub(crate) width: usize,
    /// Indices per operand, padded by repeating the last.
    pub(crate) count: usize,
    /// Index operands, in order.
    pub(crate) indices: Vec<Indices>,
    /// Whether the kernel's scalars are passed as an operand too.
    pub(crate) scalars: bool,
}

/// A StableHLO function body under construction.
struct Hlo {
    body: String,
    /// Counter for fresh value names.
    names: usize,
}

impl Hlo {
    /// Emits `text` producing type `ty`; returns its name.
    fn op(&mut self, text: &str, ty: &str) -> String {
        self.names += 1;
        let name = format!("%h{}", self.names);
        self.body += &format!("    {name} = {text} -> {ty}\n");
        name
    }

    /// Emits `rhs` as a new value; returns its name.
    fn assign(&mut self, rhs: &str) -> String {
        self.names += 1;
        let name = format!("%h{}", self.names);
        self.body += &format!("    {name} = {rhs}\n");
        name
    }

    /// An `i64` constant of type `ty`.
    fn constant(&mut self, value: i64, ty: &str) -> String {
        self.assign(&format!("stablehlo.constant dense<{value}> : {ty}"))
    }

    /// Reshape of `x` from type `from` to `to`.
    fn reshape(&mut self, x: &str, from: &str, to: &str) -> String {
        self.op(&format!("\"stablehlo.reshape\"({x}) : ({from})"), to)
    }

    /// Transpose of `x` by `permutation` (comma-separated).
    fn transpose(&mut self, x: &str, from: &str, to: &str, permutation: &str) -> String {
        self.op(
            &format!("\"stablehlo.transpose\"({x}) {{permutation = array<i64: {permutation}>}} : ({from})"),
            to,
        )
    }

    /// Elementwise `op` of `a` and `b`, both of type `ty`.
    fn binary(&mut self, op: &str, a: &str, b: &str, ty: &str) -> String {
        self.op(&format!("\"stablehlo.{op}\"({a}, {b}) : ({ty}, {ty})"), ty)
    }

    /// Scalar `i32` broadcast to `n` elements.
    fn splat(&mut self, scalar: &str, n: usize) -> String {
        self.op(
            &format!("\"stablehlo.broadcast_in_dim\"({scalar}) {{broadcast_dimensions = array<i64>}} : (tensor<i32>)"),
            &format!("tensor<{n}xi32>"),
        )
    }

    /// Scalar `j` of the `count` launch scalars.
    fn scalar(&mut self, scalars: &str, count: usize, j: usize) -> String {
        let one = self.op(
            &format!(
                "\"stablehlo.slice\"({scalars}) {{start_indices = array<i64: {j}>, limit_indices = array<i64: {}>, \
                 strides = array<i64: 1>}} : (tensor<{count}xi32>)",
                j + 1
            ),
            "tensor<1xi32>",
        );

        self.reshape(&one, "tensor<1xi32>", "tensor<i32>")
    }
}

/// Emits the row offsets (in rows of the SparseCore view) one index operand of `sparse` reads, padded
/// to `sparse.count`.
fn indices(
    h: &mut Hlo,
    memory: &str,
    rows: usize,
    scalar: &dyn Fn(&mut Hlo, usize) -> String,
    sparse: &SparseCore,
    of: &Indices,
) -> String {
    let column = sparse.width / 128;

    let (values, n) = match &of.values {
        Values::Rows { scalar: j, shape } => {
            let r = shape.len();
            let n: usize = shape.iter().product();

            // Rank > 1 index tensors are stored in (8, 128) tiles padded to whole tiles.
            let (lead, m, s) = match r {
                1 => (1, 1, shape[0]),
                _ => (shape[..r - 2].iter().product(), shape[r - 2], shape[r - 1]),
            };

            let (mp, sp) = match r {
                1 => (1, s),
                _ => (m.div_ceil(8) * 8, s.div_ceil(128) * 128),
            };

            let total = lead * mp * sp;
            let flat_t = format!("tensor<{}xui32>", rows * 128);
            let flat = h.reshape(memory, &format!("tensor<{rows}x1x128xui32>"), &flat_t);
            let row = scalar(h, *j);
            let words = h.constant(128, "tensor<i32>");
            let start = h.binary("multiply", &row, &words, "tensor<i32>");
            let total_t = format!("tensor<{total}xui32>");

            let mut x = h.op(
                &format!("\"stablehlo.dynamic_slice\"({flat}, {start}) {{slice_sizes = array<i64: {total}>}} : ({flat_t}, tensor<i32>)"),
                &total_t,
            );

            let mut x_t = total_t;

            if r > 1 {
                // Untile: (tile row, tile col, 8, 128) -> (rows, cols), then drop the padding.
                let tiles = format!("tensor<{lead}x{}x{}x8x128xui32>", mp / 8, sp / 128);
                x = h.reshape(&x, &x_t, &tiles);
                let rows_t = format!("tensor<{lead}x{}x8x{}x128xui32>", mp / 8, sp / 128);
                x = h.transpose(&x, &tiles, &rows_t, "0, 1, 3, 2, 4");
                let padded = format!("tensor<{lead}x{mp}x{sp}xui32>");
                x = h.reshape(&x, &rows_t, &padded);
                let kept = format!("tensor<{lead}x{m}x{s}xui32>");

                x = h.op(
                    &format!(
                        "\"stablehlo.slice\"({x}) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {lead}, {m}, {s}>, \
                         strides = array<i64: 1, 1, 1>}} : ({padded})"
                    ),
                    &kept,
                );

                x_t = kept;
            } else if total != n {
                x = h.op(
                    &format!("\"stablehlo.slice\"({x}) {{start_indices = array<i64: 0>, limit_indices = array<i64: {n}>, strides = array<i64: 1>}} : ({x_t})"),
                    &format!("tensor<{n}xui32>"),
                );

                x_t = format!("tensor<{n}xui32>");
            }

            let flat_n = format!("tensor<{n}xui32>");

            if x_t != flat_n {
                x = h.reshape(&x, &x_t, &flat_n);
            }

            (
                h.op(
                    &format!("\"stablehlo.bitcast_convert\"({x}) : ({flat_n})"),
                    &format!("tensor<{n}xi32>"),
                ),
                n,
            )
        }
        Values::Iota { dims, strides } => {
            let n: usize = dims.iter().product();
            let ty = format!("tensor<{n}xi32>");

            let i = h.assign(&format!(
                "\"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> {ty}"
            ));

            let mut sum: Option<String> = None;
            let mut inner = 1;

            // Flat position: the coordinate of each dim (div/mod of the iota) times its stride.
            for (&d, &stride) in dims.iter().zip(strides).rev() {
                let mut term = i.clone();

                if inner != 1 {
                    let c = h.constant(inner as i64, &ty);
                    term = h.binary("divide", &term, &c, &ty);
                }

                if inner * d != n {
                    let c = h.constant(d as i64, &ty);
                    term = h.binary("remainder", &term, &c, &ty);
                }

                if stride != 1 {
                    let c = h.constant(stride as i64, &ty);
                    term = h.binary("multiply", &term, &c, &ty);
                }

                sum = Some(match sum {
                    Some(s) => h.binary("add", &s, &term, &ty),
                    None => term,
                });

                inner *= d;
            }

            (sum.expect("an index of a dimension"), n)
        }
    };

    let ty = format!("tensor<{n}xi32>");
    let row = scalar(h, of.base);
    // Offset by the base row, converted to rows of the view.
    let c = h.constant(column as i64, "tensor<i32>");
    let base = h.binary("divide", &row, &c, "tensor<i32>");
    let base = h.splat(&base, n);
    let mut out = h.binary("add", &values, &base, &ty);

    if sparse.count > n {
        let last = h.op(
            &format!("\"stablehlo.slice\"({out}) {{start_indices = array<i64: {}>, limit_indices = array<i64: {n}>, strides = array<i64: 1>}} : ({ty})", n - 1),
            "tensor<1xi32>",
        );

        let pad = h.op(
            &format!("\"stablehlo.broadcast_in_dim\"({last}) {{broadcast_dimensions = array<i64: 0>}} : (tensor<1xi32>)"),
            &format!("tensor<{}xi32>", sparse.count - n),
        );

        out = h.op(
            &format!(
                "\"stablehlo.concatenate\"({out}, {pad}) {{dimension = 0 : i64}} : ({ty}, tensor<{}xi32>)",
                sparse.count - n
            ),
            &format!("tensor<{}xi32>", sparse.count),
        );
    }

    out
}

/// Emits a SparseCore custom call on `memory` viewed as `[x, width]` rows, with its index operands;
/// returns the updated memory region.
fn sparse_core_call(
    h: &mut Hlo,
    memory: &str,
    rows: usize,
    (scalars, count): (&str, usize),
    sparse: &SparseCore,
    (name, mosaic): (&str, &str),
) -> String {
    let column = sparse.width / 128;
    let x = rows * 128 / sparse.width;
    let scalar = |h: &mut Hlo, j: usize| h.scalar(scalars, count, j);

    let offsets: Vec<String> = sparse
        .indices
        .iter()
        .map(|of| indices(h, memory, rows, &scalar, sparse, of))
        .collect();

    let region = format!("tensor<{rows}x1x128xui32>");
    let tiles = format!("tensor<{}x{column}x8x128xui32>", x / 8);
    let rows_t = format!("tensor<{}x8x{column}x128xui32>", x / 8);
    let view_t = format!("tensor<{x}x{}xui32>", sparse.width);
    // The memory region holds (8, 128) word tiles; view it as plain rows of `width` words and back.
    let t = h.reshape(memory, &region, &tiles);
    let t = h.transpose(&t, &tiles, &rows_t, "0, 2, 1, 3");
    let view = h.reshape(&t, &rows_t, &view_t);
    let offsets_t = format!("tensor<{}xi32>", sparse.count);
    let scalars_t = format!("tensor<{count}xi32>");
    let passed = sparse.scalars.then_some(scalars);

    let operand_types: Vec<String> = std::iter::once(view_t.clone())
        .chain(offsets.iter().map(|_| offsets_t.clone()))
        .chain(passed.map(|_| scalars_t.clone()))
        .collect();

    let layouts: Vec<&str> = std::iter::once("dense<[1, 0]> : tensor<2xindex>")
        .chain(
            operand_types[1..]
                .iter()
                .map(|_| "dense<0> : tensor<1xindex>"),
        )
        .collect();

    let operands: Vec<String> = std::iter::once(view)
        .chain(offsets)
        .chain(passed.map(str::to_owned))
        .collect();

    let called = h.op(
        &format!(
            "stablehlo.custom_call @tpu_custom_call({}) {{backend_config = \"{{\\22custom_call_config\\22: \
             {{\\22body\\22: \\22{}\\22, \\22serialization_format\\22: 1, \\22needs_layout_passes\\22: true}}, \
             \\22sparse_core_config\\22: {{\\22tiling\\22: \\22TILING_COMPACT\\22}}, \
             \\22device_type\\22: \\22DEVICE_TYPE_SPARSECORE\\22}}\", kernel_name = \"{name}\", \
             operand_layouts = [{}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], \
             operand_index = 0, operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]}} : ({})",
            operands.join(", "),
            base64(mosaic.as_bytes()),
            layouts.join(", "),
            operand_types.join(", "),
        ),
        &view_t,
    );

    let t = h.reshape(&called, &view_t, &rows_t);
    let t = h.transpose(&t, &rows_t, &tiles, "0, 2, 1, 3");
    h.reshape(&t, &tiles, &region)
}

/// A kernel chained into a program: its module, Mosaic, scalar count, SparseCore config, and the VMEM windows it is
/// handed and hands on (each with two DMA semaphores).
struct Chained<'a> {
    name: &'a str,
    mosaic: &'a str,
    scalars: usize,
    sparse: Option<&'a SparseCore>,
    carry: (
        Option<&'a crate::graph::TensorType>,
        Option<&'a crate::graph::TensorType>,
    ),
}

/// The StableHLO tensor type of `t`.
fn tensor_type(t: &crate::graph::TensorType) -> String {
    let element = match t.dtype {
        crate::DType::BF16 => "bf16",
        crate::DType::F16 => "f16",
        crate::DType::F32 => "f32",
        crate::DType::I32 => "i32",
        crate::DType::U32 => "ui32",
        d => unreachable!("a carried window of {d}"),
    };

    let dims: String = t.shape.iter().map(|d| format!("{d}x")).collect();
    format!("tensor<{dims}{element}>")
}

/// The row-major layout attribute of a rank-`rank` operand or result.
fn layout(rank: usize) -> String {
    let dims: Vec<String> = (0..rank).rev().map(|d| d.to_string()).collect();
    format!("dense<[{}]> : tensor<{rank}xindex>", dims.join(", "))
}

/// StableHLO module chaining `kernels` on the memory region of `rows` rows: each reads its slice of the scalars, the
/// optional `host` rows, and updates memory in place. A kernel handing a window on returns it and its semaphores with
/// the memory (colored VMEM and semaphore memory, as Pallas's async kernels do), and the next kernel reads them after
/// the memory.
fn program(kernels: &[Chained], host: Option<usize>, rows: usize) -> String {
    let rows_of = |n| format!("tensor<{n}x1x128xui32>");
    let total: usize = kernels.iter().map(|k| k.scalars).sum();
    let mut types = vec![format!("tensor<{total}xi32>")];
    types.extend(host.map(rows_of));
    types.push(rows_of(rows));
    let memory = types.len() - 1;

    let params: Vec<String> = types
        .iter()
        .enumerate()
        .map(|(i, t)| match i == memory {
            true => format!("%arg{i}: {t} {{tf.aliasing_output = 0 : i32}}"),
            false => format!("%arg{i}: {t}"),
        })
        .collect();

    let layouts: Vec<String> = (0..types.len())
        .map(|i| match i {
            0 => "dense<0> : tensor<1xindex>".to_string(),
            _ => layout(3),
        })
        .collect();

    let result = rows_of(rows);
    let mut body = String::new();
    let (mut start, mut value) = (0, format!("%arg{memory}"));

    let mut hlo = Hlo {
        body: String::new(),
        names: 0,
    };

    // The window (and its semaphores) the last kernel handed on, for the next.
    let mut handed: Option<(String, String)> = None;
    let semaphores = "tensor<2xi32>";

    for (k, c) in kernels.iter().enumerate() {
        let (name, mosaic, count, sparse) = (c.name, c.mosaic, c.scalars, c.sparse);
        let mut scalars = types[0].clone();
        let mut operands = vec!["%arg0".to_string()];

        if count != total {
            scalars = format!("tensor<{count}xi32>");
            operands[0] = format!("%s{k}");

            body += &format!(
                "    %s{k} = \"stablehlo.slice\"(%arg0) {{start_indices = array<i64: {start}>, \
                 limit_indices = array<i64: {}>, strides = array<i64: 1>}} : ({}) -> {scalars}\n",
                start + count,
                types[0],
            );
        }

        start += count;

        if let Some(sparse) = sparse {
            hlo.body = std::mem::take(&mut body);

            value = sparse_core_call(
                &mut hlo,
                &value,
                rows,
                (&operands[0], count),
                sparse,
                (name, mosaic),
            );

            body = std::mem::take(&mut hlo.body);
            continue;
        }

        let mut operand_types = vec![scalars];
        let mut operand_layouts = vec![layouts[0].clone()];

        if host.is_some() {
            operands.push("%arg1".into());
            operand_types.push(types[1].clone());
            operand_layouts.push(layouts[1].clone());
        }

        let memory_at = operands.len();
        operands.push(value);
        operand_types.push(result.clone());
        operand_layouts.push(layout(3));

        // The window handed in follows the memory.
        if let Some(window) = c.carry.0 {
            let (buffer, sems) = handed
                .take()
                .expect("a window handed on by the kernel before");
            operands.extend([buffer, sems]);
            operand_types.extend([tensor_type(window), semaphores.to_string()]);
            operand_layouts.extend([layout(window.shape.len()), layout(1)]);
        }

        let (results, result_layouts, aliased, colors) = match c.carry.1 {
            Some(window) => {
                handed = Some((format!("%m{k}#1"), format!("%m{k}#2")));
                value = format!("%m{k}#0");

                (
                    format!("({result}, {}, {semaphores})", tensor_type(window)),
                    [layout(3), layout(window.shape.len()), layout(1)].join(", "),
                    "[0]",
                    ", \\22output_memory_space_colors\\22: [{\\22color\\22:1,\\22shape_index\\22:[1]},\
                     {\\22color\\22:2,\\22shape_index\\22:[2]}]",
                )
            }
            None => {
                value = format!("%m{k}");
                (result.clone(), layout(3), "[]", "")
            }
        };

        let defined = match c.carry.1 {
            Some(_) => format!("%m{k}:3"),
            None => format!("%m{k}"),
        };

        body += &format!(
            "    {defined} = stablehlo.custom_call @tpu_custom_call({}) {{backend_config = \
             \"{{\\22custom_call_config\\22: {{\\22body\\22: \\22{}\\22, \\22serialization_format\\22: 1, \
             \\22needs_layout_passes\\22: true{colors}}}, \\22scoped_memory_configs\\22: [{{\\22memory_space\\22: 1, \
             \\22offset\\22: 0, \\22size\\22: {VMEM_LIMIT}}}]}}\", kernel_name = \"{name}\", operand_layouts = [{}], \
             output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = {aliased}, \
             operand_index = {memory_at}, operand_tuple_indices = []>], result_layouts = [{result_layouts}]}} : \
             ({}) -> {results}\n",
            operands.join(", "),
            base64(mosaic.as_bytes()),
            operand_layouts.join(", "),
            operand_types.join(", "),
        );
    }

    assert!(
        handed.is_none(),
        "every window handed on is read by the next kernel"
    );

    format!(
        "module @lumen attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n  \
         func.func public @main({}) -> {result} {{\n{body}    return {value} : {result}\n  }}\n}}\n",
        params.join(", "),
    )
}

/// Standard base64 with padding.
fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);

    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));

        for i in 0..4 {
            match i <= chunk.len() {
                true => out.push(DIGITS[(n >> (18 - 6 * i) & 63) as usize] as char),
                false => out.push('='),
            }
        }
    }

    out
}

/// A compiled TPU executable handle.
#[derive(Clone, Copy)]
struct Executable(*mut c_void);

// SAFETY: the handle is only used under the TPU runtime's own locking.
unsafe impl Send for Executable {}

/// A kernel lowered and ready to chain into a program.
pub(crate) struct Lowered {
    pub(crate) module: &'static str,
    /// The kernel's full JSON spec, or a generated program's source.
    pub(crate) spec: Arc<str>,
    /// Mosaic source of the kernel.
    pub(crate) mosaic: Arc<str>,
    /// Row offsets of its buffers, then its scalars.
    pub(crate) scalars: Vec<i32>,
    /// Set when the kernel runs on the SparseCore.
    pub(crate) sparse: Option<Box<SparseCore>>,
    /// The window it is handed and the window it hands on (`TpuLaunch::carry_in`, `carry_out`).
    pub(crate) carry: (
        Option<crate::graph::TensorType>,
        Option<crate::graph::TensorType>,
    ),
}

/// The executable running `launches` on device `index`, compiled once per launch sequence.
fn compiled(
    index: usize,
    launches: &[Lowered],
    host: Option<usize>,
    rows: usize,
) -> Result<Executable, String> {
    static CACHE: OnceLock<Mutex<HashMap<String, Executable>>> = OnceLock::new();
    let mut key = format!("{index} {host:?} {rows}");

    // Lowering is cached per kernel, so one Mosaic is one allocation: its address names it.
    for l in launches {
        key += &format!(
            "\n{} {:p} {} {:?} {:?}",
            l.module,
            Arc::as_ptr(&l.mosaic),
            l.scalars.len(),
            l.sparse,
            l.carry
        );
    }

    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    if let Some(&executable) = cache.get(&key) {
        return Ok(executable);
    }

    let kernels: Vec<Chained> = launches
        .iter()
        .map(|l| Chained {
            name: l.module,
            mosaic: &l.mosaic,
            scalars: l.scalars.len(),
            sparse: l.sparse.as_deref(),
            carry: (l.carry.0.as_ref(), l.carry.1.as_ref()),
        })
        .collect();

    let code = program(&kernels, host, rows);

    let executable =
        unsafe { ffi::lumen_tpu_compile(code.as_ptr().cast(), code.len(), index as i32) };

    if executable.is_null() {
        return Err(error());
    }

    cache.insert(key, Executable(executable));
    Ok(Executable(executable))
}

/// Runs `launches` as one executable on device `index`, with `host` bytes as extra rows.
pub(crate) fn run(index: usize, launches: &[Lowered], host: &[u8]) -> Result<(), String> {
    if launches.is_empty() {
        return Ok(());
    }

    let what = || {
        let modules: Vec<&str> = launches.iter().map(|l| l.module).collect();
        modules.join(", ")
    };

    let rows = crate::allocator::tpu::rows(index)?;
    let host_rows = (!host.is_empty()).then_some(host.len() / crate::allocator::tpu::ROW);

    let executable =
        compiled(index, launches, host_rows, rows).map_err(|e| format!("{}: {e}", what()))?;

    let scalars: Vec<i32> = launches
        .iter()
        .flat_map(|l| l.scalars.iter().copied())
        .collect();

    crate::profiler::tpu::ran(index, launches.len());

    let allocator = crate::allocator::tpu::allocated(index)?;
    let mut buffer = allocator.lock();
    let mut region = buffer.as_ptr();

    let failed = unsafe {
        ffi::lumen_tpu_run(
            executable.0,
            index as i32,
            scalars.as_ptr(),
            scalars.len(),
            host.as_ptr().cast(),
            host.len(),
            &mut region,
        )
    };

    // The run donates the buffer and hands back its output as the new region.
    *buffer = NonNull::new(region).expect("a run's result is the region");

    match failed {
        0 => Ok(()),
        _ => Err(format!("{}: {}", what(), error())),
    }
}
