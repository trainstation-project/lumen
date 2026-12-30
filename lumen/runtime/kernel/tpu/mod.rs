//! Launching a TPU kernel: each lowered kernel chained with the others of its batch into one StableHLO program over
//! the device memory region, compiled once per launch sequence and run as a single executable.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

use super::Launch;
use crate::allocator::tpu::buffer::Buffer;
use crate::codegen::devices::tpu::GENERATED;
use crate::codegen::devices::tpu::Tpu;
use crate::codegen::devices::tpu::lowering::{device, lowering};
use crate::device::tpu::error;
use crate::device::tpu::layout::{lanes, row};
use crate::runtime::stream::tpu::BATCHES;

unsafe extern "C" {
    fn lumen_tpu_compile(code: *const std::ffi::c_char, size: usize, index: i32) -> *mut c_void;

    fn lumen_tpu_run(
        executable: *mut c_void,
        index: i32,
        scalars: *const i32,
        count: usize,
        host: *const c_void,
        nbytes: usize,
        lanes: usize,
        buffers: *mut *mut c_void,
        num_buffers: usize,
        num_written: usize,
    ) -> i32;
}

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
    /// Operands the kernel reads and writes, passed as their buffers and their rows in them.
    pub(crate) operands: &'a [Operand],
    /// Which of `operands` it writes (their positions there); their buffers alone are its results.
    pub(crate) written: &'a [usize],
    /// Extra `i32` scalars after the row offsets.
    pub(crate) scalars: &'a [i32],
    /// An operand whose row the kernel reads as its last scalar (the next kernel's operand it prefetches), if any.
    pub(crate) prefetch: Option<Operand>,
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

/// A launch operand: a buffer and the byte offset in it it starts at; `None` for an empty one, which has no buffer.
pub(crate) type Operand = Option<(Arc<Buffer>, usize)>;

/// TPU tensor `t`'s operand, `bytes` past its start: its storage's buffer, at its offset there.
pub(crate) fn operand(t: &crate::Tensor, bytes: usize) -> Operand {
    if t.numel() == 0 {
        return None;
    }

    let buffer = t
        .storage()
        .buffer()
        .expect("a TPU tensor's storage has a buffer");
    Some((
        Arc::clone(buffer),
        t.storage_offset() * t.dtype().size_of() + bytes,
    ))
}

/// Whether `a` and `b` are one operand: the same buffer at the same offset.
pub(crate) fn same(a: &Operand, b: &Operand) -> bool {
    match (a, b) {
        (Some((a, i)), Some((b, j))) => Arc::ptr_eq(a, b) && i == j,
        _ => false,
    }
}

/// A launch's operands as its kernel takes them: their distinct buffers and, for each operand, its buffer's index
/// there and its row in that buffer.
#[derive(Default)]
pub(crate) struct Located {
    pub(crate) buffers: Vec<Arc<Buffer>>,
    pub(crate) at: Vec<usize>,
    pub(crate) rows: Vec<i32>,
}

impl Located {
    /// The buffers (their positions in `buffers`) holding the operands at `written`, in order, once each.
    pub(crate) fn writes(&self, written: &[usize]) -> Vec<usize> {
        let mut writes: Vec<usize> = written.iter().map(|&p| self.at[p]).collect();
        writes.sort_unstable();
        writes.dedup();
        writes
    }
}

/// Locates `operands`, each of which must start a row of its buffer.
pub(crate) fn locate(operands: &[Operand]) -> Result<Located, String> {
    let mut located = Located::default();

    for operand in operands {
        // An empty operand has no buffer: it reads nothing, so it is placed at the start of one the kernel has.
        let Some((buffer, offset)) = operand else {
            located.at.push(0);
            located.rows.push(0);
            continue;
        };

        let row = row();

        if !offset.is_multiple_of(row) {
            return Err(format!(
                "TPU programs read and write whole rows of {row} bytes: offset {offset} of a buffer is not one"
            ));
        }

        let at = match located.buffers.iter().position(|b| Arc::ptr_eq(b, buffer)) {
            Some(at) => at,
            None => {
                located.buffers.push(Arc::clone(buffer));
                located.buffers.len() - 1
            }
        };

        located.at.push(at);
        located.rows.push((offset / row) as i32);
    }

    if located.buffers.is_empty() && !operands.is_empty() {
        return Err("a TPU launch has only empty operands".into());
    }

    Ok(located)
}

/// A TPU lowers each kernel to Mosaic once and batches it into the program it runs on flush.
impl Launch for Tpu {
    type Args<'a> = TpuLaunch<'a>;

    /// Lowers `launch` (unless its caller did) and adds it to the open batch on its device, or runs it now. A launch
    /// with host data runs on its own after flushing the batch.
    fn launch(launch: TpuLaunch<'_>) -> Result<(), String> {
        let index = launch.device;
        let rows = launch.operands.len();
        let prefetch = launch.prefetch.is_some();
        let scalars = rows + launch.scalars.len() + usize::from(prefetch);
        let host = (!launch.host.is_empty()).then_some(launch.host.len() / row());

        let operands: Vec<Operand> = launch
            .operands
            .iter()
            .cloned()
            .chain(launch.prefetch)
            .collect();
        let located = locate(&operands)?;
        let writes = located.writes(launch.written);
        let device = device(scalars, host, (&located, &writes), prefetch);

        let (mosaic, spec) = match launch.lowered {
            Some(lowered) => lowered,
            None => lowering(launch.module, &launch.spec, &device, "")
                .map_err(|e| format!("{}: {e}", launch.kernel))?,
        };

        let lowered = Lowered {
            mosaic,
            module: launch.module,
            spec,
            scalars: [&located.rows[..rows], launch.scalars, &located.rows[rows..]].concat(),
            sparse: launch.sparse.map(Box::new),
            carry: (launch.carry_in, launch.carry_out),
            buffers: located.buffers,
            at: located.at,
            writes,
        };

        let (kernel, host) = (launch.kernel, launch.host);
        crate::profiler::tpu::launched(index, kernel);

        crate::profiler::launched::templated(kernel, || {
            // A generated program's script is its source, run on this device's memory.
            let template = match lowered.module {
                GENERATED => {
                    let device = device.replace("null", "None");
                    let script = format!("{}\nmosaic = program({{{device}}})\n", lowered.spec);
                    (GENERATED.to_owned(), script)
                }
                _ => (lowered.module.to_owned(), lowered.spec.to_string()),
            };

            (Some(lowered.mosaic.to_string()), Some(template))
        });

        let batched = BATCHES.with(|b| match b.borrow_mut().last_mut() {
            Some(open) if open.index == index => match host.is_empty() {
                true => {
                    open.launches.push(lowered);
                    Ok(None)
                }
                false => {
                    open.split = true;
                    Ok(Some((std::mem::take(&mut open.launches), lowered)))
                }
            },
            _ => Err(Box::new(lowered)),
        });

        match batched {
            Ok(None) => Ok(()),
            Ok(Some((before, lowered))) => {
                run(index, &before, &[])?;
                run(index, std::slice::from_ref(&lowered), host).map(drop)
            }
            Err(lowered) => run(index, std::slice::from_ref(&*lowered), host).map(drop),
        }
    }
}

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
/// to `sparse.count`; read indices are in `buffer(scalar)`: the buffer value and rows the row in scalar `scalar` is of.
fn indices(
    h: &mut Hlo,
    buffer: &dyn Fn(usize) -> (String, usize),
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
            let (memory, rows) = buffer(*j);
            let flat_t = format!("tensor<{}xui32>", rows * 128);
            let flat = h.reshape(&memory, &format!("tensor<{rows}x1x128xui32>"), &flat_t);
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

/// Emits a SparseCore custom call of a kernel whose buffers' values and rows are `buffers`, its pointers (an index
/// operand's buffer, the table, then the output) at those buffers (`at`), with its index operands. The table and
/// output buffers are viewed as `[x, width]` rows, the table read and the output written in place; returns the
/// output buffer (its index in `buffers`) and its value after.
fn sparse_core_call(
    h: &mut Hlo,
    (buffers, at): (&[(String, usize)], &[usize]),
    (scalars, count): (&str, usize),
    sparse: &SparseCore,
    (name, mosaic): (&str, &str),
) -> (usize, String) {
    let column = sparse.width / 128;
    let scalar = |h: &mut Hlo, j: usize| h.scalar(scalars, count, j);
    let buffer = |j: usize| buffers[at[j]].clone();

    let offsets: Vec<String> = sparse
        .indices
        .iter()
        .map(|of| indices(h, &buffer, &scalar, sparse, of))
        .collect();

    // A buffer holds (8, 128) word tiles; view it as plain rows of `width` words, and back.
    let shapes = |rows: usize| {
        let x = rows * 128 / sparse.width;

        [
            format!("tensor<{rows}x1x128xui32>"),
            format!("tensor<{}x{column}x8x128xui32>", x / 8),
            format!("tensor<{}x8x{column}x128xui32>", x / 8),
            format!("tensor<{x}x{}xui32>", sparse.width),
        ]
    };

    let view = |h: &mut Hlo, (value, rows): &(String, usize)| {
        let [region, tiles, rows_t, view_t] = shapes(*rows);
        let t = h.reshape(value, &region, &tiles);
        let t = h.transpose(&t, &tiles, &rows_t, "0, 2, 1, 3");
        (h.reshape(&t, &rows_t, &view_t), view_t)
    };

    let (table, out) = (at[1], at[2]);
    let separate = table != out;
    let read = separate.then(|| view(h, &buffers[table]));
    let (written, written_t) = view(h, &buffers[out]);
    let offsets_t = format!("tensor<{}xi32>", sparse.count);
    let scalars_t = format!("tensor<{count}xi32>");
    let passed = sparse.scalars.then_some(scalars);

    // The table's view (when it isn't the output's), the index operands, the scalars if passed, then the output's.
    let operands: Vec<(String, String)> = read
        .into_iter()
        .chain(offsets.into_iter().map(|o| (o, offsets_t.clone())))
        .chain(passed.map(|p| (p.to_owned(), scalars_t.clone())))
        .chain([(written, written_t.clone())])
        .collect();

    let layouts: Vec<&str> = operands
        .iter()
        .map(|(_, t)| match t.matches('x').count() {
            2 => "dense<[1, 0]> : tensor<2xindex>",
            _ => "dense<0> : tensor<1xindex>",
        })
        .collect();

    let (values, types): (Vec<String>, Vec<String>) = operands.into_iter().unzip();

    let called = h.op(
        &format!(
            "stablehlo.custom_call @tpu_custom_call({}) {{backend_config = \"{{\\22custom_call_config\\22: \
             {{\\22body\\22: \\22{}\\22, \\22serialization_format\\22: 1, \\22needs_layout_passes\\22: true}}, \
             \\22sparse_core_config\\22: {{\\22tiling\\22: \\22TILING_COMPACT\\22}}, \
             \\22device_type\\22: \\22DEVICE_TYPE_SPARSECORE\\22}}\", kernel_name = \"{name}\", \
             operand_layouts = [{}], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], \
             operand_index = {}, operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]}} : ({})",
            values.join(", "),
            base64(mosaic.as_bytes()),
            layouts.join(", "),
            values.len() - 1,
            types.join(", "),
        ),
        &written_t,
    );

    let [region, tiles, rows_t, view_t] = shapes(buffers[out].1);
    let t = h.reshape(&called, &view_t, &rows_t);
    let t = h.transpose(&t, &rows_t, &tiles, "0, 2, 1, 3");
    (out, h.reshape(&t, &tiles, &region))
}

/// A kernel chained into a program: its module, Mosaic, scalar count, SparseCore config, and the VMEM windows it is
/// handed and hands on (each with two DMA semaphores).
struct Chained<'a> {
    name: &'a str,
    mosaic: &'a str,
    scalars: usize,
    /// The program's buffers it reads and writes, in its parameter order.
    buffers: &'a [usize],
    /// Those it writes (their positions in `buffers`), each a result.
    writes: &'a [usize],
    /// For each of its located pointers, the buffer (its index in `buffers`) it is in.
    at: &'a [usize],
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

/// StableHLO module chaining `kernels` on `buffers` (each of its rows): each reads its slice of the scalars, the
/// optional `host` rows, and updates its buffers in place. Every buffer is donated and returned. A kernel handing a
/// window on returns it and its semaphores after its buffers (colored VMEM and semaphore memory, as Pallas's async
/// kernels do), and the next kernel reads them after its buffers.
fn program(
    kernels: &[Chained],
    host: Option<usize>,
    (buffers, written): (&[usize], usize),
) -> String {
    let vmem = crate::device::tpu::chip::chip().scoped_vmem();
    let rows_of = |n: usize| format!("tensor<{n}x1x128xui32>");
    let total: usize = kernels.iter().map(|k| k.scalars).sum();
    let mut types = vec![format!("tensor<{total}xi32>")];
    types.extend(host.map(rows_of));
    let first = types.len();
    types.extend(buffers.iter().map(|&n| rows_of(n)));

    let params: Vec<String> = types
        .iter()
        .enumerate()
        .map(|(i, t)| match i.checked_sub(first) {
            Some(b) if b < written => format!("%arg{i}: {t} {{tf.aliasing_output = {b} : i32}}"),
            _ => format!("%arg{i}: {t}"),
        })
        .collect();

    let layouts: Vec<String> = (0..types.len())
        .map(|i| match i {
            0 => "dense<0> : tensor<1xindex>".to_string(),
            _ => layout(3),
        })
        .collect();

    let mut body = String::new();
    let mut start = 0;
    let mut values: Vec<String> = (0..buffers.len())
        .map(|b| format!("%arg{}", first + b))
        .collect();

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
            let mine: Vec<(String, usize)> = c
                .buffers
                .iter()
                .map(|&b| (values[b].clone(), buffers[b]))
                .collect();

            hlo.body = std::mem::take(&mut body);

            let (out, value) = sparse_core_call(
                &mut hlo,
                (&mine, c.at),
                (&operands[0], count),
                sparse,
                (name, mosaic),
            );

            values[c.buffers[out]] = value;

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

        for &b in c.buffers {
            operands.push(values[b].clone());
            operand_types.push(rows_of(buffers[b]));
            operand_layouts.push(layout(3));
        }

        // The window handed in follows the buffers.
        if let Some(window) = c.carry.0 {
            let (buffer, sems) = handed
                .take()
                .expect("a window handed on by the kernel before");
            operands.extend([buffer, sems]);
            operand_types.extend([tensor_type(window), semaphores.to_string()]);
            operand_layouts.extend([layout(window.shape.len()), layout(1)]);
        }

        // Its results are the buffers it writes, then any window it hands on.
        let n = c.writes.len();

        let mut results: Vec<String> = c
            .writes
            .iter()
            .map(|&w| rows_of(buffers[c.buffers[w]]))
            .collect();

        let mut result_layouts = vec![layout(3); n];
        let mut colors = String::new();

        if let Some(window) = c.carry.1 {
            results.extend([tensor_type(window), semaphores.to_string()]);
            result_layouts.extend([layout(window.shape.len()), layout(1)]);

            colors = format!(
                ", \\22output_memory_space_colors\\22: [{{\\22color\\22:1,\\22shape_index\\22:[{n}]}},\
                 {{\\22color\\22:2,\\22shape_index\\22:[{}]}}]",
                n + 1
            );
        }

        // One result is a plain value; several are a tuple whose first `n` are the buffers.
        let tuple = results.len() > 1;

        let aliases: Vec<String> = c
            .writes
            .iter()
            .enumerate()
            .map(|(j, &w)| {
                let at = if tuple { format!("[{j}]") } else { "[]".to_string() };

                format!(
                    "#stablehlo.output_operand_alias<output_tuple_indices = {at}, operand_index = {}, \
                     operand_tuple_indices = []>",
                    memory_at + w
                )
            })
            .collect();

        let defined = match tuple {
            true => format!("%m{k}:{}", results.len()),
            false => format!("%m{k}"),
        };

        for (j, &w) in c.writes.iter().enumerate() {
            values[c.buffers[w]] = match tuple {
                true => format!("%m{k}#{j}"),
                false => format!("%m{k}"),
            };
        }

        if c.carry.1.is_some() {
            handed = Some((format!("%m{k}#{n}"), format!("%m{k}#{}", n + 1)));
        }

        let results = match tuple {
            true => format!("({})", results.join(", ")),
            false => results.remove(0),
        };

        body += &format!(
            "    {defined} = stablehlo.custom_call @tpu_custom_call({}) {{backend_config = \
             \"{{\\22custom_call_config\\22: {{\\22body\\22: \\22{}\\22, \\22serialization_format\\22: 1, \
             \\22needs_layout_passes\\22: true{colors}}}, \\22scoped_memory_configs\\22: [{{\\22memory_space\\22: 1, \
             \\22offset\\22: 0, \\22size\\22: {vmem}}}]}}\", kernel_name = \"{name}\", operand_layouts = [{}], \
             output_operand_aliases = [{}], result_layouts = [{}]}} : ({}) -> {results}\n",
            operands.join(", "),
            base64(mosaic.as_bytes()),
            operand_layouts.join(", "),
            aliases.join(", "),
            result_layouts.join(", "),
            operand_types.join(", "),
        );
    }

    assert!(
        handed.is_none(),
        "every window handed on is read by the next kernel"
    );

    let returned: Vec<String> = buffers[..written].iter().map(|&n| rows_of(n)).collect();
    let returned = returned.join(", ");

    format!(
        "module @lumen attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n  \
         func.func public @main({}) -> ({returned}) {{\n{body}    return {} : {returned}\n  }}\n}}\n",
        params.join(", "),
        values[..written].join(", "),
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
    /// The buffers it reads and writes, in its parameter order; held until it runs.
    pub(crate) buffers: Vec<Arc<Buffer>>,
    /// For each of its located pointers, the buffer (its index in `buffers`) it is in.
    pub(crate) at: Vec<usize>,
    /// The buffers it writes (their positions in `buffers`).
    pub(crate) writes: Vec<usize>,
}

/// The executable running `launches` on device `index`, compiled once per launch sequence.
fn compiled(
    index: usize,
    launches: &[Lowered],
    host: Option<usize>,
    (buffers, written, of): (&[usize], usize, &[Vec<usize>]),
) -> Result<Executable, String> {
    static CACHE: OnceLock<Mutex<HashMap<String, Executable>>> = OnceLock::new();
    let mut key = format!("{index} {host:?} {buffers:?} {written}");

    // Lowering is cached per kernel, so one Mosaic is one allocation: its address names it.
    for (l, of) in launches.iter().zip(of) {
        key += &format!(
            "\n{} {:p} {} {:?} {:?} {of:?} {:?} {:?}",
            l.module,
            Arc::as_ptr(&l.mosaic),
            l.scalars.len(),
            l.sparse,
            l.carry,
            l.at,
            l.writes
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
        .zip(of)
        .map(|(l, of)| Chained {
            name: l.module,
            mosaic: &l.mosaic,
            scalars: l.scalars.len(),
            sparse: l.sparse.as_deref(),
            carry: (l.carry.0.as_ref(), l.carry.1.as_ref()),
            buffers: of,
            writes: &l.writes,
            at: &l.at,
        })
        .collect();

    let code = program(&kernels, host, (buffers, written));

    let executable = unsafe { lumen_tpu_compile(code.as_ptr().cast(), code.len(), index as i32) };

    if executable.is_null() {
        return Err(error());
    }

    cache.insert(key, Executable(executable));
    Ok(Executable(executable))
}

/// A program as it ran: its executable, its buffers (the written ones first) and how many it writes, and its
/// scalars; running it again with buffers of the same sizes is `execute`.
pub(crate) struct Assembled {
    executable: Executable,
    pub(crate) buffers: Vec<Arc<Buffer>>,
    written: usize,
    scalars: Vec<i32>,
}

impl Assembled {
    /// Runs it on device `index` with `buffers` in place of its own: the same sizes, in its order.
    pub(crate) fn execute(&self, index: usize, buffers: &[&Arc<Buffer>]) -> Result<(), String> {
        execute(
            index,
            self.executable,
            (buffers, self.written),
            &self.scalars,
            &[],
        )
    }
}

/// Runs `launches` as one executable on device `index`, with `host` bytes as extra rows; the program it ran, if
/// any.
pub(crate) fn run(
    index: usize,
    launches: &[Lowered],
    host: &[u8],
) -> Result<Option<Assembled>, String> {
    if launches.is_empty() {
        return Ok(None);
    }

    let what = || {
        let modules: Vec<&str> = launches.iter().map(|l| l.module).collect();
        modules.join(", ")
    };

    // The run's distinct buffers, in first use, and each launch's as indices into them.
    let mut buffers: Vec<&Arc<Buffer>> = Vec::new();

    let mut of: Vec<Vec<usize>> = launches
        .iter()
        .map(|l| {
            l.buffers
                .iter()
                .map(|b| match buffers.iter().position(|d| Arc::ptr_eq(d, b)) {
                    Some(i) => i,
                    None => {
                        buffers.push(b);
                        buffers.len() - 1
                    }
                })
                .collect()
        })
        .collect();

    // Those any launch writes go first: donated, each comes back as a result in its place. The others (weights,
    // mostly) are only read, passed as they are.
    let mut writes = vec![false; buffers.len()];

    for (l, of) in launches.iter().zip(&of) {
        for &w in &l.writes {
            writes[of[w]] = true;
        }
    }

    let mut order: Vec<usize> = (0..buffers.len()).collect();
    order.sort_by_key(|&b| !writes[b]);
    let written = writes.iter().filter(|&&w| w).count();
    let mut moved = vec![0; buffers.len()];

    for (new, &old) in order.iter().enumerate() {
        moved[old] = new;
    }

    let buffers: Vec<&Arc<Buffer>> = order.iter().map(|&b| buffers[b]).collect();

    for of in &mut of {
        for b in of.iter_mut() {
            *b = moved[*b];
        }
    }

    let rows: Vec<usize> = buffers.iter().map(|b| b.rows()).collect();
    let host_rows = (!host.is_empty()).then_some(host.len() / row());

    let executable = compiled(index, launches, host_rows, (&rows, written, &of))
        .map_err(|e| format!("{}: {e}", what()))?;

    let scalars: Vec<i32> = launches
        .iter()
        .flat_map(|l| l.scalars.iter().copied())
        .collect();

    crate::profiler::tpu::ran(index, launches.len());
    execute(index, executable, (&buffers, written), &scalars, host)
        .map_err(|e| format!("{}: {e}", what()))?;

    Ok(Some(Assembled {
        executable,
        buffers: buffers.into_iter().cloned().collect(),
        written,
        scalars,
    }))
}

/// Runs `executable` on device `index` with `buffers`, the first `written` of them donated, `scalars` and `host`
/// bytes.
fn execute(
    index: usize,
    executable: Executable,
    (buffers, written): (&[&Arc<Buffer>], usize),
    scalars: &[i32],
    host: &[u8],
) -> Result<(), String> {
    // Hold each handle (locked in one order, so runs can't deadlock) through the run, until a written one's result
    // takes its place.
    let mut by_address: Vec<usize> = (0..buffers.len()).collect();
    by_address.sort_by_key(|&b| Arc::as_ptr(buffers[b]));
    let mut held: Vec<_> = (0..buffers.len()).map(|_| None).collect();

    for b in by_address {
        held[b] = Some(buffers[b].lock());
    }

    let mut held: Vec<_> = held.into_iter().flatten().collect();
    let mut handles: Vec<*mut c_void> = held.iter().map(|h| h.as_ptr()).collect();

    let failed = unsafe {
        lumen_tpu_run(
            executable.0,
            index as i32,
            scalars.as_ptr(),
            scalars.len(),
            host.as_ptr().cast(),
            host.len(),
            lanes(),
            handles.as_mut_ptr(),
            handles.len(),
            written,
        )
    };

    for (h, handle) in held.iter_mut().zip(&handles).take(written) {
        **h = NonNull::new(*handle).expect("a run's result is its buffer");
    }

    if failed != 0 {
        return Err(error());
    }

    drop(held);

    if let Some(first) = buffers[..written].first() {
        crate::runtime::stream::tpu::ran(index, Arc::clone(first));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use super::{lumen_tpu_compile, lumen_tpu_run};
    use crate::device::tpu::error;
    use crate::device::tpu::tests::ONE_AT_A_TIME;

    unsafe extern "C" {
        fn lumen_tpu_alloc(index: i32, rows: usize, lanes: usize) -> *mut c_void;
        fn lumen_tpu_free(buffer: *mut c_void);
        fn lumen_tpu_read(
            buffer: *mut c_void,
            size: usize,
            offset: usize,
            nbytes: usize,
            staging: *mut *mut c_void,
            at: *mut usize,
        ) -> *mut c_void;
        fn lumen_tpu_read_free(staging: *mut c_void);
        fn lumen_tpu_event_free(event: *mut c_void);
    }

    /// A program over two donated buffers writes one and passes the other through.
    #[test]
    fn a_program_updates_two_buffers_in_place() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let ty = "tensor<8x1x128xui32>";

        let first = unsafe { lumen_tpu_alloc(0, 8, 128) };
        let second = unsafe { lumen_tpu_alloc(0, 8, 128) };
        assert!(!first.is_null() && !second.is_null(), "{}", error());

        let code = format!(
            "module @lumen attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n  \
             func.func public @main(%arg0: tensor<1xi32>, %arg1: {ty} {{tf.aliasing_output = 0 : i32}}, \
             %arg2: {ty} {{tf.aliasing_output = 1 : i32}}) -> ({ty}, {ty}) {{\n    \
             %0 = stablehlo.constant dense<7> : {ty}\n    \
             return %0, %arg2 : {ty}, {ty}\n  }}\n}}\n"
        );

        let executable = unsafe { lumen_tpu_compile(code.as_ptr().cast(), code.len(), 0) };
        assert!(!executable.is_null(), "{}", error());

        let mut buffers: [*mut c_void; 2] = [first, second];
        let scalars = [0i32];

        let failed = unsafe {
            lumen_tpu_run(
                executable,
                0,
                scalars.as_ptr(),
                1,
                std::ptr::null(),
                0,
                128,
                buffers.as_mut_ptr(),
                2,
                2,
            )
        };

        assert_eq!(failed, 0, "{}", error());

        let (mut staging, mut at) = (std::ptr::null_mut(), 0);
        let read =
            unsafe { lumen_tpu_read(buffers[0], 8 * 512, 0, 8 * 512, &mut staging, &mut at) };
        assert!(!read.is_null(), "{}", error());

        let written = unsafe {
            lumen_tpu_event_free(read);
            let bytes = std::slice::from_raw_parts(staging.cast::<u8>().add(at), 8 * 512).to_vec();
            lumen_tpu_read_free(staging);
            bytes
        };

        assert!(
            written
                .chunks(4)
                .all(|w| u32::from_ne_bytes(w.try_into().unwrap()) == 7)
        );

        for buffer in buffers {
            unsafe { lumen_tpu_free(buffer) };
        }
    }
}
