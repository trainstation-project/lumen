use crate::codegen::devices::mps::Mps;
use crate::codegen::reduction::mps::kernel_dtype;
use crate::codegen::scan::ScanCodegen;
use crate::graph::{Primitive, TensorType};
use crate::plan::StepBase;
use crate::runtime::kernel::Launch as _;
use crate::runtime::kernel::mps::MpsLaunch;
use crate::runtime::kernel::mps::{Grid, u32_arg, u64_arg};
use crate::{DType, Tensor};

const ROW_THREADS: usize = 64;
const ROW_GROUPS: usize = 256;
const ROW_CHUNK: usize = 4096;
const LINE_THREADS: usize = 16384;
const LINE_CHUNK: usize = 64;

struct Scan {
    a: usize,
    n: usize,
    b: usize,
    rows: bool,
    chunks: usize,
    chunk: usize,
}

fn scan(x: &TensorType, axis: usize) -> Scan {
    let a: usize = x.shape[..axis].iter().product();
    let (n, b): (usize, usize) = (x.shape[axis], x.shape[axis + 1..].iter().product());
    let rows = b == 1 && n > ROW_THREADS;

    let (lines, target, least) = match rows {
        true => (a, ROW_GROUPS, ROW_CHUNK),
        false => (a * b, LINE_THREADS, LINE_CHUNK),
    };

    let chunks = match lines {
        0 => 1,
        _ => target.div_ceil(lines).min(n / least).max(1),
    };

    let chunk = n.div_ceil(chunks).max(1);

    Scan {
        a,
        n,
        b,
        rows,
        chunks: n.div_ceil(chunk).max(1),
        chunk,
    }
}

impl ScanCodegen for Mps {
    type Code = ();

    fn scan(x: &TensorType, _: usize, _: bool, _: DType) -> Result<(), String> {
        Err(format!("a cumsum of {x} runs Metal's fixed kernel"))
    }
}

pub(crate) fn scratch_bytes(x: &TensorType, axis: usize, accum: DType) -> usize {
    let s = scan(x, axis);

    match s.chunks {
        1 => 0,
        chunks => s.a * s.b * chunks * accum.size_of(),
    }
}

pub(crate) fn encode(
    step: &StepBase,
    inputs: &[*const u8],
    output: *mut u8,
    scratch: *mut u8,
    keep: Vec<Tensor>,
) -> Result<(), String> {
    let Primitive::Cumsum {
        axis,
        reverse,
        accum_dtype,
    } = &step.primitive
    else {
        unreachable!("a cumsum")
    };

    let x = &step.inputs[0].1;

    let Scan {
        a,
        n,
        b,
        rows,
        chunks,
        chunk,
    } = scan(x, *axis);

    if a * b * chunks > u32::MAX as usize {
        return Err(format!(
            "{}: {} lines are more than MPS kernels index",
            step.label,
            a * b
        ));
    }

    if chunks > 1 && scratch.is_null() {
        return Err(format!(
            "{}: a split scan needs scratch for its partials: compile the graph for MPS (lumen.compile, Plan(graph, \"mps\"))",
            step.label
        ));
    }

    let kernel = match rows {
        true => format!("cumsum_rows_{}", kernel_dtype(x.dtype, *accum_dtype)),
        false => format!("cumsum_lines_{}", kernel_dtype(x.dtype, *accum_dtype)),
    };

    let grid = match rows {
        true => Grid::Groups([chunks, a, 1]),
        false => Grid::Threads([a * b * chunks, 1, 1]),
    };

    let partials = match chunks {
        1 => output.cast_const(),
        _ => scratch.cast_const(),
    };

    let buffers = [inputs[0], output.cast_const(), partials];

    let pass = |sum_only: bool, keep: Vec<Tensor>| {
        let mut args = vec![
            u64_arg(n),
            u32_arg(u32::from(*reverse)),
            u64_arg(chunk),
            u32_arg(chunks as u32),
            u32_arg(u32::from(sum_only)),
        ];

        if !rows {
            args.extend([u32_arg(b as u32), u32_arg((a * b) as u32)]);
        }

        Mps::launch(MpsLaunch {
            kernel: &kernel,
            buffers: &buffers,
            args: &args,
            grid,
            keep,
            name: step.label,
        })
    };

    if chunks > 1 {
        pass(true, keep.clone())?;
        // Scans each line's chunk totals in place, as a contiguous line of length `chunks`.
        let lines = a * b;

        let args = [
            u64_arg(chunks),
            u32_arg(0),
            u64_arg(chunks),
            u32_arg(1),
            u32_arg(0),
            u32_arg(1),
            u32_arg(lines as u32),
        ];

        let kernel = format!("cumsum_lines_{accum_dtype}");
        let grid = Grid::Threads([lines, 1, 1]);

        Mps::launch(MpsLaunch {
            kernel: &kernel,
            buffers: &[partials, partials, partials],
            args: &args,
            grid,
            keep: keep.clone(),
            name: step.label,
        })?;
    }

    pass(false, keep)
}

pub(crate) struct Cumsum;

impl crate::codegen::kernel::Kernel for Cumsum {
    type Step = crate::plan::MpsStep;
    type Buffers = crate::plan::step::mps::Encoding;
    type Config = ();

    fn run(
        &self,
        step: &crate::plan::MpsStep,
        _: Option<&()>,
        e: &crate::plan::step::mps::Encoding,
    ) -> Result<(), String> {
        let (inputs, output, scratch, keep) =
            (e.inputs.as_slice(), e.output, e.scratch, e.keep.clone());
        let _ = scratch;

        encode(step, inputs, output, scratch, keep)
    }
}
