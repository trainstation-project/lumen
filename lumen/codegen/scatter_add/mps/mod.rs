use crate::codegen::devices::mps::Mps;
use crate::graph::{Primitive, TensorType};
use crate::plan::StepBase;
use crate::runtime::kernel::Launch as _;
use crate::runtime::kernel::mps::MpsLaunch;
use crate::runtime::kernel::mps::{Grid, element_arg, elementwise_grid, u32_arg, u64_arg};
use crate::{DType, Scalar, Tensor};

/// Must match `SCATTER_THREADS` in `kernel.metal`.
const THREADS: usize = 256;
/// On M4 Pro, 16M f32 updates take 872 us at 1024 vs 1709 us at 256.
const ATOMIC_THREADS: usize = 1024;

pub(crate) fn scratch_bytes(x: &TensorType, indices: &TensorType, axis: usize) -> usize {
    (2 * x.shape[axis] + 1 + indices.numel()) * 4
}

pub(crate) fn encode(
    step: &StepBase,
    inputs: &[*const u8],
    output: *mut u8,
    scratch: *mut u8,
    keep: Vec<Tensor>,
) -> Result<(), String> {
    let (x, indices) = (&step.inputs[0].1, &step.inputs[1].1);

    let Primitive::ScatterAdd { axis } = step.primitive else {
        unreachable!("a scatter_add")
    };

    let index = match indices.dtype {
        DType::I32 => "i32",
        _ => "i64",
    };

    let (n, m) = (x.shape[axis], indices.numel());
    let inner: usize = x.shape[axis + 1..].iter().product();
    let outer: usize = x.shape[..axis].iter().product();
    let total = step.output.1.numel();

    if x.dtype == DType::Bool {
        return Err(format!(
            "{}: booleans have no sum to scatter-add",
            step.label
        ));
    }

    if output.cast_const() != inputs[0] {
        let name = step.label;

        crate::codegen::dynamic_slice::mps::copy(inputs[0], output, x, keep.clone(), name)?;
    }

    if total == 0 || n == 0 || m == 0 {
        crate::profiler::clear_next_launch();
        return Ok(());
    }

    let (updates, index_buffer, out) = (inputs[2], inputs[1], output.cast_const());
    let label = step.label;

    let count = outer.max(1) * m * inner.max(1);
    let atomic = matches!(
        x.dtype,
        DType::F32 | DType::F16 | DType::BF16 | DType::I32 | DType::U32
    );

    if atomic
        && !crate::graph_compiler::config::config().deterministic
        && count <= u32::MAX as usize
    {
        let name = format!("scatter_add_atomic_{}_{index}", x.dtype.name());
        let args = [n, m, inner.max(1), count].map(|v| u32_arg(v as u32));

        let grid = Grid::GroupsOf {
            groups: [count.div_ceil(ATOMIC_THREADS), 1, 1],
            threads: ATOMIC_THREADS,
        };

        return Mps::launch(MpsLaunch {
            kernel: &name,
            buffers: &[updates, index_buffer, out],
            args: &args,
            grid,
            keep,
            name: label,
        });
    }

    let at = |words: usize| scratch.wrapping_add(words * 4).cast_const();
    let (counts, starts, order) = (at(0), at(n), at(2 * n + 1));

    let zero = [
        element_arg(DType::F32, Scalar::Float(0.0)),
        u32_arg(n as u32),
    ];
    let grid = elementwise_grid(n, DType::F32);
    Mps::launch(MpsLaunch {
        kernel: "fill_4",
        buffers: &[counts],
        args: &zero,
        grid,
        keep: Vec::new(),
        name: label,
    })?;

    let count = format!("scatter_add_count_{index}");
    let grid = Grid::Threads([m, 1, 1]);
    Mps::launch(MpsLaunch {
        kernel: &count,
        buffers: &[index_buffer, counts],
        args: &[u64_arg(m)],
        grid,
        keep: Vec::new(),
        name: label,
    })?;

    let grid = Grid::GroupsOf {
        groups: [1, 1, 1],
        threads: 1024,
    };
    Mps::launch(MpsLaunch {
        kernel: "scatter_add_starts",
        buffers: &[counts, starts],
        args: &[u64_arg(n)],
        grid,
        keep: Vec::new(),
        name: label,
    })?;

    let place = format!("scatter_add_place_{index}");
    let buffers = [index_buffer, starts, counts, order];
    Mps::launch(MpsLaunch {
        kernel: &place,
        buffers: &buffers,
        args: &[u64_arg(m)],
        grid: Grid::Threads([m, 1, 1]),
        keep: Vec::new(),
        name: label,
    })?;

    let rows = format!("scatter_add_rows_{}_{index}", x.dtype.name());
    let buffers = [updates, index_buffer, out, starts, order];
    let args = [u64_arg(n), u64_arg(m), u64_arg(inner.max(1))];

    let grid = Grid::GroupsOf {
        groups: [n, inner.max(1).div_ceil(THREADS), outer.max(1)],
        threads: THREADS,
    };

    Mps::launch(MpsLaunch {
        kernel: &rows,
        buffers: &buffers,
        args: &args,
        grid,
        keep,
        name: label,
    })
}

pub(crate) struct ScatterAdd;

impl crate::codegen::kernel::Kernel for ScatterAdd {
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
