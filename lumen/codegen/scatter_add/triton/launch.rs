use crate::codegen::devices::triton::{Kernel, Template};
use crate::codegen::elementwise::triton::LoopConfig;
use crate::codegen::elementwise::triton::fill;
use crate::codegen::scatter_add::triton::{ELEMENTS, SEGMENT, STARTS, rows};
use crate::runtime::kernel::triton::{Launches, launch};
use crate::{DType, Scalar, Tensor, TensorOptions};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scatter {
    Atomic,
    Count,
    Starts,
    Place,
    Sort,
    Rows,
}

impl Scatter {
    pub fn name(self) -> &'static str {
        match self {
            Scatter::Atomic => "scatter_add_atomic_kernel",
            Scatter::Count => "scatter_add_count_kernel",
            Scatter::Starts => "scatter_add_starts_kernel",
            Scatter::Place => "scatter_add_place_kernel",
            Scatter::Sort => "scatter_add_sort_kernel",
            Scatter::Rows => "scatter_add_rows_kernel",
        }
    }
}

pub(crate) fn run(
    kernel: &Kernel,
    launches: &Launches,
    inputs: &[Tensor],
    out: &Tensor,
) -> Result<(), String> {
    let Some(Template::ScatterAdd {
        outer,
        length,
        after,
        picks,
        kernel: scatter,
    }) = kernel.template
    else {
        unreachable!("a scatter-add's kernel")
    };

    let [_, indices, updates] = inputs else {
        unreachable!("scatter_add reads its operand, indices and updates")
    };

    if out.numel() == 0 || picks == 0 {
        return Ok(());
    }

    let stage = |scatter: Scatter,
                 config: &LoopConfig,
                 lanes: usize,
                 inputs: &[Tensor],
                 into: &Tensor,
                 n: usize| {
        let kernel = Kernel {
            name: format!("{}_{}", kernel.name, scatter.name()),
            by_value: Vec::new(),
            lanes,
            template: Some(Template::ScatterAdd {
                outer,
                length,
                after,
                picks,
                kernel: scatter,
            }),
            ..kernel.clone()
        };

        launch(&kernel, config, &[], launches, inputs, into, n)
    };

    if scatter == Scatter::Atomic {
        return stage(Scatter::Atomic, &ELEMENTS, 1, inputs, out, updates.numel());
    }

    let options = TensorOptions::new().dtype(DType::I32).device(out.device());

    let (counts, starts, order) = unsafe {
        (
            Tensor::empty(&[length], options),
            Tensor::empty(&[length + 1], options),
            Tensor::empty(&[picks], options),
        )
    };

    fill(&counts, Scalar::Int(0))?;

    stage(
        Scatter::Count,
        &ELEMENTS,
        1,
        std::slice::from_ref(indices),
        &counts,
        picks,
    )?;

    stage(
        Scatter::Starts,
        &STARTS,
        STARTS.block_size,
        std::slice::from_ref(&counts),
        &starts,
        1,
    )?;

    stage(
        Scatter::Place,
        &ELEMENTS,
        1,
        &[indices.clone(), starts.clone(), counts],
        &order,
        picks,
    )?;

    stage(
        Scatter::Sort,
        &SEGMENT,
        SEGMENT.block_size,
        &[indices.clone(), starts.clone()],
        &order,
        length,
    )?;

    let config = rows(outer * after);
    let programs = length * (outer * after).div_ceil(config.block_size);

    stage(
        Scatter::Rows,
        &config,
        config.block_size,
        &[updates.clone(), starts, order],
        out,
        programs,
    )
}
