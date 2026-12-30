use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::Tensor;
use crate::codegen::devices::triton::Kernel;
use crate::codegen::elementwise::triton::LoopConfig;

#[derive(Debug, Clone)]
pub struct Function {
    pub param: String,
    pub name: String,
    pub source: String,
}

impl Function {
    pub(crate) fn new(param: impl Into<String>, (name, source): (String, String)) -> Self {
        Function {
            param: param.into(),
            name,
            source,
        }
    }
}

#[derive(Default)]
#[allow(dead_code)]
pub struct Launches(pub(crate) Mutex<Vec<Arc<dyn Any + Send + Sync>>>);

pub(crate) fn launch(
    kernel: &Kernel,
    config: &LoopConfig,
    functions: &[Function],
    launches: &Launches,
    inputs: &[Tensor],
    out: &Tensor,
    n: usize,
) -> Result<(), String> {
    let launch = crate::graph_compiler::python::triton_loop;

    let programs = match kernel.segments.as_slice() {
        [] => n.div_ceil(config.block_size / kernel.lanes) * kernel.splits,
        segments => segments.iter().map(|s| s.div_ceil(config.block_size)).sum(),
    };

    launch(
        kernel, config, functions, launches, inputs, out, n, programs,
    )
}
