mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use super::names::UNSUPPORTED;
use crate::DType;
use crate::graph::{Graph, Node, TensorType};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

pub(crate) trait Supports {
    fn check(graph: &crate::graph::Graph) -> Result<(), String>;
}

pub(crate) struct Unsupported {
    pub(crate) check: fn(&Graph) -> Result<(), String>,
}

impl Unsupported {
    pub(crate) fn of<D: Supports>() -> Self {
        Unsupported { check: D::check }
    }
}

impl<D: Supports> CompilerPass<DeviceModule<'_, D>> for Unsupported {
    fn name(&self) -> &'static str {
        UNSUPPORTED
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        (self.check)(m.graph())
    }
}

pub(super) fn check_transcendental(
    node: &Node,
    x: &TensorType,
    disallowed: &[DType],
    backend: &str,
) -> Result<(), String> {
    if node.primitive.is_transcendental() && disallowed.contains(&x.dtype) {
        return Err(format!(
            "{}: has no {} kernel on {backend}, got {x}: convert to float32 first (x.to(dtype=float32))",
            node.primitive.name(),
            x.dtype.name()
        ));
    }

    Ok(())
}
