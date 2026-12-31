mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use super::names::UNSUPPORTED;
use crate::graph::Graph;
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
