use super::names::GATHER_ROWS;
use crate::graph::Graph;
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

pub(crate) trait GathersRows {
    fn rewrite(graph: &Graph) -> Graph;
}

pub(crate) struct GatherRows;

impl<D: GathersRows> CompilerPass<DeviceModule<'_, D>> for GatherRows {
    fn name(&self) -> &'static str {
        GATHER_ROWS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        *m.graph_mut() = D::rewrite(m.graph());
        Ok(())
    }
}
