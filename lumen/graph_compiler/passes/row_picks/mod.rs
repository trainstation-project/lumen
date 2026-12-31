use super::names::ROW_PICKS;
use crate::graph::Graph;
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, Module};

mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

pub(crate) trait PicksRows {
    fn rewrite(graph: &mut Graph);
}

pub(crate) struct RowPicks;

impl<D: PicksRows> CompilerPass<DeviceModule<'_, D>> for RowPicks {
    fn name(&self) -> &'static str {
        ROW_PICKS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::rewrite(m.graph_mut());
        Ok(())
    }
}
