use super::names::GATHER_ROWS;
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::{CompilerPass, IdentityPass, Module};

mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

pub(crate) struct GatherRows;

impl<D: IdentityPass<GatherRows>> CompilerPass<DeviceModule<'_, D>> for GatherRows {
    fn name(&self) -> &'static str {
        GATHER_ROWS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::rewrite(m.graph_mut());
        Ok(())
    }
}
