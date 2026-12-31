use super::names::NEURAL_ENGINE;
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::CompilerPass;

mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mil;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_mps_linked)]
pub(crate) mod proto;
mod tpu;
mod triton;

pub(crate) trait Offloads: Sized {
    fn offload(_m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        Ok(())
    }
}

pub(crate) struct NeuralEngine;

impl<D: Offloads> CompilerPass<DeviceModule<'_, D>> for NeuralEngine {
    fn name(&self) -> &'static str {
        NEURAL_ENGINE
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::offload(m)
    }
}
