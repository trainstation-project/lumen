//! The `neural_engine` pass: each device's answer to what it runs on a neural accelerator beside its GPU.
//!
//! Only MPS has one — the Apple Neural Engine, reached through Core ML — so only `mps` overrides [`Offloads`];
//! every other device takes the default, which leaves the graph alone. The Core ML submodules are compiled
//! only when MPS is linked.

use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::CompilerPass;

#[cfg(lumen_mps_linked)]
pub(crate) mod mil;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
#[cfg(lumen_mps_linked)]
pub(crate) mod proto;

/// A device's neural-accelerator offload: which of its graph runs off the GPU. A device with no such
/// accelerator takes the default and offloads nothing.
pub(crate) trait Offloads: Sized {
    /// Rewrites `m`'s graph to run what it can on the accelerator; by default nothing does.
    fn offload(_m: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        Ok(())
    }
}

impl Offloads for crate::graph_compiler::device::Cpu {}
impl Offloads for crate::graph_compiler::device::Cuda {}
impl Offloads for crate::graph_compiler::device::Tpu {}
impl Offloads for crate::graph_compiler::device::Triton {}

/// Compiler pass offloading eligible regions to the device's neural accelerator.
pub(crate) struct NeuralEngine;

impl<D: Offloads> CompilerPass<DeviceModule<'_, D>> for NeuralEngine {
    /// Pass name used in profiler ranges and dumps.
    fn name(&self) -> &'static str {
        "neural_engine"
    }

    /// `D`'s offload.
    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        D::offload(m)
    }
}
