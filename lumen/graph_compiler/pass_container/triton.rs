use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Triton};

impl Passes for Triton {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Triton>>> {
        super::gpu::passes::<Triton>(
            config,
            crate::codegen::fusion::triton::fusible,
            8,
            crate::codegen::dot_general::triton::ROW_TILE,
        )
    }
}
