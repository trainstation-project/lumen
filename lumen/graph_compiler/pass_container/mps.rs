use super::{Pass, Passes};
use crate::codegen::regions::ROW_COLUMNS;
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Mps};

impl Passes for Mps {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Mps>>> {
        super::gpu::passes::<Mps>(
            config,
            crate::codegen::fusion::mps::fusible,
            ROW_COLUMNS,
            crate::codegen::dot_general::mps::row::ROW_TILE,
        )
    }
}
