use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Triton};
use crate::graph_compiler::passes::merge_dots_forward::Target;

impl Passes for Triton {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Triton>>> {
        let target = Target {
            reads: crate::codegen::fusion::triton::fusible,
            views: true,
            lanes: 1,
            columns: 8,
        };

        super::passes::<Triton>(
            config,
            target,
            crate::codegen::dot_general::triton::ROW_TILE,
            false,
            false,
        )
    }
}
