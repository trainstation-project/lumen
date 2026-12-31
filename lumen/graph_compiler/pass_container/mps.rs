use super::{Pass, Passes};
use crate::codegen::regions::ROW_COLUMNS;
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{DeviceModule, Mps};
use crate::graph_compiler::passes::merge_dots_forward::Target;

impl Passes for Mps {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Mps>>> {
        let target = Target {
            reads: crate::codegen::fusion::mps::fusible,
            views: true,
            lanes: 1,
            columns: ROW_COLUMNS,
        };

        super::passes::<Mps>(
            config,
            target,
            crate::codegen::dot_general::mps::row::ROW_TILE,
            false,
            false,
        )
    }
}
