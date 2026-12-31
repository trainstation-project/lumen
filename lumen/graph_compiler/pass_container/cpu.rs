use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Cpu, DeviceModule};
use crate::graph_compiler::passes::merge_dots_forward::Target;

impl Passes for Cpu {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Cpu>>> {
        let mut config = config.clone();
        config.fuse = false;
        config.linear_reordering = false;

        let target = Target {
            reads: |_, _| false,
            views: true,
            lanes: 1,
            columns: 1,
        };

        super::passes::<Cpu>(&config, target, 1, false, false)
    }
}
