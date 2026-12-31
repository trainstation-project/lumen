use super::{Pass, Passes};
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Cpu, DeviceModule};

impl Passes for Cpu {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Cpu>>> {
        let mut config = config.clone();
        config.fuse = false;
        config.linear_reordering = false;

        super::gpu::passes::<Cpu>(&config, |_, _| false, 1, 1)
    }
}
