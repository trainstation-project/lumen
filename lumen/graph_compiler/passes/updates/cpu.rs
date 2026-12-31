use crate::graph_compiler::device::Cpu;

impl super::Merges for Cpu {
    const LEAST: usize = usize::MAX;
}
