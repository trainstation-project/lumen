use crate::graph_compiler::device::Triton;

impl super::Merges for Triton {
    const LEAST: usize = 2;
}
