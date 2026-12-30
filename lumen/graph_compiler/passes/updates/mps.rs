use crate::graph_compiler::device::Mps;

impl super::Merges for Mps {
    const LEAST: usize = 2;
    const MOST: usize = 29;
}
