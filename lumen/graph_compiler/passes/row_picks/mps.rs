use crate::codegen::devices::mps::Mps;
use crate::graph::Graph;

impl super::PicksRows for Mps {
    fn rewrite(_: &mut Graph) {}
}
