use crate::codegen::devices::mps::Mps;
use crate::graph::Graph;

impl super::GathersRows for Mps {
    fn rewrite(_: &mut Graph) {}
}
