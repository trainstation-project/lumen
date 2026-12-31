use crate::codegen::devices::triton::Triton;
use crate::graph::Graph;

impl super::GathersRows for Triton {
    fn rewrite(_: &mut Graph) {}
}
