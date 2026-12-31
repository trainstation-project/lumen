use crate::graph_compiler::device::Tpu;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::SplitK> for Tpu {}
