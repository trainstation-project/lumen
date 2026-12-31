use crate::graph_compiler::device::Tpu;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::TakeAlongAxis> for Tpu {}
