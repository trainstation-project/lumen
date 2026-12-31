use crate::graph_compiler::device::Cuda;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::FoldDotReshapes> for Cuda {}
