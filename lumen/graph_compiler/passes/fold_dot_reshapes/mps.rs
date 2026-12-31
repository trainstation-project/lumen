use crate::graph_compiler::device::Mps;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::FoldDotReshapes> for Mps {}
