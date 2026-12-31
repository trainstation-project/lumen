use crate::graph_compiler::device::Triton;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::FoldDotReshapes> for Triton {}
