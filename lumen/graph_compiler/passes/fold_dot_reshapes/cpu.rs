use crate::graph_compiler::device::Cpu;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::FoldDotReshapes> for Cpu {}
