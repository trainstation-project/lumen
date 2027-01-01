use crate::codegen::devices::triton::Triton;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::RowPicks> for Triton {}
