use crate::codegen::devices::mps::Mps;
use crate::graph_compiler::passes::IdentityPass;

impl IdentityPass<super::GatherRows> for Mps {}
