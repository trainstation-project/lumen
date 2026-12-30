pub(crate) mod cuda;
#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod triton;

use crate::graph::{Graph, Var};

pub(crate) trait Emit<'a> {
    fn new(body: &'a Graph, by_value: &'a [bool]) -> Self;
    fn value(&mut self, v: Var, idx: String) -> String;
}
