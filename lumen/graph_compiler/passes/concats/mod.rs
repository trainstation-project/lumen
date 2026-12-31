mod cpu;
mod cuda;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use crate::graph::{Node, Primitive};
use crate::graph_compiler::passes::CompilerPass;
use crate::graph_compiler::passes::alone::{Lone, wrapped};
use crate::graph_compiler::passes::place_concats::{Slots, in_place_concats, worth};

pub(crate) trait Rechecks: Slots + Lone {
    fn written(&self, concat: &Node, k: usize, producer: &Node, index: usize) -> bool;
}

pub(crate) struct Concats;

impl<M: Rechecks> CompilerPass<M> for Concats {
    fn name(&self) -> &'static str {
        crate::graph_compiler::passes::names::CONCATS
    }

    fn apply(&mut self, m: &mut M) -> Result<(), String> {
        let valid = in_place_concats(
            m.graph(),
            |c, k, p, index| m.written(c, k, p, index),
            |_, _, p, _| worth(p),
        );

        let mut unmarked = false;

        for (i, node) in m.graph_mut().nodes.iter_mut().enumerate() {
            if let Primitive::Concatenate { in_place, .. } = &mut node.primitive
                && *in_place
                && !valid.contains(&i)
            {
                *in_place = false;
                unmarked = true;
            }
        }

        if unmarked {
            let copying = |n: &Node| {
                matches!(
                    n.primitive,
                    Primitive::Concatenate {
                        in_place: false,
                        ..
                    }
                )
            };

            let graph = m.graph().clone();
            *m.graph_mut() = wrapped(&graph, &[], copying, M::kernel);
        }

        Ok(())
    }
}
