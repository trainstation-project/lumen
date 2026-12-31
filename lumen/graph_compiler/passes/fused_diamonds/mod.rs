mod tpu;

use crate::graph::{Graph, Node};
use crate::graph_compiler::device::DeviceModule;
use crate::graph_compiler::passes::diamonds::{Fusible, diamonds, fused};
use crate::graph_compiler::passes::names::NORMALIZATION_DIAMONDS;
use crate::graph_compiler::passes::{CompilerPass, Module};

pub(crate) trait FusedRows {
    fn fusible(graph: &Graph, node: &Node) -> bool;
    fn fits(body: &Graph) -> bool;
}

pub(crate) struct FusedDiamonds {
    pub fusible: Fusible,
    pub fits: fn(&Graph) -> bool,
}

impl FusedDiamonds {
    pub(crate) fn of<D: FusedRows>() -> Self {
        FusedDiamonds {
            fusible: D::fusible,
            fits: D::fits,
        }
    }
}

impl<D: FusedRows> CompilerPass<DeviceModule<'_, D>> for FusedDiamonds {
    fn name(&self) -> &'static str {
        NORMALIZATION_DIAMONDS
    }

    fn apply(&mut self, m: &mut DeviceModule<'_, D>) -> Result<(), String> {
        let rows = diamonds(m.graph(), self.fusible);
        *m.graph_mut() = fused(m.graph(), &rows, self.fusible, self.fits);
        Ok(())
    }
}
