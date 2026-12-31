pub mod config;
pub(crate) mod device;
pub(crate) mod pass_container;
pub(crate) mod passes;
pub(crate) mod python;
pub(crate) mod remat;
pub(crate) mod schedule;
mod stages;
pub(crate) mod utils;

use crate::Device;
use crate::graph::{FUSION_SEPARATOR, Graph, Primitive, Var, intern};
pub(crate) use crate::plan::{Source, Stage, Staged};
use passes::merge_dots_forward::Packs;

pub use crate::plan::{Plan, PlanOptions};
pub use config::CompilerConfig;

#[derive(Debug, Clone)]
pub struct Options {
    pub config: CompilerConfig,
    pub donate: Vec<usize>,
    pub donate_into: Vec<(usize, usize)>,
    pub parameters: Option<Vec<bool>>,
    pub packable: Vec<bool>,
    pub scalars: Vec<bool>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            config: config::config(),
            donate: Vec::new(),
            donate_into: Vec::new(),
            parameters: None,
            packable: Vec::new(),
            scalars: Vec::new(),
        }
    }
}

pub fn compile(graph: &Graph, device: Device) -> Result<Box<dyn Plan>, String> {
    compile_with(graph, device, &Options::default())
}

pub fn compile_with(
    graph: &Graph,
    device: Device,
    options: &Options,
) -> Result<Box<dyn Plan>, String> {
    if device != Device::Cpu(0)
        && let Some(plan) = stages::compile(graph, device, options)?
    {
        return Ok(Box::new(plan));
    }

    device_compile(&stages::without_transfers(graph), device, options)
}

fn device_compile(
    graph: &Graph,
    device: Device,
    options: &Options,
) -> Result<Box<dyn Plan>, String> {
    use device::{Cpu, Cuda, Tpu, Triton, compile};

    match device {
        Device::Cuda(_) if options.config.use_triton_backend => {
            compile!(Triton, graph, device, options)
        }
        Device::Cuda(_) => compile!(Cuda, graph, device, options),
        #[cfg(lumen_mps_linked)]
        Device::Mps(_) => compile!(device::Mps, graph, device, options),
        Device::Tpu(_) => compile!(Tpu, graph, device, options),
        _ => compile!(Cpu, graph, device, options),
    }
}

pub(crate) fn positions(mask: &[bool]) -> Vec<usize> {
    (0..mask.len()).filter(|&i| mask[i]).collect()
}

pub(crate) fn plan_options(
    graph: &Graph,
    options: &Options,
    config: &CompilerConfig,
    packed: &Packs,
    scalars: Vec<usize>,
) -> PlanOptions {
    let parameters = options.parameters.clone().map(|mut p| {
        p.resize(graph.inputs().len(), true);
        p
    });

    let first_block = graph.inputs().len() - packed.len();

    PlanOptions {
        scratch: None,
        donate: options.donate.clone(),
        donate_into: options.donate_into.clone(),
        parameters,
        scalars,
        memory_limit: config.memory_limit(),
        blocks: packed
            .iter()
            .enumerate()
            .map(|(k, (members, _))| (first_block + k, members.clone()))
            .collect(),
        layout: None,
    }
}

pub(crate) fn elementwise(p: &Primitive) -> bool {
    use Primitive::*;

    matches!(
        p,
        Add | Sub
            | Mul
            | Div
            | Max
            | Eq
            | Lt
            | Neg
            | Exp
            | Log
            | Sqrt
            | Tanh
            | Logistic
            | Cast { .. }
            | Select
            | Unary(_)
            | Binary(_)
    )
}

/// Per source, a union-find representative shared by sources joined through elementwise nodes.
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub(crate) fn combined(graph: &Graph, sources: &[Var]) -> Vec<usize> {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }

        i
    }

    let mut parent: Vec<usize> = (0..sources.len()).collect();
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); graph.types.len()];
    let mut source = vec![false; graph.types.len()];

    for (k, &v) in sources.iter().enumerate() {
        of[v] = vec![k];
        source[v] = true;
    }

    for node in graph.nodes() {
        if source[node.output] || !elementwise(&node.primitive) {
            continue;
        }

        let mut of_node: Vec<usize> = node.inputs.iter().flat_map(|&v| of[v].clone()).collect();
        of_node.sort_unstable();
        of_node.dedup();

        for pair in of_node.windows(2) {
            let (a, b) = (root(&mut parent, pair[0]), root(&mut parent, pair[1]));
            parent[a] = b;
        }

        of[node.output] = of_node;
    }

    (0..sources.len()).map(|k| root(&mut parent, k)).collect()
}

pub(crate) fn constant(graph: &Graph, producer: &[Option<usize>], v: Var) -> bool {
    use Primitive::*;

    let Some(p) = producer[v] else {
        return false;
    };

    let node = &graph.nodes()[p];

    match node.primitive {
        Full { .. } => true,
        Reshape { .. } | BroadcastInDim { .. } | Transpose { .. } | Slice { .. } => {
            constant(graph, producer, node.inputs[0])
        }
        ref p if elementwise(p) => node.inputs.iter().all(|&u| constant(graph, producer, u)),
        _ => false,
    }
}

/// Omits constant members unless every member is constant.
pub(crate) fn label(graph: &Graph, producer: &[Option<usize>], members: &[usize]) -> &'static str {
    let nodes = graph.nodes();

    let names = |all: bool| -> Vec<&str> {
        members
            .iter()
            .filter(|&&m| all || !constant(graph, producer, nodes[m].output))
            .map(|&m| graph.label(&nodes[m]))
            .collect()
    };

    let shown = names(false);
    intern(if shown.is_empty() { names(true) } else { shown }.join(FUSION_SEPARATOR))
}

#[cfg(test)]
mod tests;
