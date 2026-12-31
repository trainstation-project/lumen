use super::passes::Module;
use super::passes::diamonds::{Row, RowsModule};
use super::passes::merge_dots_forward::{Blocks, Packs};
use super::{CompilerConfig, Options};
pub(crate) use crate::codegen::devices::{cuda::Cuda, tpu::Tpu, triton::Triton};
use crate::graph::Graph;
use crate::graph_compiler::positions;
use crate::plan::{CpuPlan, Plan, PlanOptions};
use std::marker::PhantomData;

#[cfg(lumen_mps_linked)]
pub(crate) use crate::codegen::devices::mps::Mps;

pub(crate) struct Cpu;

pub(crate) struct DeviceModule<'a, D> {
    pub(crate) graph: Graph,
    pub(crate) options: &'a Options,
    pub(crate) packed: Packs,
    /// Per packed block, how many members each interleaved group spans.
    pub(crate) interleaved: Vec<Vec<usize>>,
    pub(crate) rows: Vec<Row>,
    #[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
    pub(crate) scalars: Vec<usize>,
    device: PhantomData<D>,
}

impl<'a, D> DeviceModule<'a, D> {
    pub(crate) fn new(graph: &Graph, options: &'a Options) -> Self {
        DeviceModule {
            graph: graph.clone(),
            options,
            packed: Vec::new(),
            interleaved: Vec::new(),
            rows: Vec::new(),
            scalars: super::positions(&options.scalars),
            device: PhantomData,
        }
    }
}

impl<D> Module for DeviceModule<'_, D> {
    fn graph(&self) -> &Graph {
        &self.graph
    }

    fn graph_mut(&mut self) -> &mut Graph {
        &mut self.graph
    }

    fn options(&self) -> &Options {
        self.options
    }

    fn config(&self) -> &CompilerConfig {
        &self.options.config
    }
}

impl<D> Blocks for DeviceModule<'_, D> {
    fn blocks(&mut self) -> (&mut Packs, &mut Vec<Vec<usize>>) {
        (&mut self.packed, &mut self.interleaved)
    }
}

impl<D> RowsModule for DeviceModule<'_, D> {
    fn rows_mut(&mut self) -> &mut Vec<Row> {
        &mut self.rows
    }
}

pub(crate) trait Device: Sized + 'static {
    const NAME: &'static str;

    fn lower(
        module: DeviceModule<'_, Self>,
        device: crate::Device,
    ) -> Result<Box<dyn Plan>, String>;
}

macro_rules! compile {
    ($device:ty, $graph:expr, $at:expr, $options:expr) => {{
        use $crate::graph_compiler::device::Device as _;

        let options: &$crate::graph_compiler::Options = $options;
        let mut module =
            $crate::graph_compiler::device::DeviceModule::<$device>::new($graph, options);
        <$device as $crate::graph_compiler::pass_container::Passes>::run(&mut module)?;
        <$device>::lower(module, $at)
    }};
}

pub(crate) use compile;

impl Device for Cpu {
    const NAME: &'static str = "cpu";

    fn lower(module: DeviceModule<'_, Self>, _: crate::Device) -> Result<Box<dyn Plan>, String> {
        Ok(Box::new(plan(&module.graph, module.options)))
    }
}

pub(crate) fn plan(graph: &Graph, options: &Options) -> CpuPlan {
    let plan = PlanOptions {
        scratch: None,
        donate: options.donate.clone(),
        donate_into: options.donate_into.clone(),
        parameters: options.parameters.clone(),
        scalars: positions(&options.scalars),
        memory_limit: options.config.memory_limit(),
        blocks: Vec::new(),
        layout: None,
    };

    CpuPlan::compile_with(graph, &plan)
}
