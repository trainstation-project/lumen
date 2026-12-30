mod cpu;
mod cuda;
mod gpu;
#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
mod triton;

use crate::graph::Graph;
use crate::graph_compiler::CompilerConfig;
use crate::graph_compiler::device::{Device, DeviceModule};
use crate::graph_compiler::passes::{CompilerPass, Module};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) type Pass<M> = Box<dyn CompilerPass<M>>;

pub(crate) trait Passes: Device {
    fn passes<'a>(config: &CompilerConfig) -> Vec<Pass<DeviceModule<'a, Self>>>;

    fn run(module: &mut DeviceModule<'_, Self>) -> Result<(), String> {
        let name = Self::NAME;

        let dump = module.config().dump_to().map(str::to_owned).map(|dir| {
            let id = DUMPED.fetch_add(1, Ordering::Relaxed);

            move |step: usize, pass: &str, graph: &Graph| {
                let file = format!("{dir}/{id:04}.{name}.{step:02}.{pass}.txt");

                std::fs::create_dir_all(&dir)
                    .and_then(|()| std::fs::write(&file, graph.to_string()))
                    .map_err(|e| format!("dumping {file}: {e}"))
            }
        });

        if let Some(dump) = &dump {
            dump(0, "input", module.graph())?;
        }

        let passes = Self::passes(module.config());

        for (step, mut pass) in passes.into_iter().enumerate() {
            let range = format!("{name}::{}", pass.name());
            let _range = crate::profiler::record_function(range);
            pass.apply(module)?;

            if let Some(dump) = &dump {
                dump(step + 1, pass.name(), module.graph())?;
            }
        }

        Ok(())
    }
}

/// Counter numbering runs so each run's dump files are distinct
static DUMPED: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn rewritten<D, P>(graph: &Graph, mut pass: P) -> Graph
where
    P: for<'a> CompilerPass<DeviceModule<'a, D>>,
{
    let options = crate::graph_compiler::Options::default();

    let mut module = DeviceModule::<D>::new(graph, &options);

    pass.apply(&mut module).expect("a rewritten graph");
    module.graph
}
