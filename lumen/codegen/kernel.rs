use std::fmt;
use std::ops::Deref;

use crate::autotune::forced::forced;
use crate::plan::{StepBase, Tuned};

pub(crate) trait Kernel: Send + Sync + 'static {
    type Step: Deref<Target = StepBase>;
    type Buffers;
    type Config: Clone + fmt::Debug + Send + Sync + 'static;

    fn configs(&self, step: &Self::Step) -> Vec<Self::Config> {
        let _ = step;
        Vec::new()
    }

    fn accepts(&self, step: &Self::Step, config: &Self::Config) -> bool {
        let _ = (step, config);
        true
    }

    fn prepare(&self, step: &Self::Step, configs: &[Self::Config]) -> Result<(), String> {
        let _ = (step, configs);
        Ok(())
    }

    fn run(
        &self,
        step: &Self::Step,
        config: Option<&Self::Config>,
        buffers: &Self::Buffers,
    ) -> Result<(), String>;
}

pub(crate) trait Runner<S, B>: Send + Sync {
    fn name(&self) -> &'static str;
    fn candidates(&self, step: &S) -> Vec<Tuned>;
    /// Config forced via `lumen.autotune.use`, if accepted.
    fn forced(&self, step: &S) -> Option<Tuned>;
    fn prepare(&self, step: &S, tuned: &[Tuned]) -> Result<(), String>;
    fn run(&self, step: &S, tuned: Option<&Tuned>, buffers: &B) -> Result<(), String>;
}

pub(crate) fn tuned<K: Kernel>(step: &K::Step, config: K::Config) -> Tuned {
    Tuned::new(format!("{config:?}"), config).for_views(step.views.clone())
}

impl<K: Kernel> Runner<K::Step, K::Buffers> for K {
    fn name(&self) -> &'static str {
        std::any::type_name::<K>()
    }

    fn candidates(&self, step: &K::Step) -> Vec<Tuned> {
        self.configs(step)
            .into_iter()
            .map(|config| tuned::<K>(step, config))
            .collect()
    }

    fn forced(&self, step: &K::Step) -> Option<Tuned> {
        forced::<K::Config>()
            .filter(|config| self.accepts(step, config))
            .map(|config| tuned::<K>(step, config))
    }

    fn prepare(&self, step: &K::Step, tuned: &[Tuned]) -> Result<(), String> {
        let configs: Vec<K::Config> = tuned
            .iter()
            .filter_map(Tuned::launch::<K::Config>)
            .cloned()
            .collect();

        Kernel::prepare(self, step, &configs)
    }

    fn run(
        &self,
        step: &K::Step,
        tuned: Option<&Tuned>,
        buffers: &K::Buffers,
    ) -> Result<(), String> {
        let config = tuned.and_then(Tuned::launch::<K::Config>);
        Kernel::run(self, step, config, buffers)
    }
}

impl<S, B> fmt::Debug for dyn Runner<S, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
