pub(crate) mod forced;
pub(crate) mod python;

pub(crate) use forced::forcing;

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, PoisonError};

use crate::codegen::kernel::Runner;
use crate::device::Device;
use crate::graph::Primitive;
use crate::plan::{DevicePlan, Step, StepBase, Tuned};
use crate::runtime::stream::hold;

pub(crate) trait Timer {
    type Step: Step + Clone;
    type Buffers;

    fn device(&self) -> Device;
    fn buffers(&self, step: &Self::Step) -> Result<Option<Self::Buffers>, String>;
    fn run(&self, buffers: &Self::Buffers, step: &Self::Step, rep: usize) -> Result<(), String>;
}

fn time<T: Timer>(
    timer: &T,
    buffers: &T::Buffers,
    step: &T::Step,
    reps: usize,
) -> Result<f64, String> {
    for rep in 0..WARMUP_RUNS {
        timer.run(buffers, step, rep)?;
    }

    let device = timer.device();
    device.check()?;
    let mut start = device.backend().event(device.index(), true)?;
    let mut end = device.backend().event(device.index(), true)?;
    // Stall the queue while enqueuing so the timed runs execute back to back between the events.
    let held = hold(device)?;
    start.record()?;

    for rep in 0..reps {
        timer.run(buffers, step, rep)?;
    }

    end.record()?;
    drop(held);
    end.synchronize()?;
    Ok(start.elapsed_time(end.as_ref())? / 1e3 / reps as f64)
}

fn warm_up<T: Timer>(timer: &T, buffers: &T::Buffers, step: &T::Step) -> Result<(), String> {
    let mut elapsed = 0.0;

    while elapsed < WARMUP_SECONDS {
        elapsed += time(timer, buffers, step, TIMED_RUNS)? * TIMED_RUNS as f64;
    }

    Ok(())
}

pub(crate) struct Autotuner<T> {
    pub timer: T,
    pub autotune: bool,
}

const WARMUP_RUNS: usize = 5;
const TIMED_RUNS: usize = 10;
/// Warmup duration so the GPU reaches sustained clocks before timing (as in QuACK).
const WARMUP_SECONDS: f64 = 0.2;

fn key(step: &StepBase) -> String {
    let name = match &step.primitive {
        Primitive::Fusion { name, .. } => name.clone(),
        p => p.to_string(),
    };

    let types: Vec<String> = step.inputs.iter().map(|(_, ty)| ty.to_string()).collect();
    format!(
        "{name} {} {:?} -> {}",
        types.join(" "),
        step.views,
        step.output.1
    )
}

static PICKS: LazyLock<Mutex<HashMap<String, usize>>> = LazyLock::new(Default::default);

fn pick(family: &str, device: Device, step: &StepBase) -> String {
    let types: Vec<String> = step.inputs.iter().map(|(_, ty)| ty.to_string()).collect();

    format!(
        "{family} {device} {} {} {:?} -> {}",
        step.primitive,
        types.join(" "),
        step.views,
        step.output.1
    )
}

pub(crate) trait KernelStep: Sized {
    type Buffers;

    fn kernel(&self) -> &dyn Runner<Self, Self::Buffers>;

    fn kernel_name(&self) -> &'static str {
        self.kernel().name()
    }

    fn candidates(&self) -> Vec<Tuned> {
        self.kernel().candidates(self)
    }

    fn forced(&self) -> Option<Tuned> {
        self.kernel().forced(self)
    }

    fn prepare(&self, tuned: &[Tuned]) -> Result<(), String> {
        self.kernel().prepare(self, tuned)
    }
}

impl<T: Timer> Autotuner<T> {
    pub(crate) fn tune_steps(&self, plan: &mut DevicePlan<T::Step>) -> Result<(), String>
    where
        T::Step: KernelStep,
    {
        crate::profiler::untraced(|| {
            for step in plan.steps_mut() {
                if let Some(tuned) = step.forced() {
                    step.prepare(std::slice::from_ref(&tuned))?;
                    step.tuned = Some(tuned);
                }
            }

            if !self.autotune {
                return Ok(());
            }

            let jobs = self.jobs(plan, |step| match step.tuned.is_some() {
                true => Vec::new(),
                false => step.candidates(),
            });

            for (steps, candidates) in &jobs {
                plan.steps()[steps[0]].prepare(candidates)?;
            }

            self.time(plan, jobs, |step| step.kernel_name().to_owned())
        })
    }

    fn jobs(
        &self,
        plan: &DevicePlan<T::Step>,
        mut candidates: impl FnMut(&T::Step) -> Vec<Tuned>,
    ) -> Vec<(Vec<usize>, Vec<Tuned>)> {
        let mut same: HashMap<String, usize> = HashMap::new();
        let mut jobs: Vec<(Vec<usize>, Vec<Tuned>)> = Vec::new();

        for (i, step) in plan.steps().iter().enumerate() {
            if let Some(&job) = same.get(&key(step)) {
                jobs[job].0.push(i);
                continue;
            }

            let candidates = candidates(step);

            if !candidates.is_empty() {
                same.insert(key(step), jobs.len());
                jobs.push((vec![i], candidates));
            }
        }

        jobs
    }

    fn time(
        &self,
        plan: &mut DevicePlan<T::Step>,
        jobs: Vec<(Vec<usize>, Vec<Tuned>)>,
        family: impl Fn(&T::Step) -> String,
    ) -> Result<(), String> {
        let picks = || PICKS.lock().unwrap_or_else(PoisonError::into_inner);

        for (steps, candidates) in jobs {
            let picked = pick(
                &family(&plan.steps()[steps[0]]),
                self.timer.device(),
                &plan.steps()[steps[0]],
            );

            if let Some(&k) = picks().get(&picked).filter(|&&k| k < candidates.len()) {
                for i in steps {
                    plan.steps_mut()[i].tuned = Some(candidates[k].clone());
                }

                continue;
            }

            let mut trial = plan.steps()[steps[0]].clone();

            let Some(buffers) = self.timer.buffers(&trial)? else {
                continue;
            };

            // A lone candidate has nothing to be timed against: one run checks that it works.
            if let [only] = &candidates[..] {
                trial.tuned = Some(only.clone());

                if time(&self.timer, &buffers, &trial, 1).is_ok() {
                    picks().insert(picked, 0);

                    for i in steps {
                        plan.steps_mut()[i].tuned = Some(only.clone());
                    }
                }

                continue;
            }

            eprintln!(
                "{}: autotuning {} ({}) on {}: {} candidates",
                crate::LIBRARY_NAME,
                trial.label,
                key(&trial),
                self.timer.device(),
                candidates.len()
            );

            // Compile all candidates before timing: compiling idles the GPU back to base clocks.
            let runs: Vec<bool> = candidates
                .iter()
                .map(|candidate| {
                    trial.tuned = Some(candidate.clone());
                    self.timer.run(&buffers, &trial, 0).is_ok()
                })
                .collect();

            if let Some(k) = runs.iter().position(|&ran| ran) {
                trial.tuned = Some(candidates[k].clone());
                warm_up(&self.timer, &buffers, &trial).ok();
            }

            let seconds: Vec<f64> = candidates
                .iter()
                .zip(&runs)
                .map(|(candidate, &ran)| {
                    trial.tuned = Some(candidate.clone());

                    match ran {
                        true => {
                            time(&self.timer, &buffers, &trial, TIMED_RUNS).unwrap_or(f64::INFINITY)
                        }
                        false => f64::INFINITY,
                    }
                })
                .collect();

            let fastest = (0..seconds.len()).min_by(|&a, &b| seconds[a].total_cmp(&seconds[b]));

            let Some(k) = fastest.filter(|&k| seconds[k].is_finite()) else {
                eprintln!(
                    "{}: autotuning {}: no candidate ran",
                    crate::LIBRARY_NAME,
                    trial.label
                );

                continue;
            };

            eprintln!(
                "{}: autotuned {}: candidate {} of {}, {:.1} us",
                crate::LIBRARY_NAME,
                trial.label,
                k + 1,
                candidates.len(),
                seconds[k] * 1e6
            );

            picks().insert(picked, k);

            for i in steps {
                plan.steps_mut()[i].tuned = Some(candidates[k].clone());
            }
        }

        Ok(())
    }
}
