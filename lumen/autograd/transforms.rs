use std::collections::{HashMap, HashSet};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use super::build::{Builder, Error, Producers};
use super::rules::{self, Operand};
use crate::graph::ir::python::PyGraph;
use crate::graph::{Range, Scope, Var, intern, intern_scope};

/// Name of a `Function` call's entry on a tape (`lumen.autograd.function._FUNCTION`).
const FUNCTION: &str = "autograd.Function";

/// A recorded node: a primitive applied in the graph (by its output), or a `Function` call.
pub(crate) enum Entry {
    Node(Var),
    Function {
        params: Py<PyDict>,
        inputs: Vec<Var>,
        outputs: Vec<Var>,
    },
}

impl Entry {
    /// Reads a tape entry `(name, inputs, params, out)`.
    pub(crate) fn of(entry: &Bound<'_, PyAny>) -> PyResult<Self> {
        let name: String = entry.get_item(0)?.extract()?;

        match name == FUNCTION {
            true => Ok(Entry::Function {
                params: entry.get_item(2)?.cast_into::<PyDict>()?.unbind(),
                inputs: entry.get_item(1)?.extract()?,
                outputs: entry.get_item(3)?.extract()?,
            }),
            false => Ok(Entry::Node(entry.get_item(3)?.extract()?)),
        }
    }

    /// The value whose scope the entry's derivative takes: its output, a `Function`'s first.
    fn forward(&self) -> Var {
        match self {
            Entry::Node(v) => *v,
            Entry::Function { outputs, .. } => outputs[0],
        }
    }
}

/// The linear program at the primals: its nodes in order and the values that depend on the seeds.
pub(crate) struct Linear {
    pub(crate) entries: Vec<Entry>,
    pub(crate) vars: HashSet<Var>,
}

/// The traced graph as autograd appends to it: the nodes it made, handed to the Python tracer before any Python
/// runs and when it is done, so the tracer's tapes, producers, sources and scopes stay in order.
pub(crate) struct Tracer<'py> {
    py: Python<'py>,
    graph: Py<PyGraph>,
    producers: Producers,
    made: Vec<Var>,
    flushed: usize,
}

impl<'py> Tracer<'py> {
    /// A tracer appending to `graph`.
    pub(crate) fn new(py: Python<'py>, graph: Py<PyGraph>) -> Self {
        let mut producers = Producers::default();
        producers.sync(&graph.borrow(py).inner);

        Tracer {
            py,
            graph,
            producers,
            made: Vec::new(),
            flushed: 0,
        }
    }

    /// Runs `f` on a builder over the graph.
    pub(crate) fn build<R>(
        &mut self,
        f: impl FnOnce(&mut Builder) -> Result<R, Error>,
    ) -> PyResult<R> {
        let mut graph = self.graph.borrow_mut(self.py);
        self.producers.sync(&graph.inner);

        let mut b = Builder {
            graph: &mut graph.inner,
            producers: &mut self.producers,
            made: &mut self.made,
        };

        f(&mut b).map_err(raised)
    }

    /// The graph's current scope.
    fn scope(&self) -> Scope {
        self.graph.borrow(self.py).inner.scope
    }

    /// Stamps `scope` on the nodes appended from now on.
    fn set_scope(&self, scope: Scope) {
        self.graph.borrow_mut(self.py).inner.set_scope(scope);
    }

    /// The scope `v`'s node was traced in (empty for an input).
    fn scope_of(&self, v: Var) -> Scope {
        let graph = self.graph.borrow(self.py);
        self.producers.of(&graph.inner, v).map_or(&[], |n| n.scope)
    }

    /// The scope of `v`'s derivative: `base`, then each range `v` was traced in as `name (backward)` (one backward
    /// range per forward call).
    fn backward_scope(&self, v: Var, base: Scope) -> Scope {
        let ranges: Vec<Range> = base
            .iter()
            .copied()
            .chain(self.scope_of(v).iter().map(|r| Range {
                name: intern(format!("{} (backward)", r.name)),
                call: r.call,
            }))
            .collect();

        intern_scope(&ranges)
    }

    /// Hands the nodes made since the last flush to the Python tracer (`tracer._recorded`), and makes the Python
    /// tracer's scope `scope`, before Python code runs.
    pub(crate) fn flush(&mut self) -> PyResult<()> {
        let entries = PyList::empty(self.py);

        {
            let graph = self.graph.borrow(self.py);

            for &v in &self.made[self.flushed..] {
                let node = self
                    .producers
                    .of(&graph.inner, v)
                    .expect("a node autograd made");
                let params = crate::graph::ir::convert::params_of(self.py, &node.primitive)?;
                let scope: Vec<(&str, u64)> = node.scope.iter().map(|r| (r.name, r.call)).collect();
                entries.append((node.primitive.name(), node.inputs.clone(), params, v, scope))?;
            }
        }

        self.flushed = self.made.len();

        if !entries.is_empty() {
            tracer(self.py)?.call_method1("_recorded", (entries,))?;
        }

        Ok(())
    }

    /// Calls `f`, Python code appending to the graph in `scope`, after handing over the nodes made so far.
    fn python<R>(
        &mut self,
        scope: Scope,
        f: impl FnOnce(&Bound<'py, PyModule>) -> PyResult<R>,
    ) -> PyResult<R> {
        self.flush()?;
        let ranges: Vec<(&str, u64)> = scope.iter().map(|r| (r.name, r.call)).collect();
        let tracer = tracer(self.py)?;
        let saved = tracer.call_method1("_set_scope", (ranges,))?;
        let out = f(&function(self.py)?);
        tracer.call_method1("_set_scope", (saved,))?;
        self.set_scope(scope);
        out
    }
}

/// The tracer module, `lumen.graph.tracing.tracer`.
fn tracer(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("lumen.graph.tracing.tracer")
}

/// `lumen.autograd.function`, where `Function` nodes' Python side lives.
fn function(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("lumen.autograd.function")
}

/// An autograd error as the Python exception its kind names.
pub(crate) fn raised(e: Error) -> PyErr {
    use pyo3::exceptions::{PyNotImplementedError, PyValueError};

    match e {
        Error::NotImplemented(m) => PyNotImplementedError::new_err(m),
        Error::Value(m) => PyValueError::new_err(m),
    }
}

/// Extends `tangents` (value -> its tangent) with the tangent of each of `tape`'s nodes. When `linear` is given,
/// a `Function`'s tangents are placeholders, the outputs of one linear node its `backward` transposes, and every
/// node made is logged to `linear` in order (`linearize`).
pub(crate) fn jvp_tape(
    t: &mut Tracer,
    tape: &[Entry],
    tangents: &mut HashMap<Var, Var>,
    mut linear: Option<&mut Vec<Entry>>,
) -> PyResult<()> {
    let base = t.scope();

    for entry in tape {
        let scope = match linear {
            Some(_) => t.backward_scope(entry.forward(), base),
            None => base,
        };

        t.set_scope(scope);
        let logged = t.made.len();

        match entry {
            Entry::Function {
                params,
                inputs,
                outputs,
            } => {
                let ts: Vec<Option<Var>> =
                    inputs.iter().map(|v| tangents.get(v).copied()).collect();

                if ts.iter().all(Option::is_none) {
                    continue;
                }

                match linear.as_deref_mut() {
                    Some(log) => {
                        let placeholders: Vec<Var> = outputs
                            .iter()
                            .map(|&o| t.build(|b| b.full_like(o, 0.0)))
                            .collect::<PyResult<_>>()?;

                        let (node, args): (Py<PyDict>, Vec<Var>) = t.python(scope, |f| {
                            f.call_method1("_linear_params", (params, ts.clone()))?
                                .extract()
                        })?;

                        tangents.extend(outputs.iter().copied().zip(placeholders.iter().copied()));
                        log.extend(t.made[logged..].iter().map(|&v| Entry::Node(v)));

                        log.push(Entry::Function {
                            params: node,
                            inputs: args,
                            outputs: placeholders,
                        });

                        continue;
                    }
                    None => {
                        let out: Vec<Option<Var>> = t.python(scope, |f| {
                            f.call_method1("_function_jvp", (params, ts.clone(), outputs.clone()))?
                                .extract()
                        })?;

                        for (&o, d) in outputs.iter().zip(out) {
                            if let Some(d) = d {
                                tangents.insert(o, d);
                            }
                        }
                    }
                }
            }
            Entry::Node(out) => {
                let (primitive, inputs, float) = {
                    let graph = t.graph.borrow(t.py);
                    let node = t
                        .producers
                        .of(&graph.inner, *out)
                        .expect("a tape node of the graph");
                    (
                        node.primitive.clone(),
                        node.inputs.clone(),
                        graph.inner.type_of(*out).dtype.is_float(),
                    )
                };

                let ts: Vec<Option<Var>> =
                    inputs.iter().map(|v| tangents.get(v).copied()).collect();

                if ts.iter().all(Option::is_none) || !float {
                    continue;
                }

                if let crate::graph::Primitive::CustomCall { label, .. } = primitive {
                    return Err(raised(Error::NotImplemented(format!(
                        "custom op {label} is not differentiable: its function is opaque"
                    ))));
                }

                if let Some(d) = t.build(|b| rules::jvp(b, &primitive, &inputs, &ts, *out))? {
                    tangents.insert(*out, d);
                }
            }
        }

        if let Some(log) = linear.as_deref_mut() {
            log.extend(t.made[logged..].iter().map(|&v| Entry::Node(v)));
        }
    }

    t.set_scope(base);
    t.flush()
}

/// The linear program of `tape` at the primals whose tangent seeds are `seeds` (primal -> seed placeholder), and
/// the tangent of every value (value -> tangent). Only the nodes depending on the seeds are kept.
pub(crate) fn linearize(
    t: &mut Tracer,
    tape: &[Entry],
    seeds: &HashMap<Var, Var>,
) -> PyResult<(Linear, HashMap<Var, Var>)> {
    let mut tangents = seeds.clone();
    let mut log = Vec::new();
    jvp_tape(t, tape, &mut tangents, Some(&mut log))?;
    let mut vars: HashSet<Var> = seeds.values().copied().collect();
    let mut entries = Vec::new();
    let graph = t.graph.borrow(t.py);

    for entry in log {
        let (inputs, outputs) = match &entry {
            Entry::Node(v) => {
                let node = t
                    .producers
                    .of(&graph.inner, *v)
                    .expect("a node autograd made");
                (node.inputs.clone(), vec![*v])
            }
            Entry::Function {
                inputs, outputs, ..
            } => (inputs.clone(), outputs.clone()),
        };

        if inputs.iter().any(|v| vars.contains(v)) {
            vars.extend(outputs);
            entries.push(entry);
        }
    }

    Ok((Linear { entries, vars }, tangents))
}

/// Extends `cts` (value -> cotangent) of the linear program's outputs to its inputs, each node's transpose applied
/// in reverse order (JAX's `backward_pass`); its nodes compute gradients (`Node::backward`).
pub(crate) fn backward_pass(
    t: &mut Tracer,
    linear: &Linear,
    cts: &mut HashMap<Var, Var>,
) -> PyResult<()> {
    let base = t.scope();
    let backward = t.graph.borrow(t.py).inner.backward;
    let set_backward = |t: &Tracer, on: bool| t.graph.borrow_mut(t.py).inner.set_backward(on);
    set_backward(t, true);

    for entry in linear.entries.iter().rev() {
        let made = t.scope_of(entry.forward());
        let scope = if made.is_empty() { base } else { made };
        t.set_scope(scope);

        match entry {
            Entry::Function {
                params, outputs, ..
            } => {
                let dict = PyDict::new(t.py);

                for (&v, &c) in cts.iter() {
                    dict.set_item(v, c)?;
                }

                t.python(scope, |f| {
                    f.call_method1("_function_transpose", (params, outputs.clone(), &dict))
                })?;
                set_backward(t, true);
                *cts = dict.extract()?;
            }
            Entry::Node(out) => {
                let Some(ct) = cts.remove(out) else { continue };

                let (primitive, inputs) = {
                    let graph = t.graph.borrow(t.py);
                    let node = t
                        .producers
                        .of(&graph.inner, *out)
                        .expect("a linear node of the graph");
                    (node.primitive.clone(), node.inputs.clone())
                };

                let operands: Vec<Operand> = inputs
                    .iter()
                    .map(|&v| match linear.vars.contains(&v) {
                        true => Operand::Linear(v),
                        false => Operand::Value(v),
                    })
                    .collect();

                t.build(|b| {
                    let given = rules::transpose(b, &primitive, ct, &operands)?;

                    for (&v, c) in inputs.iter().zip(given) {
                        if let Some(c) = c
                            && linear.vars.contains(&v)
                        {
                            let sum = match cts.get(&v) {
                                Some(&prev) => b.add(prev, c)?,
                                None => c,
                            };

                            cts.insert(v, sum);
                        }
                    }

                    Ok(())
                })?;
            }
        }
    }

    t.set_scope(base);
    set_backward(t, backward);
    t.flush()
}

/// Converts a Python dict of vars to a map.
pub(crate) fn vars(dict: &Bound<'_, PyDict>) -> PyResult<HashMap<Var, Var>> {
    dict.extract()
}

/// The tape's entries.
pub(crate) fn entries(tape: &Bound<'_, PyAny>) -> PyResult<Vec<Entry>> {
    tape.try_iter()?.map(|e| Entry::of(&e?)).collect()
}
