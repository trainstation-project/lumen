use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::convert::{primitive, primitive_dict};
use crate::graph::{Graph, TensorType, Var};
use crate::tensor::python::{PyTensor, dtype_name, parse_dtype};

#[pyclass(name = "Graph", module = "lumen")]
#[derive(Default)]
pub(crate) struct PyGraph {
    pub(crate) inner: Graph,
}

#[pymethods]
impl PyGraph {
    /// An empty graph.
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Adds a graph input of `dtype` and `shape` and returns its value.
    fn input(&mut self, dtype: &str, shape: Vec<usize>) -> PyResult<Var> {
        Ok(self
            .inner
            .input(TensorType::new(parse_dtype(dtype)?, &shape)))
    }

    /// Appends primitive `name` (with `params`) applied to `inputs`, type-checking it, and returns its output.
    #[pyo3(signature = (name, inputs, params = None))]
    fn apply(
        &mut self,
        py: Python<'_>,
        name: &str,
        inputs: Vec<Var>,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Var> {
        let params = match params {
            Some(p) => p.clone(),
            None => PyDict::new(py),
        };

        let primitive = primitive(name, &params)?;

        self.inner
            .apply(primitive, &inputs)
            .map_err(PyValueError::new_err)
    }

    /// The `(dtype, shape)` of `var`, or an error if it is not a value of this graph.
    fn type_of(&self, var: Var) -> PyResult<(&'static str, Vec<usize>)> {
        if var >= self.inner.types.len() {
            return Err(PyValueError::new_err(format!(
                "%{var} is not a value of this graph"
            )));
        }

        let ty = self.inner.type_of(var);
        Ok((dtype_name(ty.dtype), ty.shape.clone()))
    }

    /// The graph's input values in order.
    fn inputs(&self) -> Vec<Var> {
        self.inner.inputs().to_vec()
    }

    /// The graph's output values in order.
    fn outputs(&self) -> Vec<Var> {
        self.inner.outputs().to_vec()
    }

    /// Drops nodes the outputs don't need; returns, for each old value, its new index if kept.
    fn prune(&mut self) -> Vec<Option<Var>> {
        let (pruned, map) = self.inner.prune();
        self.inner = pruned;
        map
    }

    /// Records `file:line` as the Python source of the node producing `var`.
    fn _set_source(&mut self, var: Var, file: String, line: u32) {
        let line = (crate::graph::intern(file), line);

        self.inner
            .set_sources(var, crate::graph::intern_lines(&[line]));
    }

    /// Sets whether nodes appended from now on compute gradients (autograd's backward pass).
    fn _set_backward(&mut self, backward: bool) {
        self.inner.set_backward(backward);
    }

    /// Sets the profiler scope (`(name, call)` ranges) attached to nodes appended from now on.
    fn _set_scope(&mut self, ranges: Vec<(String, u64)>) {
        let ranges: Vec<crate::graph::Range> = ranges
            .into_iter()
            .map(|(name, call)| crate::graph::Range {
                name: crate::graph::intern(name),
                call,
            })
            .collect();

        self.inner.set_scope(crate::graph::intern_scope(&ranges));
    }

    /// `(accumulation, cast, message)` for each dot or sum rounded to a narrow output that is later cast back up.
    fn precision_warnings(&self) -> Vec<(Var, Var, String)> {
        self.inner.precision_warnings()
    }

    /// Each node as a dict of its primitive, params, inputs, output, profiler scope and sources.
    fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .nodes()
            .iter()
            .map(|node| {
                let d = primitive_dict(py, &node.primitive)?;
                d.set_item("inputs", node.inputs.clone())?;
                d.set_item("output", node.output)?;
                d.set_item("scope", scope_names(node.scope))?;
                d.set_item("sources", node.sources.to_vec())?;
                Ok(d)
            })
            .collect()
    }

    /// Marks `outputs` as the graph's results.
    fn set_outputs(&mut self, outputs: Vec<Var>) -> PyResult<()> {
        self.inner
            .set_outputs(&outputs)
            .map_err(PyValueError::new_err)
    }

    /// Runs the graph on `inputs` with the reference CPU interpreter and returns its outputs.
    fn run(&self, inputs: Vec<PyRef<'_, PyTensor>>) -> PyResult<Vec<PyTensor>> {
        let inputs: Vec<_> = inputs.iter().map(|t| t.inner.clone()).collect();
        let outputs = crate::reference::run(&self.inner, &inputs).map_err(PyValueError::new_err)?;

        Ok(outputs.into_iter().map(PyTensor::wrap).collect())
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        self.__str__()
    }
}

/// The range names of a profiler scope, outermost first.
pub(crate) fn scope_names(scope: crate::graph::Scope) -> Vec<&'static str> {
    scope.iter().map(|r| r.name).collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGraph>()?;
    m.add("FUSION_SEPARATOR", crate::graph::FUSION_SEPARATOR)
}
