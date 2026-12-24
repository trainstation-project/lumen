use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate as core;
use crate::graph_compiler::config::PyCompilerConfig;

#[pyclass(name = "Config", module = "lumen")]
struct Config;

#[pymethods]
impl Config {
    #[getter]
    fn tpu_kind(&self) -> &'static str {
        core::device::tpu::chip::kind()
    }

    #[setter]
    fn set_tpu_kind(&self, kind: Option<&str>) {
        core::device::tpu::chip::set_kind(kind);
    }

    #[getter]
    fn compiler(&self) -> PyCompilerConfig {
        PyCompilerConfig
    }

    fn __repr__(&self) -> String {
        format!(
            "{}.config(tpu_kind='{}')",
            crate::LIBRARY_NAME,
            core::device::tpu::chip::kind()
        )
    }

    #[pyo3(signature = (**values))]
    fn patch<'py>(
        slf: &Bound<'py, Self>,
        values: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        patch(slf.as_any(), values)
    }
}

pub(crate) fn patch<'py>(
    target: &Bound<'py, PyAny>,
    values: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = target.py();

    let values = match values {
        Some(v) => v.clone(),
        None => PyDict::new(py),
    };

    py.import("lumen.config")?
        .getattr("Patch")?
        .call1((target, values))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Config>()?;
    m.add("config", Config)
}
