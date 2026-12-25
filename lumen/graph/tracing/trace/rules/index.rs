use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PySlice, PyTuple};

use super::shape::{Start, ViewOp, dim, reshape, slice, view, with_names};
use super::{Any, emit, names_module};
use crate::graph::Primitive;
use crate::graph::tracing::prims;
use crate::graph::tracing::trace::tensor::{T, TracedTensor, names, shape};

/// `x`'s entries along `axis` that `indices` pick (`prims.gather`).
fn gather<'py>(x: &T<'py>, indices: &T<'py>, axis: usize) -> PyResult<T<'py>> {
    emit(x.py(), Primitive::Gather { axis }, &[x, indices])
}

/// Whether `k` is an int index (not a bool).
fn is_int(k: &Any<'_>) -> bool {
    k.is_instance_of::<PyInt>() && !k.is_instance_of::<PyBool>()
}

/// Basic indexing of `x`: integers, unit-step slices and one `...`; a tensor of indices into the first dimension
/// (a gather); a dict indexes by name.
pub(crate) fn index<'py>(x: &T<'py>, key: Any<'py>) -> PyResult<T<'py>> {
    let py = x.py();

    if let Ok(ids) = key.cast::<TracedTensor>() {
        return gather(x, ids, 0);
    }

    if let Ok(selection) = key.cast::<PyDict>() {
        return by_name(x, selection);
    }

    let key: Vec<Any<'py>> = match key.cast::<PyTuple>() {
        Ok(t) => t.iter().collect(),
        Err(_) => vec![key],
    };

    let own = shape(x);
    let ellipsis = py.Ellipsis();
    let ellipses: Vec<usize> = (0..key.len()).filter(|&i| key[i].is(&ellipsis)).collect();

    if ellipses.len() > 1 {
        return Err(PyIndexError::new_err(
            "an index can only have a single ellipsis ('...')",
        ));
    }

    if key.len() - ellipses.len() > own.len() {
        return Err(PyIndexError::new_err(format!(
            "too many indices for tensor of dimension {}",
            own.len()
        )));
    }

    // Expand the one `...` into full slices so the key has one entry per dimension.
    let at = ellipses.first().copied().unwrap_or(key.len());
    let fill = own.len() - (key.len() - ellipses.len());

    let key: Vec<Any<'py>> = key[..at]
        .iter()
        .cloned()
        .chain(std::iter::repeat_n(PySlice::full(py).into_any(), fill))
        .chain(key[at + ellipses.len()..].iter().cloned())
        .collect();

    let (mut starts, mut limits, mut kept) = (Vec::new(), Vec::new(), Vec::new());

    for (d, (k, &n)) in key.iter().zip(&own).enumerate() {
        if let Ok(s) = k.cast::<PySlice>() {
            let i = s.indices(n as isize)?;

            if i.step != 1 {
                return Err(PyNotImplementedError::new_err(
                    "slices with steps other than 1 are not supported",
                ));
            }

            let (start, limit) = (i.start as usize, i.start.max(i.stop) as usize);
            starts.push(start);
            limits.push(limit);
            kept.push(limit - start);
        } else if is_int(k) {
            let (i, n) = (k.extract::<i64>()?, n as i64);

            if !(-n <= i && i < n) {
                return Err(PyIndexError::new_err(format!(
                    "index {i} is out of bounds for dimension {d} with size {n}"
                )));
            }

            starts.push(i.rem_euclid(n) as usize);
            limits.push(i.rem_euclid(n) as usize + 1);
        } else {
            return Err(PyTypeError::new_err(format!(
                "indices must be integers, slices or '...', got {}",
                k.get_type().name()?
            )));
        }
    }

    let out = slice(x, starts, limits)?;

    // Integer indices kept their dimension as size 1 in the slice; reshape drops them.
    if kept == shape(&out) {
        return Ok(out);
    }

    let out = reshape(&out, kept.iter().map(|&n| n as i64).collect())?;
    let own_names = names(x);

    if own_names.is_none() {
        return Ok(out);
    }

    let kept_names: Vec<Any<'py>> = own_names
        .try_iter()?
        .zip(&key)
        .filter(|(_, k)| k.cast::<PySlice>().is_ok())
        .map(|(n, _)| n)
        .collect::<PyResult<_>>()?;

    with_names(out, PyTuple::new(py, kept_names)?.into_any(), Some(x))
}

/// `x` indexed by name: each axis of `selection` takes an int (dropped), a unit-step slice (kept, narrowed), or a
/// named tensor of indices (a gather: the axis replaced by the indices' axes).
fn by_name<'py>(x: &T<'py>, selection: &Bound<'py, PyDict>) -> PyResult<T<'py>> {
    let py = x.py();
    let own_names = names(x);
    let names_mod = names_module(py)?;

    for n in selection.keys() {
        names_mod.call_method1("position", (&own_names, n, "indexing by name"))?;
    }

    let (mut key, mut gathers) = (Vec::new(), Vec::new());
    let full = PySlice::full(py).into_any();

    for n in own_names.try_iter()? {
        let n = n?;
        let k = selection.get_item(&n)?.unwrap_or_else(|| full.clone());

        if let Ok(ids) = k.cast::<TracedTensor>() {
            if names(ids).is_none() && !shape(ids).is_empty() {
                return Err(PyTypeError::new_err(format!(
                    "indexing by name: the indices for axis {} need names (rename)",
                    n.repr()?
                )));
            }

            gathers.push((n, ids.clone()));
            key.push(full.clone());
            continue;
        }

        if !(is_int(&k) || k.cast::<PySlice>().is_ok()) {
            return Err(PyTypeError::new_err(format!(
                "indexing by name: axis {} takes an int, a slice or a tensor of indices, got {}",
                n.repr()?,
                k.repr()?
            )));
        }

        key.push(k);
    }

    let mut out = index(x, PyTuple::new(py, key)?.into_any())?;

    for (n, ids) in gathers {
        let out_names = names(&out);
        let mut clash = Vec::new();

        if !names(&ids).is_none() {
            for m in names(&ids).try_iter()? {
                let m = m?;

                if out_names.contains(&m)? && !m.eq(&n)? {
                    clash.push(m);
                }
            }
        }

        if !clash.is_empty() {
            return Err(PyValueError::new_err(format!(
                "indexing by name: the indices' axes {} are already axes of the tensor indexed",
                PyList::new(py, clash)?.repr()?
            )));
        }

        let axis: usize = out_names.call_method1("index", (&n,))?.extract()?;
        out = gather(&out, &ids, axis)?;
    }

    Ok(out)
}

/// The `length` elements of dimension `d` of `x` from `start`: an int, or a 0-d integer tensor read when it runs.
pub(crate) fn narrow<'py>(
    x: &T<'py>,
    d: usize,
    start: Any<'py>,
    length: usize,
) -> PyResult<T<'py>> {
    let py = x.py();
    let own = shape(x);
    let n = own[d];

    if let Ok(t) = start.cast::<TracedTensor>() {
        let mut starts: Vec<Start> = (0..own.len()).map(|_| Start::Int(0)).collect();
        let mut sizes = own.clone();
        starts[d] = Start::Tensor(t.clone().unbind());
        sizes[d] = length;

        let objects: Vec<Any<'py>> = (0..own.len())
            .map(|i| match i == d {
                true => Ok(start.clone()),
                false => Ok(0i64.into_pyobject(py)?.into_any()),
            })
            .collect::<PyResult<_>>()?;

        let out = prims::dynamic_slice(
            x.clone().into_any(),
            PyList::new(py, objects)?.into_any(),
            PyTuple::new(py, &sizes)?.into_any(),
        )?
        .cast_into()?;

        return view(x, out, ViewOp::DynamicSlice(starts, sizes));
    }

    let start: i64 = start.extract()?;
    let start = if start < 0 { start + n as i64 } else { start };

    if start < 0 || start as usize + length > n {
        return Err(PyIndexError::new_err(format!(
            "narrow: [{start}, {}) is not within dimension {d} of size {n}",
            start + length as i64
        )));
    }

    let mut starts = vec![0; own.len()];
    let mut limits = own.clone();
    starts[d] = start as usize;
    limits[d] = start as usize + length;
    slice(x, starts, limits)
}

/// Pieces of `x` along `dim`: of `split_size_or_sections` elements each (the last may be smaller), or of the given
/// sizes.
pub(crate) fn split<'py>(
    x: &T<'py>,
    split_size_or_sections: &Any<'py>,
    dim: &Any<'py>,
) -> PyResult<Vec<T<'py>>> {
    let py = x.py();
    let own = shape(x);
    let d = self::dim(dim, own.len(), &names(x))?;
    let n = own[d] as i64;

    let sizes: Vec<i64> = match split_size_or_sections.is_instance_of::<PyInt>() {
        true => {
            let size: i64 = split_size_or_sections.extract()?;

            if size <= 0 {
                return Err(PyRuntimeError::new_err(format!(
                    "split expects split_size be positive, but got split_size={size}"
                )));
            }

            let sizes: Vec<i64> = (0..n)
                .step_by(size as usize)
                .map(|s| size.min(n - s))
                .collect();

            match sizes.is_empty() {
                true => vec![0],
                false => sizes,
            }
        }
        false => {
            let sizes: Vec<i64> = split_size_or_sections.extract()?;

            if sizes.iter().sum::<i64>() != n {
                return Err(PyRuntimeError::new_err(format!(
                    "split_with_sizes expects split_sizes to sum exactly to {n} (input tensor's size at dimension {d}), but got split_sizes={sizes:?}"
                )));
            }

            sizes
        }
    };

    let mut pieces = Vec::new();
    let mut start = 0i64;

    for size in sizes {
        pieces.push(narrow(
            x,
            d,
            start.into_pyobject(py)?.into_any(),
            size as usize,
        )?);
        start += size;
    }

    Ok(pieces)
}

/// Up to `chunks` equal pieces of `x` along `dim` (torch: each `ceil(size / chunks)` elements, the last possibly
/// smaller).
pub(crate) fn chunk<'py>(x: &T<'py>, chunks: i64, dim: &Any<'py>) -> PyResult<Vec<T<'py>>> {
    if chunks <= 0 {
        return Err(PyRuntimeError::new_err(format!(
            "chunk expects `chunks` to be greater than 0, got: {chunks}"
        )));
    }

    let own = shape(x);
    let n = own[self::dim(dim, own.len(), &names(x))?] as i64;
    let size = (-(-n).div_euclid(chunks)).max(1);
    split(x, &size.into_pyobject(x.py())?.into_any(), dim)
}
