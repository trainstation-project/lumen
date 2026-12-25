//! `Builder`: the derivative's nodes appended to the traced graph, with the primitives the rules build from.

use std::collections::HashMap;

use crate::graph::{Graph, Node, Primitive, Reduction, TensorType, Var};
use crate::{DType, Scalar};

/// An autograd failure, raised in Python as the exception its kind names.
#[derive(Debug)]
pub(crate) enum Error {
    /// A primitive or op autograd cannot differentiate (`NotImplementedError`).
    NotImplemented(String),
    /// A node that does not type-check, or a bad argument (`ValueError`).
    Value(String),
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Error::Value(message)
    }
}

/// The node producing each value, by index into the graph's nodes, kept current as nodes are appended.
#[derive(Default)]
pub(crate) struct Producers {
    at: HashMap<Var, usize>,
    seen: usize,
}

impl Producers {
    /// Indexes the nodes appended to `graph` since the last call.
    pub(crate) fn sync(&mut self, graph: &Graph) {
        for (i, node) in graph.nodes.iter().enumerate().skip(self.seen) {
            self.at.insert(node.output, i);
        }

        self.seen = graph.nodes.len();
    }

    /// The node producing `v` in `graph`, or `None` for an input.
    pub(crate) fn of<'g>(&self, graph: &'g Graph, v: Var) -> Option<&'g Node> {
        self.at.get(&v).map(|&i| &graph.nodes[i])
    }
}

/// Appends nodes to a graph for autograd, recording each value it makes.
pub(crate) struct Builder<'a> {
    pub(crate) graph: &'a mut Graph,
    pub(crate) producers: &'a mut Producers,
    pub(crate) made: &'a mut Vec<Var>,
}

impl Builder<'_> {
    /// Appends `primitive` applied to `inputs` and returns its value.
    pub(crate) fn apply(&mut self, primitive: Primitive, inputs: &[Var]) -> Result<Var, Error> {
        let v = self.graph.apply(primitive, inputs)?;
        self.producers.sync(self.graph);
        self.made.push(v);
        Ok(v)
    }

    /// The type of `v`.
    pub(crate) fn ty(&self, v: Var) -> &TensorType {
        self.graph.type_of(v)
    }

    /// The dtype of `v`.
    pub(crate) fn dtype(&self, v: Var) -> DType {
        self.ty(v).dtype
    }

    /// The shape of `v`.
    pub(crate) fn shape(&self, v: Var) -> Vec<usize> {
        self.ty(v).shape.clone()
    }

    /// The node producing `v`, or `None` for an input.
    pub(crate) fn producer(&self, v: Var) -> Option<&Node> {
        self.producers.of(self.graph, v)
    }

    /// `x + y`.
    pub(crate) fn add(&mut self, x: Var, y: Var) -> Result<Var, Error> {
        self.apply(Primitive::Add, &[x, y])
    }

    /// `x - y`.
    pub(crate) fn sub(&mut self, x: Var, y: Var) -> Result<Var, Error> {
        self.apply(Primitive::Sub, &[x, y])
    }

    /// `x * y`.
    pub(crate) fn mul(&mut self, x: Var, y: Var) -> Result<Var, Error> {
        self.apply(Primitive::Mul, &[x, y])
    }

    /// `x / y`.
    pub(crate) fn div(&mut self, x: Var, y: Var) -> Result<Var, Error> {
        self.apply(Primitive::Div, &[x, y])
    }

    /// `-x`.
    pub(crate) fn neg(&mut self, x: Var) -> Result<Var, Error> {
        self.apply(Primitive::Neg, &[x])
    }

    /// `x == y`.
    pub(crate) fn eq(&mut self, x: Var, y: Var) -> Result<Var, Error> {
        self.apply(Primitive::Eq, &[x, y])
    }

    /// `x < y`.
    pub(crate) fn lt(&mut self, x: Var, y: Var) -> Result<Var, Error> {
        self.apply(Primitive::Lt, &[x, y])
    }

    /// `on_true` where `pred`, else `on_false`.
    pub(crate) fn select(&mut self, pred: Var, on_true: Var, on_false: Var) -> Result<Var, Error> {
        self.apply(Primitive::Select, &[pred, on_true, on_false])
    }

    /// `x` converted to `dtype`.
    pub(crate) fn cast(&mut self, x: Var, dtype: DType) -> Result<Var, Error> {
        self.apply(Primitive::Cast { new_dtype: dtype }, &[x])
    }

    /// `x` in `dtype`: itself when it already is, else cast.
    pub(crate) fn to(&mut self, x: Var, dtype: DType) -> Result<Var, Error> {
        match self.dtype(x) == dtype {
            true => Ok(x),
            false => self.cast(x, dtype),
        }
    }

    /// A `dtype` tensor of `shape` filled with `value`.
    pub(crate) fn full(
        &mut self,
        shape: &[usize],
        value: Scalar,
        dtype: DType,
    ) -> Result<Var, Error> {
        let full = Primitive::Full {
            shape: shape.to_vec(),
            fill_value: value,
            dtype,
        };

        self.apply(full, &[])
    }

    /// A tensor of `like`'s type filled with `value`: a float for float types, else an integer.
    pub(crate) fn full_like(&mut self, like: Var, value: f64) -> Result<Var, Error> {
        let (dtype, shape) = (self.dtype(like), self.shape(like));
        self.full(&shape, fill(dtype, value), dtype)
    }

    /// Index along `dimension` of a `dtype` tensor of `shape`.
    pub(crate) fn iota(
        &mut self,
        dtype: DType,
        shape: &[usize],
        dimension: usize,
    ) -> Result<Var, Error> {
        let iota = Primitive::Iota {
            dtype,
            shape: shape.to_vec(),
            dimension,
        };

        self.apply(iota, &[])
    }

    /// `x` reshaped to `shape`.
    pub(crate) fn reshape(&mut self, x: Var, shape: &[usize]) -> Result<Var, Error> {
        let reshape = Primitive::Reshape {
            new_sizes: shape.to_vec(),
        };

        self.apply(reshape, &[x])
    }

    /// `x`'s dimensions permuted by `permutation`.
    pub(crate) fn transpose(&mut self, x: Var, permutation: &[usize]) -> Result<Var, Error> {
        let transpose = Primitive::Transpose {
            permutation: permutation.to_vec(),
        };

        self.apply(transpose, &[x])
    }

    /// `x` broadcast to `shape`, its dimensions placed at `dims`.
    pub(crate) fn broadcast_in_dim(
        &mut self,
        x: Var,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<Var, Error> {
        let broadcast = Primitive::BroadcastInDim {
            shape: shape.to_vec(),
            broadcast_dimensions: dims.to_vec(),
        };

        self.apply(broadcast, &[x])
    }

    /// `x` summed over `axes`, accumulating in `accum_dtype`.
    pub(crate) fn reduce_sum(
        &mut self,
        x: Var,
        axes: &[usize],
        accum_dtype: DType,
    ) -> Result<Var, Error> {
        let sum = Primitive::ReduceSum {
            axes: axes.to_vec(),
            accum_dtype,
        };

        self.apply(sum, &[x])
    }

    /// The static slice `[start, limit)` of `x`.
    pub(crate) fn slice(&mut self, x: Var, start: &[usize], limit: &[usize]) -> Result<Var, Error> {
        let slice = Primitive::Slice {
            start_indices: start.to_vec(),
            limit_indices: limit.to_vec(),
            view: false,
        };

        self.apply(slice, &[x])
    }

    /// `operands` joined along `dimension`.
    pub(crate) fn concatenate(&mut self, operands: &[Var], dimension: usize) -> Result<Var, Error> {
        let concatenate = Primitive::Concatenate {
            dimension,
            in_place: false,
        };

        self.apply(concatenate, operands)
    }

    /// The block of `sizes` of `x` at runtime start `indices`.
    pub(crate) fn dynamic_slice(
        &mut self,
        x: Var,
        indices: &[Var],
        sizes: &[usize],
    ) -> Result<Var, Error> {
        let slice = Primitive::DynamicSlice {
            slice_sizes: sizes.to_vec(),
        };

        self.apply(slice, &[&[x], indices].concat())
    }

    /// `x` with `update` written at runtime start `indices`.
    pub(crate) fn dynamic_update_slice(
        &mut self,
        x: Var,
        update: Var,
        indices: &[Var],
    ) -> Result<Var, Error> {
        self.apply(
            Primitive::DynamicUpdateSlice,
            &[&[x, update], indices].concat(),
        )
    }

    /// The entries of `x` at `indices` along `axis`.
    pub(crate) fn gather(&mut self, x: Var, indices: Var, axis: usize) -> Result<Var, Error> {
        self.apply(Primitive::Gather { axis }, &[x, indices])
    }

    /// `updates` added into `x` at `indices` along `axis`.
    pub(crate) fn scatter_add(
        &mut self,
        x: Var,
        indices: Var,
        updates: Var,
        axis: usize,
    ) -> Result<Var, Error> {
        self.apply(Primitive::ScatterAdd { axis }, &[x, indices, updates])
    }

    /// The entries of `x` along `axis` at `indices` of its rank.
    pub(crate) fn take_along_axis(
        &mut self,
        x: Var,
        indices: Var,
        axis: usize,
    ) -> Result<Var, Error> {
        self.apply(Primitive::TakeAlongAxis { axis }, &[x, indices])
    }

    /// `x`, once the collective producing it has finished.
    pub(crate) fn device_wait(&mut self, x: Var) -> Result<Var, Error> {
        self.apply(Primitive::DeviceWait, &[x])
    }

    /// `x` combined across `ranks` with `op`, waited for.
    pub(crate) fn all_reduce(
        &mut self,
        x: Var,
        op: Reduction,
        ranks: &[usize],
    ) -> Result<Var, Error> {
        let reduce = Primitive::AllReduce {
            op,
            ranks: ranks.to_vec(),
        };

        let v = self.apply(reduce, &[x])?;
        self.device_wait(v)
    }

    /// `dot_general` of `lhs` and `rhs` accumulated in `accum_dtype`, then cast to `output_dtype` (the operands' or
    /// `accum_dtype`) if it differs.
    pub(crate) fn dot(
        &mut self,
        lhs: Var,
        rhs: Var,
        dims: Dims<'_>,
        accum_dtype: DType,
        output_dtype: DType,
    ) -> Result<Var, Error> {
        let (l, r) = (self.dtype(lhs), self.dtype(rhs));

        if ![l, r, accum_dtype].contains(&output_dtype) {
            return Err(Error::Value(format!(
                "dot_general: outputs the operands' dtype or accum_dtype ({}): got output_dtype {} for {}",
                accum_dtype.full_name(),
                output_dtype.full_name(),
                l.full_name()
            )));
        }

        let ((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch)) = dims;

        let dot = Primitive::DotGeneral {
            lhs_contracting: lhs_contracting.to_vec(),
            rhs_contracting: rhs_contracting.to_vec(),
            lhs_batch: lhs_batch.to_vec(),
            rhs_batch: rhs_batch.to_vec(),
            accum_dtype,
            output_dtype: accum_dtype,
        };

        let out = self.apply(dot, &[lhs, rhs])?;
        self.to(out, output_dtype)
    }
}

/// A dot's dimension numbers: `((lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch))`.
pub(crate) type Dims<'a> = ((&'a [usize], &'a [usize]), (&'a [usize], &'a [usize]));

/// `value` as a fill of a `dtype` tensor: a float for float dtypes, else an integer.
pub(crate) fn fill(dtype: DType, value: f64) -> Scalar {
    match dtype.is_float() {
        true => Scalar::Float(value),
        false => Scalar::Int(value as i64),
    }
}

/// The dtype a matmul or sum of `dtype` accumulates in: float32 for floats narrower than it, else its own.
pub(crate) fn accum_dtype(dtype: DType) -> DType {
    match dtype.is_float() && dtype != DType::F64 {
        true => DType::F32,
        false => dtype,
    }
}
