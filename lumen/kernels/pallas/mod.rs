//! Pallas TPU kernel IR: a [`Kernel`] built op by op (refs, DMAs, structured control flow) and
//! lowered to Mosaic by [`mosaic`].

use crate::DType;
use crate::graph::{Primitive, TensorType};

pub mod mosaic;
#[cfg(feature = "python")]
pub(crate) mod python;
#[cfg(test)]
mod tests;

/// Index of a kernel variable (value, ref or semaphore) in its type table.
pub type Var = usize;

/// Memory space of a ref.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Space {
    /// Unspecified memory (the TensorCore kernel's HBM operands).
    Any,
    /// High-bandwidth memory, explicitly (SparseCore operands).
    Hbm,
    /// Vector memory, local to a core.
    Vmem,
    /// Vector memory shared by a SparseCore's subcores.
    VmemShared,
    /// Scalar memory.
    Smem,
}

/// Type of a kernel variable.
#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    /// An SSA value (a vector or scalar).
    Value(TensorType),
    /// A memref in a memory space.
    Ref(TensorType, Space),
    /// An array of DMA semaphores of this shape (`[]` for one).
    Semaphore(Vec<usize>),
    /// A tensor in device memory in the TPU tiled layout.
    View(TensorType, Tiled),
}

/// The tiled layout of a [`Type::View`].
#[derive(Clone, Debug, PartialEq)]
pub struct Tiled {
    /// Mosaic `#tpu.tiled` tiling attribute text.
    pub tiles: String,
    /// Shape of one tile (the trailing dims).
    pub tile: Vec<usize>,
    /// Element stride of each dimension in tile units.
    pub strides: Vec<usize>,
}

/// A kernel operation.
#[derive(Clone, Debug)]
pub enum Op {
    /// A graph primitive on values.
    Prim(Primitive),
    Bitcast(DType),
    /// A tiled view of the kernel's memory at a row.
    View,
    ShiftLeft,
    ShiftRight,
    And,
    Or,
    /// Asserts an int32 scalar is a multiple of this.
    MultipleOf(usize),
    /// Rotates a value along this axis by a dynamic shift.
    Roll(usize),
    /// A window of a ref; `None` starts are taken from the dynamic inputs in order.
    Slice {
        starts: Vec<Option<usize>>,
        sizes: Vec<usize>,
        squeezed: Vec<bool>,
    },
    Reshape(Vec<usize>),
    RefBitcast(DType),
    Load,
    Store,
    /// Load with these per-dimension strides (0 broadcasts).
    StridedLoad(Vec<usize>),
    /// Store with these per-dimension strides.
    StridedStore(Vec<usize>),
    DmaStart,
    DmaWait,
    /// DMA start gathering/scattering rows by an offsets vector.
    IndirectDmaStart,
    IndirectDmaWait,
    /// Stall for a number of nanoseconds.
    Delay,
    /// `scf.if`, its outputs the branches' results.
    If {
        then: Block,
        otherwise: Option<Block>,
    },
    /// `scf.while`: `before` computes the condition (its first result), `after` the next carry.
    While {
        before: Block,
        after: Block,
    },
    /// `scf.for`: the block's first arg is the index, the rest the carry.
    For(Block),
}

/// One operation with its operand and result variables.
#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<Var>,
    pub outputs: Vec<Var>,
}

/// A region body: its arguments, operations and yielded results.
#[derive(Clone, Debug, Default)]
pub struct Block {
    pub args: Vec<Var>,
    pub nodes: Vec<Node>,
    pub results: Vec<Var>,
}

/// A control-flow region being built.
#[derive(Debug)]
enum Open {
    /// An `if`: `then` is set once the else branch has begun.
    If {
        cond: Var,
        block: Block,
        then: Option<Block>,
    },
    /// A for loop over the inputs `[lo, hi, carried..]`.
    For { inputs: Vec<Var>, block: Block },
    /// A while loop: `before` is set once the body has begun.
    While {
        inputs: Vec<Var>,
        block: Block,
        before: Option<Block>,
    },
}

/// A Pallas TPU kernel under construction.
#[derive(Debug)]
pub struct Kernel {
    /// Type of every variable, indexed by [`Var`].
    types: Vec<Type>,
    params: Vec<Var>,
    scratch: Vec<Var>,
    body: Block,
    /// Control-flow regions currently open, innermost last.
    open: Vec<Open>,
    /// SparseCore mesh `(cores, subcores)`; `None` for a TensorCore kernel.
    mesh: Option<[usize; 2]>,
}

/// A ref of `rows` 512-byte rows of device memory, as `uint32[rows, 1, 128]`.
fn words(rows: usize) -> Type {
    Type::Ref(TensorType::new(DType::U32, &[rows, 1, 128]), Space::Any)
}

impl Kernel {
    /// A TensorCore kernel whose parameters are an SMEM ref of `scalars` int32s, optional host
    /// rows, then the device memory read and written (`rows` rows each).
    pub fn new(scalars: usize, host: Option<usize>, rows: usize) -> Self {
        Kernel::carrying(scalars, host, rows, None, None)
    }

    /// A TensorCore kernel as [`Kernel::new`] that also takes `carry_in` and gives `carry_out`: a VMEM window of that
    /// type and its two DMA semaphores, carried from the kernel before it to the kernel after it (a prefetched
    /// operand's double-buffered blocks). They follow the memory read and the memory written: the custom call's
    /// operands, then its results.
    pub fn carrying(
        scalars: usize,
        host: Option<usize>,
        rows: usize,
        carry_in: Option<&TensorType>,
        carry_out: Option<&TensorType>,
    ) -> Self {
        let mut k = Kernel {
            types: Vec::new(),
            params: Vec::new(),
            scratch: Vec::new(),
            body: Block::default(),
            open: Vec::new(),
            mesh: None,
        };

        let mut params = vec![Type::Ref(
            TensorType::new(DType::I32, &[scalars]),
            Space::Smem,
        )];

        let carried =
            |t: &TensorType| [Type::Ref(t.clone(), Space::Vmem), Type::Semaphore(vec![2])];

        params.extend(host.map(words));
        params.push(words(rows));
        params.extend(carry_in.into_iter().flat_map(carried));
        params.push(words(rows));
        params.extend(carry_out.into_iter().flat_map(carried));
        k.params = params.into_iter().map(|t| k.var(t)).collect();
        k
    }

    /// A SparseCore kernel over `mesh` whose parameters are the core and subcore indices then an
    /// HBM ref of each of `refs`.
    pub fn sparse_core(refs: &[TensorType], mesh: [usize; 2]) -> Self {
        let mut k = Kernel {
            types: Vec::new(),
            params: Vec::new(),
            scratch: Vec::new(),
            body: Block::default(),
            open: Vec::new(),
            mesh: Some(mesh),
        };

        let index = Type::Value(TensorType::new(DType::I32, &[]));

        let params = [index.clone(), index]
            .into_iter()
            .chain(refs.iter().map(|t| Type::Ref(t.clone(), Space::Hbm)));

        k.params = params
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| k.var(t))
            .collect();

        k
    }

    /// The SparseCore mesh, if any.
    pub fn mesh(&self) -> Option<[usize; 2]> {
        self.mesh
    }

    /// Adds a variable of type `ty`.
    fn var(&mut self, ty: Type) -> Var {
        self.types.push(ty);
        self.types.len() - 1
    }

    /// Parameter variables, in argument order.
    pub fn params(&self) -> &[Var] {
        &self.params
    }

    /// Scratch variables, in allocation order.
    pub fn scratch(&self) -> &[Var] {
        &self.scratch
    }

    /// The top-level block.
    pub fn body(&self) -> &Block {
        &self.body
    }

    /// Type of `var`.
    pub fn type_of(&self, var: Var) -> &Type {
        &self.types[var]
    }

    /// Adds a scratch buffer: a VMEM or SMEM ref, semaphores, or shared VMEM on a SparseCore.
    pub fn alloc(&mut self, ty: Type) -> Result<Var, String> {
        match ty {
            Type::Ref(_, Space::Vmem | Space::Smem) | Type::Semaphore(_) => {}
            Type::Ref(_, Space::VmemShared) if self.mesh.is_some() => {}
            _ => {
                return Err(
                    "scratch is VMEM, SMEM or DMA semaphores (shared VMEM on a SparseCore)".into(),
                );
            }
        }

        let v = self.var(ty);
        self.scratch.push(v);
        Ok(v)
    }

    /// Errors if any of `vars` is not a variable of this kernel.
    fn check(&self, vars: &[Var]) -> Result<(), String> {
        match vars.iter().find(|&&v| v >= self.types.len()) {
            Some(v) => Err(format!("%{v} is not a value of this kernel")),
            None => Ok(()),
        }
    }

    /// The innermost open block, where new nodes go.
    fn block(&mut self) -> &mut Block {
        match self.open.last_mut() {
            Some(Open::If { block, .. } | Open::For { block, .. } | Open::While { block, .. }) => {
                block
            }
            None => &mut self.body,
        }
    }

    /// Appends `op` to the current block with new outputs of `types`.
    fn push(&mut self, op: Op, inputs: &[Var], types: Vec<Type>) -> Vec<Var> {
        let outputs: Vec<Var> = types.into_iter().map(|t| self.var(t)).collect();

        self.block().nodes.push(Node {
            op,
            inputs: inputs.to_vec(),
            outputs: outputs.clone(),
        });

        outputs
    }

    /// `v`'s tensor type, if it is a value.
    fn value(&self, v: Var) -> Result<&TensorType, String> {
        match &self.types[v] {
            Type::Value(t) => Ok(t),
            other => Err(format!("%{v} is not a value but a {other:?}")),
        }
    }

    /// `v`'s tensor type and memory space, if it is a ref or view (views report `Any`).
    fn reference(&self, v: Var) -> Result<(&TensorType, Space), String> {
        match &self.types[v] {
            Type::Ref(t, space) => Ok((t, *space)),
            Type::View(t, _) => Ok((t, Space::Any)),
            other => Err(format!("%{v} is not a ref but a {other:?}")),
        }
    }

    /// Applies a graph primitive to values, inferring its output type.
    pub fn apply(&mut self, primitive: Primitive, inputs: &[Var]) -> Result<Var, String> {
        self.check(inputs)?;

        let args = inputs
            .iter()
            .map(|&v| self.value(v))
            .collect::<Result<Vec<_>, _>>()?;

        let ty = primitive.infer(&args)?;
        Ok(self.push(Op::Prim(primitive), inputs, vec![Type::Value(ty)])[0])
    }

    /// Applies a TPU bit op (`Bitcast`, shifts, `And`/`Or`, `Roll`, `MultipleOf`) after checking operand types.
    pub fn bits(&mut self, op: Op, inputs: &[Var]) -> Result<Var, String> {
        self.check(inputs)?;
        let a = self.value(inputs[0])?.clone();

        let ty = match &op {
            Op::Bitcast(dtype) if dtype.bits() == a.dtype.bits() => {
                TensorType::new(*dtype, &a.shape)
            }
            Op::Bitcast(dtype) => {
                return Err(format!("bitcast: {} to {dtype} changes the width", a.dtype));
            }
            Op::ShiftLeft | Op::ShiftRight | Op::And | Op::Or => {
                let b = self.value(*inputs.get(1).ok_or("a bit op takes two values")?)?;

                if *b != a || !(a.dtype.is_int() || a.dtype == DType::Bool) {
                    return Err(format!(
                        "bit ops take two integer values of one type, got {a} and {b}"
                    ));
                }

                a
            }
            Op::Roll(axis) => {
                let shift =
                    self.value(*inputs.get(1).ok_or("a roll takes a value and a shift")?)?;

                if *axis >= a.shape.len() || *shift != TensorType::new(DType::I32, &[]) {
                    return Err(format!(
                        "roll takes a value with axis {axis} and an int32 shift, got {a} and {shift}"
                    ));
                }

                a
            }
            Op::MultipleOf(_) if a == TensorType::new(DType::I32, &[]) => a,
            Op::MultipleOf(_) => return Err(format!("multiple_of takes an int32 scalar, got {a}")),
            other => return Err(format!("{other:?} is not a value op")),
        };

        Ok(self.push(op, inputs, vec![Type::Value(ty)])[0])
    }

    /// A window of a ref, view or semaphore array; dynamic starts must be int32 scalars and view
    /// windows start on tile boundaries.
    pub fn slice(
        &mut self,
        src: Var,
        starts: Vec<Option<usize>>,
        dynamic: &[Var],
        sizes: Vec<usize>,
        squeezed: Vec<bool>,
    ) -> Result<Var, String> {
        self.check(&[src])?;
        self.check(dynamic)?;

        let shape = match &self.types[src] {
            Type::Ref(t, _) | Type::View(t, _) => t.shape.clone(),
            Type::Semaphore(shape) => shape.clone(),
            other => return Err(format!("only refs are sliced, not a {other:?}")),
        };

        let rank = shape.len();

        if starts.len() != rank || sizes.len() != rank || squeezed.len() != rank {
            return Err(format!(
                "a slice of a rank-{rank} ref needs {rank} starts and sizes"
            ));
        }

        if starts.iter().filter(|s| s.is_none()).count() != dynamic.len() {
            return Err("a slice needs a dynamic start for each start it does not give".into());
        }

        for (d, ((start, &size), &n)) in starts.iter().zip(&sizes).zip(&shape).enumerate() {
            if size > n || start.is_some_and(|s| s + size > n) {
                return Err(format!(
                    "a slice of {size} at {start:?} of dimension {d} ({n})"
                ));
            }

            if squeezed[d] && size != 1 {
                return Err(format!("dimension {d} is squeezed but of size {size}"));
            }
        }

        if let Type::View(_, tiled) = &self.types[src] {
            let first = rank - tiled.tile.len().min(rank);

            for d in first..rank {
                let t = tiled.tile[d - first];

                if starts[d].is_some_and(|s| !s.is_multiple_of(t)) || squeezed[d] {
                    return Err(format!(
                        "a window of a tiled view starts on a tile ({t}) of dimension {d}, unsqueezed"
                    ));
                }
            }
        }

        for &v in dynamic {
            if *self.value(v)? != TensorType::new(DType::I32, &[]) {
                return Err("dynamic starts are int32 scalars".into());
            }
        }

        let kept: Vec<usize> = sizes
            .iter()
            .zip(&squeezed)
            .filter_map(|(&n, &s)| (!s).then_some(n))
            .collect();

        let ty = match &self.types[src] {
            Type::Ref(t, space) => Type::Ref(TensorType::new(t.dtype, &kept), *space),
            Type::View(t, tiled) => {
                let strides = tiled
                    .strides
                    .iter()
                    .zip(&squeezed)
                    .filter_map(|(&s, &q)| (!q).then_some(s))
                    .collect();

                let tiled = Tiled {
                    tiles: tiled.tiles.clone(),
                    tile: tiled.tile.clone(),
                    strides,
                };

                Type::View(TensorType::new(t.dtype, &kept), tiled)
            }
            _ => Type::Semaphore(kept),
        };

        let inputs: Vec<Var> = std::iter::once(src)
            .chain(dynamic.iter().copied())
            .collect();

        let op = Op::Slice {
            starts,
            sizes,
            squeezed,
        };

        Ok(self.push(op, &inputs, vec![ty])[0])
    }

    /// A tiled view of type `ty` over the kernel's memory starting at int32 row `row`.
    pub fn view(&mut self, memory: Var, row: Var, ty: TensorType) -> Result<Var, String> {
        self.check(&[memory, row])?;

        if self.mesh.is_some()
            || !self.params.contains(&memory)
            || self.types[memory] != words(self.rows())
        {
            return Err("a view is of the kernel's memory".into());
        }

        if *self.value(row)? != TensorType::new(DType::I32, &[]) {
            return Err("a view's row is an int32 scalar".into());
        }

        let layout = crate::device::tpu::layout::Layout::new(ty.dtype, &ty.shape)?;
        let (tiles, strides) = layout.tiles();
        let tile = layout.tile_shape();

        let ty = Type::View(
            ty,
            Tiled {
                tiles,
                tile,
                strides,
            },
        );

        Ok(self.push(Op::View, &[memory, row], vec![ty])[0])
    }

    /// Rows of the kernel's device memory: its last HBM ref (a window it hands on follows it in VMEM).
    fn rows(&self) -> usize {
        self.params
            .iter()
            .rev()
            .find_map(|&p| match &self.types[p] {
                Type::Ref(t, Space::Any) => Some(t.shape[0]),
                _ => None,
            })
            .expect("the memory is a ref")
    }

    /// Ref `src` reshaped to `shape` (same element count); tiled views can't be reshaped.
    pub fn reshape(&mut self, src: Var, shape: Vec<usize>) -> Result<Var, String> {
        self.check(&[src])?;

        if let Type::View(..) = self.types[src] {
            return Err("a tiled view is not reshaped: its tiles are its shape's".into());
        }

        let (t, space) = self.reference(src)?;

        if t.shape.iter().product::<usize>() != shape.iter().product::<usize>() {
            return Err(format!("a ref of {t} cannot be reshaped to {shape:?}"));
        }

        let ty = Type::Ref(TensorType::new(t.dtype, &shape), space);
        Ok(self.push(Op::Reshape(shape), &[src], vec![ty])[0])
    }

    /// Ref `src` reinterpreted as `dtype`: of the same width, or (a ref of rank 2 or more) of another, its
    /// second-to-last dimension scaled by the widths' ratio (`pltpu.bitcast`: an int32 `[p, n]` is a bfloat16 `[2p, n]`,
    /// two rows a word).
    pub fn ref_bitcast(&mut self, src: Var, dtype: DType) -> Result<Var, String> {
        self.check(&[src])?;

        if let Type::View(..) = self.types[src] {
            return Err("a tiled view is not bitcast: view the tensor as its dtype".into());
        }

        let (t, space) = self.reference(src)?;
        let (from, to) = (t.dtype.bits(), dtype.bits());
        let mut shape = t.shape.clone();
        let rank = shape.len();
        let cannot = || format!("a ref of {t} cannot be read as {dtype}");

        if from != to {
            if rank < 2 || to == 0 || from == 0 {
                return Err(cannot());
            }

            let rows = shape[rank - 2] * from;

            if !rows.is_multiple_of(to) {
                return Err(cannot());
            }

            shape[rank - 2] = rows / to;
        }

        let ty = Type::Ref(TensorType::new(dtype, &shape), space);
        Ok(self.push(Op::RefBitcast(dtype), &[src], vec![ty])[0])
    }

    /// Loads a VMEM ref whole or an SMEM element at `indices`.
    pub fn load(&mut self, src: Var, indices: &[Var]) -> Result<Var, String> {
        self.check(&[src])?;
        self.check(indices)?;
        let (t, space) = self.reference(src)?;
        let t = t.clone();

        let ty = match (space, indices.len()) {
            (Space::Vmem, 0) => t,
            (Space::Smem, n) if n == t.shape.len() => TensorType::new(t.dtype, &[]),
            _ => {
                return Err(
                    "loads read a VMEM ref whole, or an SMEM ref's element (an index a dimension)"
                        .into(),
                );
            }
        };

        let inputs: Vec<Var> = std::iter::once(src)
            .chain(indices.iter().copied())
            .collect();

        Ok(self.push(Op::Load, &inputs, vec![Type::Value(ty)])[0])
    }

    /// Stores a value into a VMEM ref whole or an SMEM element at `indices`.
    pub fn store(&mut self, dst: Var, value: Var, indices: &[Var]) -> Result<(), String> {
        self.check(&[dst, value])?;
        self.check(indices)?;
        let (t, space) = self.reference(dst)?;
        let v = self.value(value)?;

        let fits = match (space, indices.len()) {
            (Space::Vmem, 0) => t == v,
            (Space::Smem, n) => n == t.shape.len() && *v == TensorType::new(t.dtype, &[]),
            _ => false,
        };

        if !fits {
            return Err(format!(
                "stores write a VMEM ref whole, or an SMEM ref's element, of its dtype: got {t} and {v}"
            ));
        }

        let inputs: Vec<Var> = [dst, value]
            .into_iter()
            .chain(indices.iter().copied())
            .collect();

        self.push(Op::Store, &inputs, vec![]);
        Ok(())
    }

    /// Loads a `sizes` window of VMEM ref `src` at `starts` with `strides`.
    pub fn load_strided(
        &mut self,
        src: Var,
        starts: &[Var],
        sizes: &[usize],
        strides: &[usize],
    ) -> Result<Var, String> {
        let dtype = self.strided(src, starts, sizes, strides)?;
        let ty = Type::Value(TensorType::new(dtype, sizes));
        let inputs: Vec<Var> = std::iter::once(src).chain(starts.iter().copied()).collect();
        Ok(self.push(Op::StridedLoad(strides.to_vec()), &inputs, vec![ty])[0])
    }

    /// Stores `value` into a strided window of VMEM ref `dst` at `starts`.
    pub fn store_strided(
        &mut self,
        dst: Var,
        value: Var,
        starts: &[Var],
        strides: &[usize],
    ) -> Result<(), String> {
        self.check(&[value])?;
        let v = self.value(value)?.clone();
        let dtype = self.strided(dst, starts, &v.shape, strides)?;

        if v.dtype != dtype {
            return Err(format!("a strided store of {dtype} got {v}"));
        }

        let inputs: Vec<Var> = [dst, value]
            .into_iter()
            .chain(starts.iter().copied())
            .collect();

        self.push(Op::StridedStore(strides.to_vec()), &inputs, vec![]);
        Ok(())
    }

    /// Checks a strided access of `r` and returns its dtype.
    fn strided(
        &self,
        r: Var,
        starts: &[Var],
        sizes: &[usize],
        strides: &[usize],
    ) -> Result<DType, String> {
        self.check(&[r])?;
        self.check(starts)?;
        let (t, space) = self.reference(r)?;
        let rank = t.shape.len();

        let fits = space == Space::Vmem
            && t.dtype != DType::Bool
            && [starts.len(), sizes.len(), strides.len()] == [rank; 3]
            && t.shape
                .iter()
                .zip(sizes)
                .zip(strides)
                .all(|((n, k), s)| *k == 0 || (k - 1) * s < *n);

        if !fits {
            return Err(
                "strided loads and stores are of a VMEM ref (not bool): a start, size and stride (0: broadcast) a dimension, within it"
                    .into(),
            );
        }

        for &s in starts {
            if *self.value(s)? != TensorType::new(DType::I32, &[]) {
                return Err("a strided access's starts are int32 scalars".into());
            }
        }

        Ok(t.dtype)
    }

    /// Starts (or waits for) a DMA between two refs of one type on a single semaphore.
    pub fn dma(&mut self, src: Var, dst: Var, sem: Var, wait: bool) -> Result<(), String> {
        self.check(&[src, dst, sem])?;
        let (s, d) = (self.reference(src)?.0, self.reference(dst)?.0);

        if s != d {
            return Err(format!(
                "a copy is between refs of one type, got {s} and {d}"
            ));
        }

        if self.types[sem] != Type::Semaphore(vec![]) {
            return Err("a copy signals one DMA semaphore".into());
        }

        let op = if wait { Op::DmaWait } else { Op::DmaStart };
        self.push(op, &[src, dst, sem], vec![]);
        Ok(())
    }

    /// Starts (or waits for) a DMA moving one HBM row per offset to or from VMEM.
    pub fn indirect_dma(
        &mut self,
        src: Var,
        dst: Var,
        offsets: Var,
        sem: Var,
        wait: bool,
    ) -> Result<(), String> {
        self.check(&[src, dst, offsets, sem])?;
        let ((s, s_space), (d, d_space)) = (self.reference(src)?, self.reference(dst)?);
        let (o, o_space) = self.reference(offsets)?;

        if o_space != Space::Vmem || o.dtype != DType::I32 || o.shape.len() != 1 {
            return Err(format!(
                "indexed copies' offsets are a VMEM int32 vector, got {o}"
            ));
        }

        let (table, rows) = match (s_space, d_space) {
            (Space::Hbm, Space::Vmem) => (s, d),
            (Space::Vmem, Space::Hbm) => (d, s),
            _ => return Err("an indexed copy is between HBM rows and VMEM".into()),
        };

        if table.dtype != rows.dtype
            || table.shape.len() != rows.shape.len()
            || table.shape[1..] != rows.shape[1..]
            || rows.shape[0] != o.shape[0]
        {
            return Err(format!(
                "an indexed copy moves a row of {table} for each of {} offsets into {rows}",
                o.shape[0]
            ));
        }

        if self.types[sem] != Type::Semaphore(vec![]) {
            return Err("a copy signals one DMA semaphore".into());
        }

        let op = if wait {
            Op::IndirectDmaWait
        } else {
            Op::IndirectDmaStart
        };

        self.push(op, &[src, dst, offsets, sem], vec![]);
        Ok(())
    }

    /// Stalls for `nanos` (an int32 scalar) nanoseconds.
    pub fn delay(&mut self, nanos: Var) -> Result<(), String> {
        self.check(&[nanos])?;

        if *self.value(nanos)? != TensorType::new(DType::I32, &[]) {
            return Err("a delay is an int32 scalar of nanoseconds".into());
        }

        self.push(Op::Delay, &[nanos], vec![]);
        Ok(())
    }

    /// Opens an `if` on a bool scalar.
    pub fn begin_if(&mut self, cond: Var) -> Result<(), String> {
        self.check(&[cond])?;

        if *self.value(cond)? != TensorType::new(DType::Bool, &[]) {
            return Err("a condition is a bool scalar".into());
        }

        self.open.push(Open::If {
            cond,
            block: Block::default(),
            then: None,
        });

        Ok(())
    }

    /// Closes the then branch yielding `results` and opens the else branch.
    pub fn begin_else(&mut self, results: &[Var]) -> Result<(), String> {
        self.check(results)?;

        match self.open.last_mut() {
            Some(Open::If { block, then, .. }) if then.is_none() => {
                let mut done = std::mem::take(block);
                done.results = results.to_vec();
                *then = Some(done);
                Ok(())
            }
            _ => Err("no `If` without an else is open".into()),
        }
    }

    /// Closes the open `if`, the else branch yielding `results`; returns the `if`'s results.
    pub fn end_if(&mut self, results: &[Var]) -> Result<Vec<Var>, String> {
        self.check(results)?;

        let Some(Open::If { cond, block, then }) = self.open.pop() else {
            return Err("no `If` is open".into());
        };

        let (then, otherwise) = match then {
            Some(then) => {
                let mut otherwise = block;
                otherwise.results = results.to_vec();
                (then, Some(otherwise))
            }
            None if results.is_empty() => (block, None),
            None => return Err("an `If` without an else has no values".into()),
        };

        let types: Vec<Type> = then
            .results
            .iter()
            .map(|&v| self.types[v].clone())
            .collect();

        let others: Vec<Type> = otherwise
            .iter()
            .flat_map(|b| &b.results)
            .map(|&v| self.types[v].clone())
            .collect();

        if otherwise.is_some() && types != others {
            return Err(format!("an `If`'s branches give {types:?} and {others:?}"));
        }

        let op = Op::If { then, otherwise };
        Ok(self.push(op, &[cond], types))
    }

    /// Opens a while loop carrying `carried`; returns the condition block's arguments.
    pub fn begin_while(&mut self, carried: &[Var]) -> Result<Vec<Var>, String> {
        self.check(carried)?;

        let types = carried
            .iter()
            .map(|&v| self.value(v).cloned().map(Type::Value))
            .collect::<Result<Vec<_>, _>>()?;

        let args: Vec<Var> = types.into_iter().map(|t| self.var(t)).collect();

        let block = Block {
            args: args.clone(),
            ..Block::default()
        };

        self.open.push(Open::While {
            inputs: carried.to_vec(),
            block,
            before: None,
        });

        Ok(args)
    }

    /// Ends the condition with `cond` and opens the body; returns the body's arguments.
    pub fn begin_while_body(&mut self, cond: Var) -> Result<Vec<Var>, String> {
        self.check(&[cond])?;

        if *self.value(cond)? != TensorType::new(DType::Bool, &[]) {
            return Err("a loop's condition is a bool scalar".into());
        }

        let Some(Open::While { block, before, .. }) = self.open.last() else {
            return Err("no `While` is open".into());
        };

        if before.is_some() {
            return Err("the `While`'s body has begun".into());
        }

        let types: Vec<Type> = block.args.iter().map(|&v| self.types[v].clone()).collect();
        let args: Vec<Var> = types.into_iter().map(|t| self.var(t)).collect();

        let Some(Open::While { block, before, .. }) = self.open.last_mut() else {
            unreachable!("checked above")
        };

        let mut done = std::mem::take(block);

        done.results = std::iter::once(cond)
            .chain(done.args.iter().copied())
            .collect();

        *before = Some(done);
        block.args = args.clone();
        Ok(args)
    }

    /// Closes the while loop, its body yielding `results`; returns the loop's results.
    pub fn end_while(&mut self, results: &[Var]) -> Result<Vec<Var>, String> {
        self.check(results)?;

        let Some(Open::While {
            inputs,
            mut block,
            before: Some(before),
        }) = self.open.pop()
        else {
            return Err("no `While` with a body is open".into());
        };

        let types: Vec<Type> = block.args.iter().map(|&v| self.types[v].clone()).collect();
        let given: Vec<Type> = results.iter().map(|&v| self.types[v].clone()).collect();

        if given != types {
            return Err(format!("a loop carries {types:?}, its body gave {given:?}"));
        }

        block.results = results.to_vec();

        let op = Op::While {
            before,
            after: block,
        };

        Ok(self.push(op, &inputs, types))
    }

    /// Opens a for loop over int32 `lo..hi` carrying `carried`; returns the index and carried arguments.
    pub fn begin_for(
        &mut self,
        lo: Var,
        hi: Var,
        carried: &[Var],
    ) -> Result<(Var, Vec<Var>), String> {
        self.check(&[lo, hi])?;
        self.check(carried)?;
        let i32 = TensorType::new(DType::I32, &[]);

        if *self.value(lo)? != i32 || *self.value(hi)? != i32 {
            return Err("a loop's bounds are int32 scalars".into());
        }

        let types = carried
            .iter()
            .map(|&v| self.value(v).cloned().map(Type::Value))
            .collect::<Result<Vec<_>, _>>()?;

        let index = self.var(Type::Value(i32));
        let args: Vec<Var> = types.into_iter().map(|t| self.var(t)).collect();

        let block = Block {
            args: std::iter::once(index).chain(args.iter().copied()).collect(),
            ..Block::default()
        };

        let inputs = [lo, hi]
            .into_iter()
            .chain(carried.iter().copied())
            .collect();

        self.open.push(Open::For { inputs, block });
        Ok((index, args))
    }

    /// Closes the for loop, its body yielding `results`; returns the loop's results.
    pub fn end_for(&mut self, results: &[Var]) -> Result<Vec<Var>, String> {
        self.check(results)?;

        let Some(Open::For { inputs, mut block }) = self.open.pop() else {
            return Err("no `For` is open".into());
        };

        let carried = &block.args[1..];
        let types: Vec<Type> = carried.iter().map(|&v| self.types[v].clone()).collect();
        let given: Vec<Type> = results.iter().map(|&v| self.types[v].clone()).collect();

        if given != types {
            return Err(format!("a loop carries {types:?}, its body gave {given:?}"));
        }

        block.results = results.to_vec();
        Ok(self.push(Op::For(block), &inputs, types))
    }

    /// Whether no control-flow region is left open.
    pub fn is_closed(&self) -> bool {
        self.open.is_empty()
    }
}
