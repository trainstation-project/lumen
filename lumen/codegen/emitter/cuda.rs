//! CUDA scalar emitter (CuTe DSL).
//!
//! Uses `math.add`/`mul` with `NEAREST_EVEN` so compilers don't contract into FMA.
//! `math` is `cute.math` or its fast-math counterpart under `config.compiler.fast_math`.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

use super::Emit;
use crate::codegen::devices::cuda::*;
use crate::codegen::store::triton::gather_index;
use crate::graph::{BinaryOp, Graph, Node, Primitive, UnaryOp, Var};
use crate::tensor::contiguous_strides;
use crate::{DType, Scalar};

const RN: &str = "rounding=math.RoundingMode.NEAREST_EVEN";

pub(crate) struct Emitter<'a> {
    pub(crate) body: &'a Graph,
    by_value: &'a [bool],
    producer: HashMap<Var, usize>,
    pub(crate) strides: Vec<Vec<usize>>,
    pub(crate) lines: String,
    pub(crate) indent: String,
    pub(crate) values: HashMap<(Var, String), String>,
    pub(crate) fixed: HashMap<Var, String>,
    pub(crate) reciprocals: HashMap<Var, String>,
    pub(crate) indices: HashMap<String, String>,
    /// Inputs read at `j`, fetched from register fragment `fin{k}[v]` instead.
    pub(crate) fragments: BTreeSet<usize>,
    /// True if any input is read out of row-major order.
    pub(crate) scattered: bool,
    pub(crate) locals: usize,
}

impl<'a> Emitter<'a> {
    fn fresh(&mut self, prefix: &str) -> String {
        self.locals += 1;
        format!("{prefix}{}", self.locals - 1)
    }

    pub(crate) fn local(&mut self, expr: String) -> String {
        let name = self.fresh("t");
        writeln!(self.lines, "{}{name} = {expr}", self.indent).unwrap();
        name
    }

    fn computed(&mut self, x: &str, dtype: DType) -> (String, &'static str) {
        match dtype {
            DType::F64 => (x.to_string(), "cutlass.Float64"),
            DType::F32 => (x.to_string(), "cutlass.Float32"),
            _ => (
                self.local(format!("{x}.to(cutlass.Float32)")),
                "cutlass.Float32",
            ),
        }
    }

    fn add(&mut self, x: &str, y: &str, dtype: DType) -> String {
        self.rounded("add", x, y, dtype)
    }

    /// Half floats compute in f32 (exact enough to round once).
    fn rounded(&mut self, op: &str, x: &str, y: &str, dtype: DType) -> String {
        match dtype {
            DType::F32 | DType::F64 => format!("math.{op}({x}, {y}, {RN})"),
            _ => {
                let (a, _) = self.computed(x, dtype);
                let (b, _) = self.computed(y, dtype);
                let t = cute_type(dtype).expect("a CuTe dtype");

                format!("math.{op}({a}, {b}, {RN}).to({t})")
            }
        }
    }

    fn unary(&mut self, op: UnaryOp, x: String, operand: DType, out: DType) -> String {
        use UnaryOp::*;
        let t = cute_type(out).expect("a CuTe dtype");

        if !operand.is_float() {
            return match op {
                Abs => format!("cutlass.select_({x} < 0, -{x}, {x})"),
                Sign => format!(
                    "cutlass.select_({x} > 0, {t}(1), cutlass.select_({x} < 0, {t}(-1), {t}(0)))"
                ),
                Not if operand == DType::Bool => format!("cutlass.not_({x})"),
                Not => format!("~{x}"),
                op => unreachable!("{} of an integer", op.name()),
            };
        }

        let (a, f) = self.computed(&x, operand);

        let value = match op {
            Sin => format!("math.sin({a})"),
            Cos => format!("math.cos({a})"),
            Tan => format!("math.tan({a})"),
            Asin => format!("math.asin({a})"),
            Acos => format!("math.acos({a})"),
            Atan => format!("math.atan({a})"),
            Sinh => format!("math.sinh({a})"),
            Cosh => format!("math.cosh({a})"),
            Asinh => format!("math.asinh({a})"),
            Acosh => format!("math.acosh({a})"),
            Atanh => format!("math.atanh({a})"),
            Floor => format!("math.floor({a})"),
            Ceil => format!("math.ceil({a})"),
            RoundEven => format!("math.roundeven({a})"),
            Log1p => format!("math.log1p({a})"),
            Expm1 => format!("math.expm1({a})"),
            Exp2 => format!("math.exp2({a})"),
            Log2 => format!("math.log2({a})"),
            Rsqrt => format!("{f}(1.0) / math.sqrt({a})"),
            Cbrt => format!("math.cbrt({a})"),
            Abs => format!("math.abs({a})"),
            Sign => format!(
                "{f}(cutlass.select_(({a} == {f}(0.0)) | ({a} != {a}), {a}, cutlass.select_({a} > {f}(0.0), {f}(1.0), {f}(-1.0))))"
            ),
            IsFinite => return format!("math.isfinite({a})"),
            ErfInv => self.erf_inv(&a, f),
            op => unreachable!("{} of a float", op.name()),
        };

        format!("({value}).to({t})")
    }

    fn binary(
        &mut self,
        op: BinaryOp,
        x: String,
        y: String,
        (operand, other): (DType, DType),
        out: DType,
    ) -> String {
        use BinaryOp::*;
        let t = cute_type(out).expect("a CuTe dtype");

        if operand.is_float() {
            let (a, _) = self.computed(&x, operand);

            let value = match op {
                Pow if !other.is_float() && operand == DType::F64 => {
                    format!("math.pow({a}, {y}.to(cutlass.Float64))")
                }
                // Integer exponents, as MPS's `pow_op` (and Triton's): held within int32 keeping their
                // parity (i64/u64 past it are 0, inf or 1 but for |a| = 1), then a float pow, exact in
                // float32 up to 2^24; past it `a^hi * a^lo` with `lo = n % 128` of n's sign, both exact
                // in float32 (CuTe's `fpowi` has no lowering).
                Pow if !other.is_float() => {
                    let most = (1u32 << 31) - 2;

                    let n = match other.bits() < 32 || other == DType::I32 {
                        true => self.local(format!("{y}.to(cutlass.Int32)")),
                        false => {
                            let u = cute_type(other).expect("a CuTe dtype");

                            let low = match other {
                                DType::I64 => format!(
                                    "cutlass.select_({y} < -{most}, -{most} - ({y} & 1), {y})"
                                ),
                                _ => y.clone(),
                            };

                            self.local(format!(
                                "{u}(cutlass.select_({y} > {most}, {most} + ({y} & 1), {low})).to(cutlass.Int32)"
                            ))
                        }
                    };

                    let exact = 1u32 << 24;
                    let lo = self.local(format!("{n} % 128"));

                    format!(
                        "cutlass.Float32(cutlass.select_(({n} <= {exact}) & ({n} >= -{exact}), \
                         math.pow({a}, {n}.to(cutlass.Float32)), \
                         math.pow({a}, ({n} - {lo}).to(cutlass.Float32)) \
                         * math.pow({a}, {lo}.to(cutlass.Float32))))"
                    )
                }
                Pow => format!("math.pow({a}, {})", self.computed(&y, operand).0),
                Rem => format!("math.rem({a}, {})", self.computed(&y, operand).0),
                Min => {
                    let b = self.computed(&y, operand).0;
                    format!("math.min({a}, {b}, propagate_nan=True)")
                }
                op => unreachable!("{} of floats", op.name()),
            };

            return format!("({value}).to({t})");
        }

        let bits = operand.bits();
        let signed = !matches!(
            operand,
            DType::Bool | DType::U8 | DType::U16 | DType::U32 | DType::U64
        );

        match op {
            // Integer remainder by 0 returns x and by -1 returns 0 (avoids overflow on MIN % -1).
            Rem => {
                let safe = match signed {
                    true => self.local(format!(
                        "cutlass.select_(({y} == 0) | ({y} == -1), {t}(1), {y})"
                    )),
                    false => self.local(format!("cutlass.select_({y} == 0, {t}(1), {y})")),
                };

                let zero = match signed {
                    true => format!("cutlass.select_({y} == -1, {t}(0), {x} % {safe})"),
                    false => format!("{x} % {safe}"),
                };

                format!("cutlass.select_({y} == 0, {x}, {zero})")
            }
            Min => format!("cutlass.min({x}, {y})"),
            And => format!("{x} & {y}"),
            Or => format!("{x} | {y}"),
            Xor => format!("{x} ^ {y}"),
            // Out-of-range shift amounts give 0 (or the sign fill for arithmetic shifts) like XLA.
            ShiftLeft | ShiftRightLogical | ShiftRightArithmetic => {
                let in_range = self.local(format!("({y} >= 0) & ({y} < {bits})"));
                let shift = self.local(format!("{t}(cutlass.select_({in_range}, {y}, {t}(0)))"));
                let u = unsigned(bits);

                match op {
                    ShiftLeft => format!("cutlass.select_({in_range}, {x} << {shift}, {t}(0))"),
                    ShiftRightLogical => {
                        let r = self.local(format!(
                            "({x}.bitcast({u}) >> {shift}.bitcast({u})).bitcast({t})"
                        ));

                        format!("cutlass.select_({in_range}, {r}, {t}(0))")
                    }
                    _ => {
                        let fill = self.local(format!("cutlass.select_({x} < 0, {t}(-1), {t}(0))"));

                        format!("cutlass.select_({in_range}, {x} >> {shift}, {fill})")
                    }
                }
            }
            op => unreachable!("{} of integers", op.name()),
        }
    }

    /// Giles' single-precision approximation (`w = -log(1 - a^2)`, split at `w = 5`) with explicit FMAs.
    fn erf_inv(&mut self, a: &str, f: &str) -> String {
        const SMALL: [&str; 9] = [
            "2.81022636e-08",
            "3.43273939e-07",
            "-3.5233877e-06",
            "-4.39150654e-06",
            "0.00021858087",
            "-0.00125372503",
            "-0.00417768164",
            "0.246640727",
            "1.50140941",
        ];

        const LARGE: [&str; 9] = [
            "-0.000200214257",
            "0.000100950558",
            "0.00134934322",
            "-0.00367342844",
            "0.00573950773",
            "-0.0076224613",
            "0.00943887047",
            "1.00167406",
            "2.83297682",
        ];

        let one = format!("{f}(1.0)");
        let below = self.local(format!("math.add({one}, -{a}, {RN})"));
        let above = self.local(format!("math.add({one}, {a}, {RN})"));
        let w = self.local(format!("-math.log(math.mul({below}, {above}, {RN}))"));
        let near = self.local(format!("{w} < {f}(5.0)"));

        let at = self.local(format!(
            "{f}(cutlass.select_({near}, math.add({w}, {f}(-2.5), {RN}), math.add(math.sqrt({w}), {f}(-3.0), {RN})))"
        ));

        let coefficient = |k: usize| {
            format!(
                "{f}(cutlass.select_({near}, {f}({}), {f}({})))",
                SMALL[k], LARGE[k]
            )
        };

        let mut p = self.local(coefficient(0));

        for k in 1..SMALL.len() {
            p = self.local(format!("math.fma({p}, {at}, {})", coefficient(k)));
        }

        format!(
            "{f}(cutlass.select_(math.abs({a}) == {one}, math.mul({a}, {f}(float(\"inf\")), {RN}), math.mul({p}, {a}, {RN})))"
        )
    }

    fn index(&mut self, expr: String) -> String {
        if expr.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return expr;
        }

        if let Some(name) = self.indices.get(&expr) {
            return name.clone();
        }

        let name = self.fresh("i");
        writeln!(self.lines, "{}{name} = {expr}", self.indent).unwrap();
        self.indices.insert(expr, name.clone());
        name
    }

    fn operand_index(&mut self, node: &Node, idx: String) -> String {
        use Primitive::*;

        let (x, ty) = (
            self.body.type_of(node.inputs[0]),
            self.body.type_of(node.output),
        );

        let x_strides = contiguous_strides(&x.shape);

        match &node.primitive {
            Reshape { .. } => idx,
            BroadcastInDim {
                broadcast_dimensions,
                ..
            } => {
                let mut strides = vec![0; ty.shape.len()];

                for (k, &d) in broadcast_dimensions.iter().enumerate() {
                    if x.shape[k] != 1 {
                        strides[d] = x_strides[k];
                    }
                }

                self.index(gather_index(&idx, &ty.shape, &strides))
            }
            Transpose { permutation } => {
                let strides: Vec<usize> = permutation.iter().map(|&d| x_strides[d]).collect();
                self.scattered |= out_of_order(&strides);
                self.index(gather_index(&idx, &ty.shape, &strides))
            }
            Slice { start_indices, .. } => {
                let start: usize = start_indices
                    .iter()
                    .zip(&x_strides)
                    .map(|(s, st)| s * st)
                    .sum();

                // A slice of one element is read at index 0, which its own index is wherever it is read.
                let i = match gather_index(&idx, &ty.shape, &x_strides).as_str() {
                    "0" => idx.clone(),
                    i => i.to_string(),
                };

                self.index(format!("{start} + {i}"))
            }
            p => unreachable!("{p} is not a layout primitive"),
        }
    }
}

fn out_of_order(strides: &[usize]) -> bool {
    let strides: Vec<usize> = strides.iter().copied().filter(|&s| s > 0).collect();
    strides.windows(2).any(|w| w[0] < w[1])
}

impl<'a> Emit<'a> for Emitter<'a> {
    fn new(body: &'a Graph, by_value: &'a [bool]) -> Self {
        Emitter {
            body,
            by_value,
            producer: body
                .nodes()
                .iter()
                .enumerate()
                .map(|(i, n)| (n.output, i))
                .collect(),
            strides: body
                .inputs()
                .iter()
                .map(|&v| contiguous_strides(&body.type_of(v).shape))
                .collect(),
            lines: String::new(),
            indent: String::new(),
            values: HashMap::new(),
            fixed: HashMap::new(),
            reciprocals: HashMap::new(),
            indices: HashMap::new(),
            fragments: BTreeSet::new(),
            scattered: false,
            locals: 0,
        }
    }

    fn value(&mut self, v: Var, idx: String) -> String {
        if let Some(name) = self.fixed.get(&v) {
            return name.clone();
        }

        let key = (v, idx.clone());

        if let Some(name) = self.values.get(&key) {
            return name.clone();
        }

        let body = self.body;
        let ty = body.type_of(v);
        let t = cute_type(ty.dtype).expect("a CuTe dtype");

        let expr = match self.producer.get(&v) {
            None => {
                let k = body.inputs().iter().position(|&i| i == v).unwrap();

                match self.by_value[k] {
                    true => format!("in{k}"),
                    false => {
                        let at = gather_index(&idx, &ty.shape, &self.strides[k]);

                        let read = match at == "j" {
                            true => {
                                self.fragments.insert(k);
                                format!("fin{k}[v]")
                            }
                            false => {
                                self.scattered |= out_of_order(&self.strides[k]);
                                format!("in{k}[{}]", self.index(at))
                            }
                        };

                        // A bool is stored as a byte, an unsigned int as a signless one.
                        match ty.dtype {
                            DType::Bool => format!("{read} != 0"),
                            DType::U8 | DType::U16 | DType::U32 | DType::U64 => {
                                format!("{read}.bitcast({t})")
                            }
                            _ => read,
                        }
                    }
                }
            }
            Some(&i) => {
                let node = &body.nodes()[i];
                use Primitive::*;

                let operand = body
                    .type_of(node.inputs.first().copied().unwrap_or(v))
                    .dtype;

                let half = matches!(operand, DType::F16 | DType::BF16);

                match &node.primitive {
                    Add | Sub | Mul | Div | Max | Eq | Lt => {
                        if matches!(node.primitive, Div)
                            && let Some(inv) = self.reciprocals.get(&v).cloned()
                        {
                            let x = self.value(node.inputs[0], idx);
                            return self.rounded("mul", &x, &inv, operand);
                        }

                        let x = self.value(node.inputs[0], idx.clone());
                        let y = self.value(node.inputs[1], idx);
                        let float = operand.is_float();

                        match (&node.primitive, float) {
                            (Add, true) => self.add(&x, &y, operand),
                            (Sub, true) => {
                                let minus = self.local(format!("-{y}"));
                                self.add(&x, &minus, operand)
                            }
                            (Mul, true) => self.rounded("mul", &x, &y, operand),
                            (Add, false) => format!("{x} + {y}"),
                            (Sub, false) => format!("{x} - {y}"),
                            (Mul, false) => format!("{x} * {y}"),
                            (Div, true) if half => format!(
                                "({x}.to(cutlass.Float32) / {y}.to(cutlass.Float32)).to({t})"
                            ),
                            (Div, true) => format!("{x} / {y}"),
                            // Integer division truncates (`%` is C's remainder, so `x - x % y` divides
                            // exactly); by 0 it yields -1 (all bits set) like XLA, the divisor bumped
                            // to 1 there so the division itself is safe.
                            (Div, false) => {
                                let safe =
                                    self.local(format!("cutlass.select_({y} == 0, {t}(1), {y})"));

                                format!(
                                    "cutlass.select_({y} == 0, ~({x} ^ {x}), ({x} - {x} % {safe}) // {safe})"
                                )
                            }
                            (Max, true) => format!("math.max({x}, {y}, propagate_nan=True)"),
                            (Max, false) => format!("cutlass.max({x}, {y})"),
                            (Eq, _) => format!("{x} == {y}"),
                            _ => format!("{x} < {y}"),
                        }
                    }
                    Neg => format!("-{}", self.value(node.inputs[0], idx)),
                    Exp | Log | Sqrt | Tanh | Logistic => {
                        let x = self.value(node.inputs[0], idx);
                        let (a, f) = self.computed(&x, ty.dtype);

                        let value = match &node.primitive {
                            Exp => format!("math.exp({a})"),
                            Log => format!("math.log({a})"),
                            Sqrt => format!("math.sqrt({a})"),
                            Tanh => format!("math.tanh({a})"),
                            _ => format!("{f}(1.0) / math.add({f}(1.0), math.exp(-{a}), {RN})"),
                        };

                        match half {
                            true => format!("({value}).to({t})"),
                            false => value,
                        }
                    }
                    Cast { .. } => {
                        let x = self.value(node.inputs[0], idx);
                        let wide_int = match (operand, ty.dtype) {
                            (DType::I32, DType::F32) => Some(("Int32", "s32", "=f,r")),
                            (DType::U32, DType::F32) => Some(("Uint32", "u32", "=f,r")),
                            (DType::I64, DType::F32) => Some(("Int64", "s64", "=f,l")),
                            (DType::U64, DType::F32) => Some(("Uint64", "u64", "=f,l")),
                            _ => None,
                        };

                        match (ty.dtype, wide_int) {
                            (DType::Bool, _) if operand.is_float() => {
                                let (a, f) = self.computed(&x, operand);
                                format!("{a} != {f}(0.0)")
                            }
                            (DType::Bool, _) => format!("{x} != 0"),
                            // Emit cvt.rn.f32 via inline PTX so MLIR/LLVM cannot fold
                            // wide-int -> f32 -> bf16/f16 into a single rounding.
                            (_, Some((ctype, suffix, constraint))) => format!(
                                "cutlass.Float32(cutlass._mlir.dialects.llvm.inline_asm(\
                                 cutlass._mlir.ir.F32Type.get(), \
                                 [cutlass.{ctype}({x}).ir_value()], \
                                 \"cvt.rn.f32.{suffix} $0, $1;\", \"{constraint}\", \
                                 has_side_effects=False, is_align_stack=False))"
                            ),
                            _ => format!("{x}.to({t})"),
                        }
                    }
                    Select => {
                        let p = self.value(node.inputs[0], idx.clone());
                        let x = self.value(node.inputs[1], idx.clone());
                        let y = self.value(node.inputs[2], idx);
                        format!("{t}(cutlass.select_({p}, {x}, {y}))")
                    }
                    Unary(op) => {
                        let x = self.value(node.inputs[0], idx);
                        self.unary(*op, x, operand, ty.dtype)
                    }
                    Binary(op) => {
                        let x = self.value(node.inputs[0], idx.clone());
                        let y = self.value(node.inputs[1], idx);
                        let other = body.type_of(node.inputs[1]).dtype;
                        self.binary(*op, x, y, (operand, other), ty.dtype)
                    }
                    Reshape { .. } | BroadcastInDim { .. } | Transpose { .. } | Slice { .. } => {
                        let i = self.operand_index(node, idx);
                        return self.value(node.inputs[0], i);
                    }
                    SwapPairs { distance } => {
                        self.scattered = true;
                        let i = self.index(format!("({idx}) ^ {distance}"));
                        return self.value(node.inputs[0], i);
                    }
                    Full { fill_value, .. } => constant(ty.dtype, *fill_value),
                    Gather { axis } => {
                        let (x, indices) =
                            (body.type_of(node.inputs[0]), body.type_of(node.inputs[1]));

                        let after: usize = x.shape[axis + 1..].iter().product();
                        let picks = indices.numel();
                        let at = self.index(format!("({idx} // {after}) % {picks}"));
                        let k = self.value(node.inputs[1], at);
                        self.scattered = true;

                        let i = self.index(format!(
                            "{idx} // {} * {} + {k} * {after} + {idx} % {after}",
                            picks * after,
                            x.shape[*axis] * after
                        ));

                        return self.value(node.inputs[0], i);
                    }
                    Iota { dimension, .. } => {
                        let mut strides = vec![0; ty.shape.len()];
                        strides[*dimension] = 1;
                        let i = self.index(gather_index(&idx, &ty.shape, &strides));

                        match i.parse::<u64>() {
                            Ok(_) => format!("{t}({i})"),
                            Err(_) => format!("{i}.to({t})"),
                        }
                    }
                    Concatenate { dimension, .. } => {
                        let d = *dimension;
                        let spans = contiguous_strides(&ty.shape);

                        let coord =
                            self.index(format!("({idx} // {}) % {}", spans[d], ty.shape[d]));

                        // Clamp indices so unselected branches still read valid addresses.
                        let (mut start, mut parts) = (0, Vec::new());

                        for &u in &node.inputs {
                            let size = body.type_of(u).shape[d];

                            if size == 0 {
                                continue;
                            }

                            let mut strides = contiguous_strides(&body.type_of(u).shape);
                            let along = std::mem::replace(&mut strides[d], 0);
                            let others = gather_index(&idx, &ty.shape, &strides);

                            let local = format!(
                                "cutlass.min(cutlass.max({coord} - {start}, 0), {}) * {along}",
                                size - 1
                            );

                            let i = self.index(format!("{others} + {local}"));
                            let end = start + size;
                            parts.push((end, self.value(u, i)));
                            start = end;
                        }

                        match parts.pop() {
                            Some((_, last)) => parts.iter().rev().fold(last, |rest, (end, v)| {
                                format!("cutlass.select_({coord} < {end}, {v}, {rest})")
                            }),
                            None => constant(ty.dtype, Scalar::Int(0)),
                        }
                    }
                    p => unreachable!("{p} has no CUDA kernel"),
                }
            }
        };

        let name = self.fresh("v");
        writeln!(self.lines, "{}{name} = {expr}", self.indent).unwrap();
        self.values.insert(key, name.clone());
        name
    }
}

pub(crate) fn compute_capability(device: usize) -> usize {
    #[cfg(lumen_cuda_linked)]
    if let Ok(cc) = crate::runtime::kernel::cuda::driver::compute_capability(device) {
        return cc;
    }

    let _ = device;
    0
}

/// Emits packed 2-lane statements using `cute.arch.*_packed_*x2` when `arch` supports every op
/// reachable from `outputs` and all referenced inputs/outputs are contiguous and same-sized.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_packed_outputs(
    body: &Graph,
    outputs: &[usize],
    by_value: &[bool],
    in_contiguous: &[bool],
    out_contiguous: &[bool],
    arch: usize,
    fast_math: bool,
    indent: &str,
    out_name: &dyn Fn(usize) -> String,
) -> Option<String> {
    if outputs.is_empty() || body.nodes().is_empty() || arch < 80 {
        return None;
    }

    let out_n = body.type_of(body.outputs()[outputs[0]]).numel();

    for &k in outputs {
        if !out_contiguous[k] || body.type_of(body.outputs()[k]).numel() != out_n {
            return None;
        }
    }

    let mut producer: HashMap<Var, usize> = HashMap::new();
    for (i, node) in body.nodes().iter().enumerate() {
        producer.insert(node.output, i);
    }

    let mut uses: HashMap<Var, usize> = HashMap::new();
    for node in body.nodes() {
        for &u in &node.inputs {
            *uses.entry(u).or_insert(0) += 1;
        }
    }

    let mut memo: HashMap<Var, String> = HashMap::new();
    let mut lines = String::new();
    let mut next_id = 0usize;
    let mut fresh = || {
        let name = format!("p{next_id}");
        next_id += 1;
        name
    };

    let fma_op = |dtype: DType| match dtype {
        DType::F16 if arch >= 80 => Some("cute.arch.fma_packed_f16x2"),
        DType::BF16 if arch >= 80 => Some("cute.arch.fma_packed_bf16x2"),
        DType::F32 if arch >= 100 => Some("cute.arch.fma_packed_f32x2"),
        _ => None,
    };

    let add_op = |dtype: DType| match dtype {
        DType::F16 if arch >= 80 => Some(("cute.arch.add_packed_f16x2", true)),
        DType::BF16 if arch >= 90 => Some(("cute.arch.add_packed_bf16x2", true)),
        DType::F32 if arch >= 100 => Some(("cute.arch.add_packed_f32x2", false)),
        _ => None,
    };

    let sub_op = |dtype: DType| match dtype {
        DType::F16 if arch >= 80 => Some(("cute.arch.sub_packed_f16x2", true)),
        DType::BF16 if arch >= 90 => Some(("cute.arch.sub_packed_bf16x2", true)),
        DType::F32 if arch >= 100 => Some(("cute.arch.sub_packed_f32x2", false)),
        _ => None,
    };

    #[allow(clippy::too_many_arguments)]
    fn emit_var(
        v: Var,
        body: &Graph,
        by_value: &[bool],
        in_contiguous: &[bool],
        out_n: usize,
        producer: &HashMap<Var, usize>,
        uses: &HashMap<Var, usize>,
        fast_math: bool,
        arch: usize,
        indent: &str,
        fma_op: &dyn Fn(DType) -> Option<&'static str>,
        add_op: &dyn Fn(DType) -> Option<(&'static str, bool)>,
        sub_op: &dyn Fn(DType) -> Option<(&'static str, bool)>,
        memo: &mut HashMap<Var, String>,
        lines: &mut String,
        fresh: &mut impl FnMut() -> String,
    ) -> Option<String> {
        if let Some(name) = memo.get(&v) {
            return Some(name.clone());
        }

        let ty = body.type_of(v);
        let dtype = ty.dtype;

        let expr = match producer.get(&v) {
            None => {
                let k = body.inputs().iter().position(|&iv| iv == v)?;
                if by_value[k] || ty.numel() != out_n || !in_contiguous[k] {
                    return None;
                }
                format!("(fin{k}[v], fin{k}[v + 1])")
            }
            Some(&i) => {
                let node = &body.nodes()[i];

                if fast_math
                    && node.primitive == Primitive::Add
                    && let Some(op) = fma_op(dtype)
                {
                    let try_fma = |m: Var, c: Var| -> Option<(Var, Var, Var)> {
                        let &mi = producer.get(&m)?;
                        let mn = &body.nodes()[mi];
                        if mn.primitive == Primitive::Mul && uses.get(&m).copied().unwrap_or(0) == 1
                        {
                            Some((mn.inputs[0], mn.inputs[1], c))
                        } else {
                            None
                        }
                    };

                    if let Some((a, b, c)) = try_fma(node.inputs[0], node.inputs[1])
                        .or_else(|| try_fma(node.inputs[1], node.inputs[0]))
                    {
                        let ea = emit_var(
                            a,
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let eb = emit_var(
                            b,
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let ec = emit_var(
                            c,
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let rnd = if dtype == DType::F32 {
                            ""
                        } else {
                            ", rnd=\"rn\""
                        };
                        let name = fresh();
                        writeln!(lines, "{indent}{name} = {op}({ea}, {eb}, {ec}{rnd})").unwrap();
                        memo.insert(v, name.clone());
                        return Some(name);
                    }
                }

                match &node.primitive {
                    Primitive::Add => {
                        let (op, has_rnd) = add_op(dtype)?;
                        let x = emit_var(
                            node.inputs[0],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let y = emit_var(
                            node.inputs[1],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let rnd = if has_rnd { ", rnd=\"rn\"" } else { "" };
                        format!("{op}({x}, {y}{rnd})")
                    }
                    Primitive::Sub => {
                        let (op, has_rnd) = sub_op(dtype)?;
                        let x = emit_var(
                            node.inputs[0],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let y = emit_var(
                            node.inputs[1],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let rnd = if has_rnd { ", rnd=\"rn\"" } else { "" };
                        format!("{op}({x}, {y}{rnd})")
                    }
                    Primitive::Mul if dtype == DType::F32 && arch >= 100 => {
                        let x = emit_var(
                            node.inputs[0],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        let y = emit_var(
                            node.inputs[1],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        format!("cute.arch.mul_packed_f32x2({x}, {y})")
                    }
                    Primitive::Exp if fast_math && dtype == DType::F32 && arch >= 100 => {
                        let x = emit_var(
                            node.inputs[0],
                            body,
                            by_value,
                            in_contiguous,
                            out_n,
                            producer,
                            uses,
                            fast_math,
                            arch,
                            indent,
                            fma_op,
                            add_op,
                            sub_op,
                            memo,
                            lines,
                            fresh,
                        )?;
                        format!("cute.arch.exp_packed_f32x2({x})")
                    }
                    Primitive::Full { fill_value, .. } if ty.numel() == 1 => {
                        let c = constant(dtype, *fill_value);
                        format!("({c}, {c})")
                    }
                    Primitive::BroadcastInDim { .. }
                        if let Some(&pi) = producer.get(&node.inputs[0])
                            && let Primitive::Full { fill_value, .. } =
                                &body.nodes()[pi].primitive
                            && body.type_of(node.inputs[0]).numel() == 1 =>
                    {
                        let c = constant(dtype, *fill_value);
                        format!("({c}, {c})")
                    }
                    _ => return None,
                }
            }
        };

        let name = fresh();
        writeln!(lines, "{indent}{name} = {expr}").unwrap();
        memo.insert(v, name.clone());
        Some(name)
    }

    for &k in outputs {
        let out_v = body.outputs()[k];
        producer.get(&out_v)?;
        let result = emit_var(
            out_v,
            body,
            by_value,
            in_contiguous,
            out_n,
            &producer,
            &uses,
            fast_math,
            arch,
            indent,
            &fma_op,
            &add_op,
            &sub_op,
            &mut memo,
            &mut lines,
            &mut fresh,
        )?;
        let fout = out_name(k);
        writeln!(lines, "{indent}{fout}[v] = {result}[0]").unwrap();
        writeln!(lines, "{indent}{fout}[v + 1] = {result}[1]").unwrap();
    }

    Some(lines)
}
