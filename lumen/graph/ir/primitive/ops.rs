#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryOp {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Asinh,
    Acosh,
    Atanh,
    Floor,
    Ceil,
    RoundEven,
    Log1p,
    Expm1,
    Exp2,
    Log2,
    Rsqrt,
    Cbrt,
    ErfInv,
    IsFinite,
    ReducePrecision {
        exponent_bits: u32,
        mantissa_bits: u32,
    },
    Abs,
    Sign,
    Not,
    PopulationCount,
    Clz,
}

impl UnaryOp {
    pub fn name(&self) -> &'static str {
        use UnaryOp::*;

        match self {
            Sin => "sin",
            Cos => "cos",
            Tan => "tan",
            Asin => "asin",
            Acos => "acos",
            Atan => "atan",
            Sinh => "sinh",
            Cosh => "cosh",
            Asinh => "asinh",
            Acosh => "acosh",
            Atanh => "atanh",
            Floor => "floor",
            Ceil => "ceil",
            RoundEven => "round",
            Log1p => "log1p",
            Expm1 => "expm1",
            Exp2 => "exp2",
            Log2 => "log2",
            Rsqrt => "rsqrt",
            Cbrt => "cbrt",
            ErfInv => "erf_inv",
            IsFinite => "is_finite",
            ReducePrecision { .. } => "reduce_precision",
            Abs => "abs",
            Sign => "sign",
            Not => "not",
            PopulationCount => "population_count",
            Clz => "clz",
        }
    }

    /// Looks a parameter-free op up by its name; `ReducePrecision` is not found this way.
    pub fn of_name(name: &str) -> Option<Self> {
        use UnaryOp::*;

        [
            Sin,
            Cos,
            Tan,
            Asin,
            Acos,
            Atan,
            Sinh,
            Cosh,
            Asinh,
            Acosh,
            Atanh,
            Floor,
            Ceil,
            RoundEven,
            Log1p,
            Expm1,
            Exp2,
            Log2,
            Rsqrt,
            Cbrt,
            ErfInv,
            IsFinite,
            Abs,
            Sign,
            Not,
            PopulationCount,
            Clz,
        ]
        .into_iter()
        .find(|op| op.name() == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinaryOp {
    Pow,
    Rem,
    Min,
    And,
    Or,
    Xor,
    ShiftLeft,
    ShiftRightLogical,
    ShiftRightArithmetic,
    Nextafter,
}

impl BinaryOp {
    pub fn name(&self) -> &'static str {
        use BinaryOp::*;

        match self {
            Pow => "pow",
            Rem => "rem",
            Min => "min",
            And => "and",
            Or => "or",
            Xor => "xor",
            ShiftLeft => "shift_left",
            ShiftRightLogical => "shift_right_logical",
            ShiftRightArithmetic => "shift_right_arithmetic",
            Nextafter => "nextafter",
        }
    }

    pub fn of_name(name: &str) -> Option<Self> {
        use BinaryOp::*;

        [
            Pow,
            Rem,
            Min,
            And,
            Or,
            Xor,
            ShiftLeft,
            ShiftRightLogical,
            ShiftRightArithmetic,
            Nextafter,
        ]
        .into_iter()
        .find(|op| op.name() == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reduction {
    Sum,
    Max,
    Min,
}

impl Reduction {
    pub fn name(&self) -> &'static str {
        match self {
            Reduction::Sum => "sum",
            Reduction::Max => "max",
            Reduction::Min => "min",
        }
    }
}
