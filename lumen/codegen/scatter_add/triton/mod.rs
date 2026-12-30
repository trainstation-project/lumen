mod config;
pub(crate) mod launch;

pub(crate) use config::*;

use crate::DType;

pub(crate) fn atomic_add(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F16
            | DType::BF16
            | DType::F32
            | DType::F64
            | DType::I32
            | DType::I64
            | DType::U32
            | DType::U64
    )
}
