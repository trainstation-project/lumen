pub mod dummy_op;
pub(crate) mod ffi;
#[cfg_attr(not(lumen_mps_linked), allow(dead_code))]
pub mod mps;
pub(crate) mod python;
pub mod register;

const MAX_VECTOR_BYTES: usize = 16;

pub(crate) fn vector_size(
    shape: &[usize],
    strides: &[usize],
    itemsize: usize,
    address: usize,
) -> usize {
    let fits = |v: usize| {
        strides.first() == Some(&1)
            && shape[0].is_multiple_of(v)
            && strides[1..].iter().all(|s| s.is_multiple_of(v))
            && address.is_multiple_of(v * itemsize)
    };

    let mut v = MAX_VECTOR_BYTES / itemsize;

    while v > 1 && !fits(v) {
        v /= 2;
    }

    v.max(1)
}

#[cfg(test)]
mod tests;
