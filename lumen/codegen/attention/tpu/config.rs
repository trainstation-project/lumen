use crate::device::tpu::layout::lanes;

const QUERIES: usize = 1024;
const KEYS: usize = 4096;

fn block(n: usize, cap: usize) -> usize {
    (1..=cap / lanes())
        .rev()
        .map(|k| k * lanes())
        .find(|&b| n.is_multiple_of(b))
        .unwrap_or(n)
}

pub(crate) fn blocks(sq: usize, sk: usize) -> (usize, usize) {
    (block(sq, QUERIES), block(sk, KEYS))
}
