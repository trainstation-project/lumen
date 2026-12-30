#[cfg(lumen_mps_linked)]
pub(crate) mod mps;
pub(crate) mod triton;

pub(crate) trait RandomCodegen {
    /// First word of Philox-4x32-10 for counter `start + offset + index` under `seed`.
    fn bits(seed: &str, start: &str, offset: u64, index: &str) -> String;
}
