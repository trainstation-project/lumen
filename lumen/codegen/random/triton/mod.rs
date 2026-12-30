use super::RandomCodegen;
use crate::codegen::devices::triton::Triton;

impl RandomCodegen for Triton {
    fn bits(seed: &str, start: &str, offset: u64, index: &str) -> String {
        let i = match index.parse::<u64>() {
            Ok(_) => format!("tl.full([], {index}, tl.int64)"),
            Err(_) => index.to_string(),
        };

        format!(
            "philox_bits({seed}, {start} + tl.full([], {offset}, tl.uint64) + {i}.to(tl.uint64))"
        )
    }
}
