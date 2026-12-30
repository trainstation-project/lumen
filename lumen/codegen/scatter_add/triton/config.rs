//! Not autotuned: zeroed indices would send every update to one position.

use crate::codegen::elementwise::triton::LoopConfig;

pub(crate) const ELEMENTS: LoopConfig = LoopConfig {
    block_size: 1024,
    warps: 4,
};

pub(crate) const STARTS: LoopConfig = LoopConfig {
    block_size: 4096,
    warps: 8,
};

pub(crate) const SEGMENT: LoopConfig = LoopConfig {
    block_size: 1024,
    warps: 4,
};

const ROW_ENTRIES: usize = 1024;
const ROW_ENTRIES_MIN: usize = 32;
const ROW_WARPS: usize = 4;

pub(crate) fn rows(entries: usize) -> LoopConfig {
    LoopConfig {
        block_size: entries
            .next_power_of_two()
            .clamp(ROW_ENTRIES_MIN, ROW_ENTRIES),
        warps: ROW_WARPS,
    }
}
