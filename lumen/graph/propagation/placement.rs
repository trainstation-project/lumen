#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Sum,
    Max,
    Min,
    Avg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Shard(usize),
    Replicate,
    Partial(Op),
}

pub type Strategy = (Vec<Placement>, Placement);

impl Placement {
    pub(super) fn summed(self) -> bool {
        matches!(self, Placement::Partial(Op::Sum | Op::Avg))
    }
}
