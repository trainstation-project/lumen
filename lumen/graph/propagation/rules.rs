use super::{Op, Placement, Strategy};

#[derive(Clone, Copy)]
pub(super) enum Linear {
    No,
    Sum,
    Scale,
    Numerator,
    Same(Op),
    Any,
}

pub(super) fn unique(placements: &[Placement]) -> Vec<Placement> {
    let mut out = Vec::new();

    for &p in placements {
        if !out.contains(&p) {
            out.push(p);
        }
    }

    out
}

pub(super) fn elementwise(placements: &[Placement], linear: Linear) -> Vec<Strategy> {
    use Placement::*;

    let n = placements.len();
    let distinct = unique(placements);

    let mut out: Vec<Strategy> = distinct
        .iter()
        .filter(|p| matches!(p, Shard(_)))
        .map(|&p| (vec![p; n], p))
        .collect();

    for &p in &distinct {
        let Partial(op) = p else {
            continue;
        };

        match linear {
            Linear::Any => out.push((vec![p; n], p)),
            Linear::Sum if p.summed() => out.push((vec![p; n], p)),
            Linear::Same(q) if q == op => out.push((vec![p; n], p)),
            Linear::Scale if p.summed() => {
                out.extend((0..n).map(|k| {
                    let ins = (0..n).map(|j| if j == k { p } else { Replicate }).collect();
                    (ins, p)
                }));
            }
            Linear::Numerator if p.summed() => {
                let mut ins = vec![Replicate; n];
                ins[0] = p;
                out.push((ins, p));
            }
            _ => {}
        }
    }

    out
}

pub(super) fn reduce(p: Placement, axes: &[usize], op: Op) -> Vec<Strategy> {
    use Placement::*;

    match p {
        Shard(d) if axes.contains(&d) => vec![(vec![p], Partial(op))],
        Shard(d) => vec![(vec![p], Shard(d - axes.iter().filter(|&&a| a < d).count()))],
        Partial(q) if q == op || (op == Op::Sum && p.summed()) => vec![(vec![p], p)],
        _ => Vec::new(),
    }
}

/// Splits `a` and `b` into minimal equal-product dimension runs for reshape.
pub(super) fn groups(a: &[usize], b: &[usize]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());

    while i < a.len() || j < b.len() {
        let (mut mine, mut theirs, mut x, mut y) = (Vec::new(), Vec::new(), 1, 1);

        if i < a.len() {
            mine.push(i);
            x = a[i];
            i += 1;
        }

        if j < b.len() {
            theirs.push(j);
            y = b[j];
            j += 1;
        }

        while x != y {
            if x < y {
                mine.push(i);
                x *= a[i];
                i += 1;
            } else {
                theirs.push(j);
                y *= b[j];
                j += 1;
            }
        }

        out.push((mine, theirs));
    }

    out
}
