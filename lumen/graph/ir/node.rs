use super::{Primitive, Var};
use std::collections::BTreeSet;
use std::sync::{Mutex, PoisonError};

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub primitive: Primitive,
    pub inputs: Vec<Var>,
    pub output: Var,
    /// Outermost first.
    pub scope: Scope,
    pub sources: Lines,
    pub label: Option<&'static str>,
    /// True for nodes traced in autograd's backward pass or rebuilt from them.
    pub backward: bool,
}

pub type Scope = &'static [Range];
pub type Lines = &'static [(&'static str, u32)];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Range {
    pub name: &'static str,
    /// Distinguishes separate invocations of the same named range.
    pub call: u64,
}

pub(crate) fn intern(label: String) -> &'static str {
    static LABELS: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut labels = LABELS.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(&interned) = labels.get(label.as_str()) {
        return interned;
    }

    let interned: &'static str = Box::leak(label.into_boxed_str());
    labels.insert(interned);
    interned
}

pub(crate) fn intern_lines(lines: &[(&'static str, u32)]) -> Lines {
    static LINES: Mutex<BTreeSet<Lines>> = Mutex::new(BTreeSet::new());
    let mut interned = LINES.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(&lines) = interned.get(lines) {
        return lines;
    }

    let lines: Lines = Box::leak(lines.to_vec().into_boxed_slice());
    interned.insert(lines);
    lines
}

pub(crate) fn intern_scope(ranges: &[Range]) -> Scope {
    static SCOPES: Mutex<BTreeSet<Scope>> = Mutex::new(BTreeSet::new());
    let mut scopes = SCOPES.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(&interned) = scopes.get(ranges) {
        return interned;
    }

    let interned: Scope = Box::leak(ranges.to_vec().into_boxed_slice());
    scopes.insert(interned);
    interned
}
