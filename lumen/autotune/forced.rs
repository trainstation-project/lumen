use std::any::Any;
use std::sync::{Arc, PoisonError, RwLock};

pub(crate) type Forced = Arc<dyn Any + Send + Sync>;

/// Active `lumen.autotune.use` blocks, innermost last.
static FORCED: RwLock<Vec<Vec<Forced>>> = RwLock::new(Vec::new());

pub(crate) fn push(configs: Vec<Forced>) {
    FORCED
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .push(configs);

    crate::graph_compiler::config::touch();
}

pub(crate) fn pop() {
    FORCED.write().unwrap_or_else(PoisonError::into_inner).pop();
    crate::graph_compiler::config::touch();
}

pub(crate) fn forcing() -> bool {
    FORCED
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .any(|configs| !configs.is_empty())
}

pub(crate) fn forced<C: Clone + 'static>() -> Option<C> {
    let blocks = FORCED.read().unwrap_or_else(PoisonError::into_inner);

    blocks
        .iter()
        .rev()
        .find_map(|configs| configs.iter().find_map(|c| c.downcast_ref::<C>().cloned()))
}
