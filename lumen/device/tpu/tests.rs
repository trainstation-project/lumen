//! Shared lock because each test needs the whole TPU.

pub(crate) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
