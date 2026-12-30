//! The lock the TPU tests share: a whole TPU is one device, so its tests take it one at a time.

/// Serialises tests that need a whole TPU.
pub(crate) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
