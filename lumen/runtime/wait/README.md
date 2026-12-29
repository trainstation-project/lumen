# runtime/wait

`DeviceWait` defines how each backend blocks until its queued work is complete. `DeviceBackend::wait`
selects that implementation, and `wait(t)` records the `lumen::wait` op before delegating to it.

## Files

- `mod.rs` — the `DeviceWait` trait, `WAIT` op and public `wait(t)` function.
- `cpu.rs` and `meta.rs` — no-op waits because these devices have no queued work.
- `cuda.rs` and `mps.rs` — synchronize the backend's lumen stream.
- `tpu.rs` — waits for the device's most recent executable.
