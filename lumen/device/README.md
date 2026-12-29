# device

Devices and the per-type backend queries: which device types exist (`cpu`, `mps`, `cuda`, `tpu`, `meta`), how many of each are present, and how to select one. Every tensor, allocator, plan and stream is tied to a `Device` from here.

## Files

- `mod.rs` holds the `Device` enum (a type plus an index, printed as `"type:index"`) and the `DeviceBackend` trait (`name`, `device_count`, `is_available`, `check`, `set_device`, `allocator`, `transfer`, `wait`, `event`). `Device::backend()` maps a device to its static backend; each backend implements `DeviceWait` for synchronization.
- `cpu.rs` and `meta.rs` are the host and meta backends. Meta tensors carry a type and shape but no data.
- `mps/` holds the process's one Metal device (`mps.mm`: `lumen_mps_device`, which the allocator and stream shims use too) and asks it whether Metal is present (`mod.rs`).
- `cuda.rs` queries the CUDA runtime (`cudaGetDeviceCount`, `cudaSetDevice`) when lumen is linked against it; `set_device` makes a device current before work is launched on it.
- `tpu/` is the TPU backend:
  - `mod.rs` is the `Tpu` backend: device count and availability, each device's allocator (`allocator_of`), and memory stats.
  - `pjrt.c` opens the PJRT C API: it `dlopen`s `libtpu.so` (or `TPU_LIBRARY_PATH`) once and keeps one client. `pjrt.h` shares that state and its error helpers with the rest of the shim, which lives with the Rust that calls it: `allocator/tpu/tpu.c` (allocate, free), `runtime/device_transfer/tpu/tpu.c` (read), `runtime/kernel/tpu/tpu.c` (compile, run), `runtime/stream/tpu/tpu.c` (wait), `runtime/event/tpu/tpu.c` (ready events) and `profiler/tpu/tpu.c`.
  - `pjrt_c_api.h` and `profiler_c_api.h` are the vendored PJRT headers.
  - `chip.rs` is the TPU generation kernels are planned for (`chip()`): found from PJRT's device kind, or set by `lumen.config.tpu_kind`. It holds what differs between generations: VMEM (and the scoped VMEM and GEMM budgets derived from it), SparseCores, and the cost model's bandwidth and launch cost. Only a v6e (`TPU v6 lite`) is measured; any other TPU gets half its VMEM and no SparseCore.
  - `layout.rs` is the TPU-tiled layout (`Layout`) and the tile every TPU shares: `LANES` (128), `SUBLANES` (8) and `ROW` (512 bytes), which Python kernels read as `pallas.LANES` and `pallas.SUBLANES`. Rank-2-and-up tensors are stored in tiles of `SUBLANES * pack` rows by `LANES` columns over their last two dims; rank 0 and 1 are padded to whole rows. `tile`/`untile` convert host bytes to and from it, `bytes` and `alignment` size it, and `mosaic` names it for Mosaic kernels.
- `python.rs` binds the `lumen.device` class (modelled on `torch.device`, with an optional index) and the `lumen.cpu`, `lumen.mps`, `lumen.cuda`, `lumen.tpu` and `lumen.meta` modules (`device_count`, `is_available`, `synchronize`). `parse_device` reads a device argument; `resolve_device` also checks that an allocator exists for it.
- `__init__.py` and `_C.pyi` expose and type the Python side.
- `tests.rs` holds the unit tests.

## How it connects

- Each backend owns its device's allocator (`DeviceBackend::allocator`, created on first use); `Device::allocator()` checks the device exists and returns it.
- The TPU layout is used by the allocator (`lumen/allocator/tpu`), device transfers (`lumen/runtime/device_transfer/tpu`) and the Pallas kernels (`lumen/kernels/pallas`).

## Conventions

- TPUs do not store 64-bit dtypes; `Layout::new` fails for them. Bools are stored as int32.
- TPU tensors live TPU-tiled in their storage's device buffer; anything reading or writing their bytes from the host must go through `Layout::tile`/`untile`.
- A device type that is not linked into the build reports zero devices rather than failing.
