# TLA — Tensor Library Anywhere

One tensor library and graph compiler for every accelerator: write a model once in Python and run it on a CPU,
an Apple GPU, an NVIDIA GPU or a TPU, on TLA's own kernels.

## How it works

```
Python          a PyTorch-like API: tensors, functional ops, modules
   |  tla.compile(fn, device=...)
   v
Trace           the function becomes a graph of a few strict primitives
   v
Autograd        gradients are graph transforms (JVP, then transpose)
   v
Compile         per-device passes: simplification, fusion, layout
   v
Plan            every value placed in one buffer, allocated once
   v
Kernels         hand-written and generated kernels for each device
```

## Principles

- **The same program everywhere.** A program runs as traced, with the same dtypes on every device and no hidden
  casts.
- **Own kernels.** TLA doesn't hand its graphs to a vendor's graph runtime. It plans memory and launches its own
  kernels.
- **Compiled, not eager.** Code runs inside `tla.compile`: it is traced and planned on the first call for each
  input signature, then reused.
- **A small core.** The compiler is in Rust and the API in Python, with one folder per subsystem and a README in
  each.

## Status

Early: this branch starts TLA from scratch.
