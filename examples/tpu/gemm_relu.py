"""Runs a compiled bfloat16 `relu(x @ w)` on TPU, checks it against numpy, and profiles it."""

import numpy as np

import lumen
import lumen.functional as F
from lumen.profiler import ProfilerActivity, profile, record_function


M, K, N, PROFILED_CALLS = 4096, 4096, 4096, 10

rng = np.random.default_rng(0)
a = rng.standard_normal([M, K], dtype=np.float32)
b = rng.standard_normal([K, N], dtype=np.float32)
x = lumen.from_numpy(a).to(dtype="bfloat16").to("tpu:0")
w = lumen.from_numpy(b).to(dtype="bfloat16").to("tpu:0")


@lumen.compile
def gemm_relu(x, w):
    """Returns `relu(x @ w)` in bfloat16, accumulating the matmul in float32."""
    return F.relu(F.matmul(x, w, "float32", "bfloat16"))


y = gemm_relu(x, w)
assert y.device == "tpu:0" and y.dtype == "bfloat16"


def host(t):
    """Copies `t` to the host as a float32 numpy array."""
    return lumen.to_numpy(t.to("cpu").to(dtype="float32"))


expected = np.maximum(host(x) @ host(w), 0)
error = np.abs(host(y) - expected).max() / np.abs(expected).max()
print(f"relu(x @ w), {M}x{K} @ {K}x{N} bfloat16 on {y.device}: max error {error:.1e} of the largest output")
assert error < 1e-2

lumen.tpu.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.TPU], record_shapes=True) as prof:
    with record_function("gemm_relu calls"):
        for k in range(PROFILED_CALLS):
            with record_function(f"gemm_relu {k}"):
                y = gemm_relu(x, w)
        lumen.tpu.synchronize()

(r,) = [e for e in prof.events() if e["kind"] == "user_range" and e["name"] == "gemm_relu calls"]
per_call = (r["end_us"] - r["start_us"]) / PROFILED_CALLS
print(f"{per_call:.1f} us a call ({2 * M * K * N / per_call / 1e6:.0f} TFLOP/s)")
print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=10))
prof.export_chrome_trace("tpu_gemm_relu_trace.json")
print("wrote tpu_gemm_relu_trace.json")

gemm_relu.dump_code("tpu_gemm_relu_code")
print("wrote tpu_gemm_relu_code/ (a file each kernel a call runs, in order; tpu_gemm_relu_code/index.txt)")
