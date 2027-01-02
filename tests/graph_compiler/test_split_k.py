import numpy as np
import pytest
from helpers import CUDA, MPS, TRITON_CUDA

import lumen
import lumen.functional as F


def _labels(f, device, *args):
    return [s["label"] for s in lumen.graph_compiler.Plan(lumen.make_graph(f)(*args), device).steps()]


def _placed(device, dtype, *arrays):
    try:
        return [lumen.from_numpy(a).to(device).to(dtype=dtype) for a in arrays]
    except RuntimeError as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("device", [MPS, CUDA, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_split_k_agrees(device, dtype):
    if device == "cuda" and dtype == "float32":
        pytest.skip("CUDA GEMM requires float16/bfloat16 operands")
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((8, 4096)).astype(np.float32), rng.standard_normal((4096, 256)).astype(np.float32)
    x, w = _placed(device, dtype, a, b)
    f = lambda x, w: F.matmul(x, w, "float32", x.dtype)  # noqa: E731
    want = lumen.to_numpy(x.to(dtype="float32")).astype(np.float64) @ lumen.to_numpy(w.to(dtype="float32"))
    cast = "cast(float32 -> bfloat16)"
    rounded = {"float32": "", "bfloat16": " → " + cast}[dtype]
    split_plan = ["dot_general (split-K)", "reduce_sum (split-K)" + rounded]
    assert _labels(f, device, x, w) == split_plan
    results = [lumen.to_numpy(lumen.compile(f)(x, w).to(dtype="float32"))]
    with lumen.config.compiler.patch(split_k=False):
        assert _labels(f, device, x, w) == ["dot_general" + rounded]
        results.append(lumen.to_numpy(lumen.compile(f)(x, w).to(dtype="float32")))
    tol = {"float32": 1e-4, "bfloat16": 2e-2}[dtype] * np.abs(want).max()
    for got in results:
        np.testing.assert_allclose(got, want, atol=tol)
    big = lumen.empty([1024, 1024], dtype=dtype, device="meta")
    assert _labels(f, device, big, big) == ["dot_general" + rounded]
    if device != "mps":
        return
    a, b = (rng.standard_normal(s).astype(np.float32) for s in ((352, 2048), (2048, 352)))
    x, w = _placed(device, "bfloat16", a, b)
    want = lumen.to_numpy(x.to(dtype="float32")).astype(np.float64) @ lumen.to_numpy(w.to(dtype="float32"))
    assert _labels(f, device, x, w) == ["dot_general (split-K)", "reduce_sum (split-K) → " + cast]
    got = lumen.to_numpy(lumen.compile(f)(x, w).to(dtype="float32"))
    np.testing.assert_allclose(got, want, atol=2e-2 * np.abs(want).max())


@pytest.mark.parametrize("device", [MPS, CUDA, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_split_k_then_silu(device, dtype):
    if device == "cuda" and dtype == "float32":
        pytest.skip("CUDA GEMM requires float16/bfloat16 operands")
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((8, 4096)).astype(np.float32), rng.standard_normal((4096, 256)).astype(np.float32)
    x, w = _placed(device, dtype, a, b)

    def f(x, w):
        y = F.matmul(x, w, accum_dtype=lumen.float32, output_dtype=lumen.float32)
        return (y * F.sigmoid(y)).to(dtype=x.dtype)

    y = lumen.to_numpy(x.to(dtype="float32")).astype(np.float64) @ lumen.to_numpy(w.to(dtype="float32"))
    want = y / (1 + np.exp(-y))
    silu = "logistic → mul" + {"float32": "", "bfloat16": " → cast(float32 -> bfloat16)"}[dtype]
    plans = {
        "unsplit": ["dot_general → " + silu],
        "split": ["dot_general (split-K)", "reduce_sum (split-K) → " + silu],
    }
    if device == "mps":
        plans["deterministic"] = plans["split"]
    tol = {"float32": 1e-4, "bfloat16": 2e-2}[dtype] * np.abs(want).max()
    for mode, plan in plans.items():
        with lumen.config.compiler.patch(split_k=mode != "unsplit", deterministic=mode == "deterministic"):
            assert _labels(f, device, x, w) == plan, mode
            got = lumen.to_numpy(lumen.compile(f)(x, w).to(dtype="float32"))
        np.testing.assert_allclose(got, want, atol=tol, err_msg=mode)
