import numpy as np
import pytest
from helpers import CUDA, MPS, TPU, TRITON_CUDA, rand

import lumen
import lumen.functional as F


def _matmuls(a, b, w1, w2):
    return F.cat([F.matmul(a, w1, "float32", "float32"), F.matmul(b, w2, "float32", "float32")], -1)


def _loops(a, b):
    return F.cat([F.exp(a), b.t() * 2.0], 0)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize(
    "f, shapes, steps",
    [
        (
            _matmuls,
            [(64, 96), (64, 48), (96, 80), (48, 40)],
            {"mps": ["dot_general", "dot_general", "concatenate"], "cuda": ["dot_general", "dot_general"]},
        ),
        (
            _loops,
            [(64, 32), (32, 16)],
            {"mps": ["exp → mul → transpose → concatenate"], "cuda": ["exp → mul → transpose → concatenate"]},
        ),
    ],
    ids=["matmuls", "elementwise"],
)
def test_concatenated_operands_are_written_in_place(device, f, shapes, steps):
    arrays = [rand(*s, seed=k) for k, s in enumerate(shapes)]
    try:
        args = [lumen.from_numpy(v).to(device) for v in arrays]
    except RuntimeError as e:
        pytest.skip(str(e))
    plan = lumen.graph_compiler.Plan(lumen.make_graph(f)(*args), device)
    assert [s["label"] for s in plan.steps()] == steps[device]
    got = lumen.to_numpy(lumen.compile(f)(*args))
    want = lumen.to_numpy(lumen.compile(f)(*(lumen.from_numpy(v) for v in arrays)))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * np.abs(want).max())


def _rotary(x, cos, sin):
    quarter = x.shape[-1] // 4
    rotated = F.cat([-x[..., 3 * quarter :], x[..., : 3 * quarter]], -1)
    return x * cos + rotated * sin


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA, CUDA], indirect=True)
def test_concatenates_read_elementwise_fuse_into_their_readers(device):
    arrays = [rand(4, 8, 64, seed=k) for k in range(3)]
    try:
        args = [lumen.from_numpy(v).to(device) for v in arrays]
    except RuntimeError as e:
        pytest.skip(str(e))
    plan = lumen.graph_compiler.Plan(lumen.make_graph(_rotary)(*args), device)
    (label,) = [s["label"] for s in plan.steps()]
    assert "concatenate" in label and "neg" in label and label.endswith("add"), label
    got = lumen.to_numpy(lumen.compile(_rotary)(*args))
    want = lumen.to_numpy(lumen.compile(_rotary)(*(lumen.from_numpy(v) for v in arrays)))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def _exp_first(x, y, axis):
    return F.cat([F.exp(x), y], axis)


def _dots(x, a, b):
    return F.cat([F.matmul(x, a, "float32", "float32"), F.matmul(x, b, "float32", "float32")], -1)


def _scaled(x, y):
    return F.cat([F.exp(x), y * 2.0], -1)


@pytest.mark.parametrize("device", [TPU], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    "f, shapes, steps",
    [
        (lambda x, y: _exp_first(x, y, -1), [(64, 256), (64, 128)], ["exp", "concatenate"]),
        (lambda x, y: _exp_first(x, y, -1), [(64, 192), (64, 64)], ["exp", "concatenate"]),
        (lambda x, y: _exp_first(x, y, 0), [(32, 128), (16, 128)], ["exp", "concatenate"]),
        (lambda x, y: _exp_first(x, y, 0), [(12, 256), (20, 256)], ["exp", "concatenate"]),
        (lambda x, y: _exp_first(x, y, 1), [(2, 3, 16, 128), (2, 1, 16, 128)], ["exp", "concatenate"]),
        (_scaled, [(64, 256), (64, 384)], ["exp", "mul"]),
        (_dots, [(64, 256), (256, 256), (256, 384)], ["dot_general", "dot_general"]),
    ],
    ids=["lanes", "lanes-unaligned", "rows", "rows-unaligned", "leading", "elementwise-slots", "dot-slots"],
)
def test_tpu_concatenates(device, dtype, f, shapes, steps):
    if dtype == "bfloat16" and f is _dots:
        pytest.skip("the float32 matmul takes float32 operands")
    arrays = [rand(*s, seed=k) / 8 for k, s in enumerate(shapes)]
    args = [lumen.from_numpy(v).to(dtype=dtype) for v in arrays]
    try:
        on = [a.to(device) for a in args]
    except RuntimeError as e:
        pytest.skip(str(e))
    plan = lumen.graph_compiler.Plan(lumen.make_graph(f)(*on), device)
    assert [s["label"] for s in plan.steps()] == steps
    got = lumen.to_numpy(lumen.compile(f)(*on).to("cpu").to(dtype="float32"))
    want = lumen.to_numpy(lumen.compile(f)(*args).to("cpu").to(dtype="float32"))
    np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)


def _cuda_matmuls(a, b, w1, w2):
    return F.cat([F.matmul(a, w1, "float32", a.dtype), F.matmul(b, w2, "float32", b.dtype)], -1)


def _cuda_matmul_epilogue(a, b, w1, w2):
    return F.cat([F.relu(F.matmul(a, w1, "float32", a.dtype)), F.matmul(b, w2, "float32", b.dtype)], -1)


def _cuda_elem_last(a, b):
    return F.cat([F.exp(a), F.relu(b)], -1)


@pytest.mark.parametrize("device", [CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    "f, shapes, expect_cat",
    [
        (_cuda_matmuls, [(64, 96), (64, 48), (96, 80), (48, 40)], False),
        (_cuda_matmuls, [(32, 32), (32, 32), (32, 15), (32, 17)], False),
        (_cuda_matmul_epilogue, [(32, 32), (32, 32), (32, 16), (32, 16)], True),
    ],
    ids=["matmuls", "matmuls-odd", "matmul-epilogue-fallback"],
)
def test_cuda_matmul_concatenates_in_place(device, dtype, f, shapes, expect_cat):
    arrays = [rand(*s, seed=k) for k, s in enumerate(shapes)]
    cpu = [lumen.from_numpy(v).to(dtype=dtype) for v in arrays]
    try:
        args = [a.to(device) for a in cpu]
    except RuntimeError as e:
        pytest.skip(str(e))
    plan = lumen.graph_compiler.Plan(lumen.make_graph(f)(*args), device)
    labels = [s["label"] for s in plan.steps()]
    assert ("concatenate" in labels) == expect_cat, labels
    tol = 2e-2 if dtype == "bfloat16" else 5e-3
    got = lumen.to_numpy(lumen.compile(f)(*args).to(dtype="float32"))
    want = lumen.to_numpy(lumen.compile(f)(*cpu).to(dtype="float32"))
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", [CUDA], indirect=True)
@pytest.mark.parametrize(
    "f, shapes, expected",
    [
        (_loops, [(64, 32), (32, 16)], ["exp → mul → transpose → concatenate"]),
        (_cuda_elem_last, [(32, 17), (32, 13)], ["exp → max → concatenate"]),
    ],
    ids=["axis0", "axis-last"],
)
def test_cuda_elementwise_concatenates_in_place(device, f, shapes, expected):
    arrays = [rand(*s, seed=k) for k, s in enumerate(shapes)]
    cpu = [lumen.from_numpy(v) for v in arrays]
    try:
        args = [a.to(device) for a in cpu]
    except RuntimeError as e:
        pytest.skip(str(e))
    plan = lumen.graph_compiler.Plan(lumen.make_graph(f)(*args), device)
    assert [s["label"] for s in plan.steps()] == expected
    got = lumen.to_numpy(lumen.compile(f)(*args))
    want = lumen.to_numpy(lumen.compile(f)(*cpu))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * np.abs(want).max())
