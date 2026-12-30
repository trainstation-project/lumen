import numpy as np
import pytest
from helpers import CPU, MPS, TPU, TRITON_CUDA, rand

import lumen
import lumen.functional as F


def _bf16(a):
    return lumen.to_numpy(lumen.from_numpy(a).to(dtype="bfloat16").to(dtype="float32"))


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA, TPU], indirect=True)
def test_a_forward_round_trip_is_dropped(device):
    x = rand(1000) * 7
    try:
        xt = lumen.from_numpy(x).to(device)
    except RuntimeError as e:
        pytest.skip(str(e))

    def f(x):
        return x.bfloat16().float() * 3.0

    assert not lumen.config.compiler.preserve_precision
    traced = lumen.to_numpy(lumen.compile(f, device=device)(xt).to("cpu"))
    with lumen.config.compiler.patch(preserve_precision=True):
        kept = lumen.to_numpy(lumen.compile(f, device=device)(xt).to("cpu"))
    np.testing.assert_array_equal(traced, _bf16(x) * np.float32(3))
    np.testing.assert_array_equal(kept, x * np.float32(3))


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA], indirect=True)
def test_gradients_keep_the_activation_saved_in_the_narrower_dtype(device):
    x = rand(512, seed=1)
    try:
        xt = lumen.from_numpy(x).to(device)
    except RuntimeError as e:
        pytest.skip(str(e))

    def loss(x):
        h = x.bfloat16().float()
        return F.sum(h * h)

    def step(x):
        return loss(x), lumen.grad(loss)(x)

    with lumen.config.compiler.patch(preserve_precision=True):
        value, gradient = (lumen.to_numpy(t.to("cpu")) for t in lumen.compile(step, device=device)(xt))
    np.testing.assert_allclose(value, np.sum(x.astype(np.float64) ** 2), rtol=1e-5)
    np.testing.assert_array_equal(gradient, 2 * _bf16(x))
