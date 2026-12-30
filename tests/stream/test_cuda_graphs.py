import numpy as np
import pytest
from helpers import TRITON_CUDA, meta, rand

import lumen
import lumen.functional as F


@pytest.fixture
def cuda_graphs():
    with lumen.config.compiler.patch(cuda_graphs=True):
        yield


def on_cpu(f, *arrays):
    return lumen.to_numpy(lumen.compile(f, device="cpu")(*[lumen.from_numpy(a) for a in arrays]))


@pytest.mark.parametrize("device", [TRITON_CUDA], indirect=True)
def test_cuda_graphs_replay_each_call_on_its_arguments(device, cuda_graphs):
    def f(x, y):
        a, b = x[:4096].reshape(64, 64), y[:4096].reshape(64, 64)
        return F.sum(F.exp(x) * y) + F.matmul(a, b, "float32", "float32")[0, 0]

    compiled = lumen.compile(f)
    for k in range(5):
        x, y = rand(1 << 20, seed=2 * k), rand(1 << 20, seed=2 * k + 1)
        got = compiled(lumen.from_numpy(x).to(device), lumen.from_numpy(y).to(device))
        # A million float32 terms summed in another order: off by about 1e-6 of their magnitude.
        scale = np.abs(np.exp(x) * y).sum()
        np.testing.assert_allclose(lumen.to_numpy(got), on_cpu(f, x, y), rtol=0, atol=1e-5 * scale)
        lumen.full([1 << 20], float("nan"), "float32", device=device)
    (record,) = compiled._graphs.values()
    assert record is not None


class Scaled(lumen.nn.Module):
    w: lumen.Tensor

    def __call__(self, x):
        return F.tanh(F.matmul(x, self.w, "float32", "float32"))


@pytest.mark.parametrize("device", [TRITON_CUDA], indirect=True)
def test_cuda_graphs_read_weights_in_place(device, cuda_graphs):
    x, w = rand(32, 64), rand(64, 16, seed=1)
    compiled = lumen.compile(lambda m, x: m(x), device=device)
    X = lumen.from_numpy(x).to(device)

    def model(scale):
        m = Scaled(meta(64, 16))
        compiled(m, meta(32, 64))
        m.load_state_dict({"w": lumen.from_numpy(scale * w)})
        return m

    first = model(1)
    for _ in range(3):
        compiled(first, X)
    graph = next(iter(compiled._graphs.values()))[0]
    first.load_state_dict({"w": lumen.from_numpy(2 * w)})
    np.testing.assert_allclose(lumen.to_numpy(compiled(first, X)), np.tanh(x @ (2 * w)), rtol=1e-4, atol=1e-4)
    assert next(iter(compiled._graphs.values()))[0] is graph
    second = model(3)
    for _ in range(2):
        np.testing.assert_allclose(lumen.to_numpy(compiled(second, X)), np.tanh(x @ (3 * w)), rtol=1e-4, atol=1e-4)
    assert next(iter(compiled._graphs.values()))[0] is not graph
    np.testing.assert_allclose(lumen.to_numpy(compiled(first, X)), np.tanh(x @ (2 * w)), rtol=1e-4, atol=1e-4)


class Counted(lumen.nn.Module):
    w: lumen.Tensor
    t: int


@pytest.mark.parametrize("device", [TRITON_CUDA], indirect=True)
def test_cuda_graphs_replay_runtime_scalars_and_write_back(device, cuda_graphs):
    x, w = rand(256), rand(256, seed=1)

    def step(m, x):
        m.t = m.t + 1
        m.w.copy_(m.w + x * m.t)
        return F.sum(m.w)

    compiled = lumen.compile(step, device=device)
    m = Counted(meta(256), 0)
    compiled(m, meta(256))
    m.load_state_dict({"w": lumen.from_numpy(w)})
    X = lumen.from_numpy(x).to(device)
    want = w.astype(np.float64)
    for t in range(1, 7):
        got = compiled(m, X)
        want = want + x * t
        assert m.t == t
        np.testing.assert_allclose(lumen.to_numpy(got), want.sum(), rtol=1e-5)
    np.testing.assert_allclose(lumen.to_numpy(m.w._placed(device).to("cpu")), want, rtol=1e-5)
    assert any(compiled._graphs.values())


@pytest.mark.parametrize("device", [TRITON_CUDA], indirect=True)
def test_cuda_graphs_replay_under_the_profiler(device, cuda_graphs):
    from lumen.profiler import ProfilerActivity, profile

    if ProfilerActivity.CUDA not in lumen.profiler.supported_activities():
        pytest.skip("this build cannot time CUDA")
    compiled = lumen.compile(lambda x: F.sum(F.exp(x) * 2.0, -1) + 1.0)
    X = lumen.from_numpy(rand(64, 1024)).to(device)
    for _ in range(3):
        compiled(X)
    graph = next(iter(compiled._graphs.values()))[0]
    steps = next(iter(compiled._plans.values()))[6][0][0].steps()
    labels = [s["label"] for s in steps]
    types = {
        s["label"]: (
            [(dtype, list(shape)) for _, dtype, shape in s["inputs"]],
            [(dtype, list(shape)) for _, dtype, shape in [s["output"], *s["extra_outputs"]]],
        )
        for s in steps
    }
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        for _ in range(2):
            compiled(X)
    events = prof.events()
    assert next(iter(compiled._graphs.values()))[0] is graph
    assert [e["name"] for e in events if e["kind"] == "user_range"] == ["CUDA graph"] * 2
    kernels = [e for e in events if e["kind"] == "gpu"]
    assert kernels and {e["name"] for e in kernels} <= set(labels), (kernels, labels)
    for e in kernels:
        got = ([(d, list(s)) for d, s in e["inputs"]], [(d, list(s)) for d, s in e["outputs"]])
        assert got == types[e["name"]], (e["name"], got, types[e["name"]])
