import numpy as np
import pytest
from helpers import CPU, CUDA, MPS, TRITON_CUDA, rand

import lumen
import lumen.functional as F
from lumen.graph.tracing import tracer
from lumen.graph_compiler._C import rms_norms


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("n", [16, 64])
def test_short_rows_reduce_several_a_threadgroup(device, n):
    x = rand(4096, n)
    try:
        X = lumen.from_numpy(x).to(device)
    except RuntimeError as e:
        pytest.skip(str(e))
    f = lambda x: F.sum(F.tanh(x * 2.0 + 1.0), -1)  # noqa: E731
    if device == "mps":
        (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(X), "mps").steps()
        assert "reduce_grouped" in step["fusion"]["source"]
    got = [lumen.to_numpy(lumen.compile(f)(X)) for _ in range(2)]
    np.testing.assert_array_equal(got[0], got[1])
    want = lumen.to_numpy(lumen.compile(f, device="cpu")(lumen.from_numpy(x)))
    np.testing.assert_allclose(got[0], want, rtol=1e-5, atol=1e-5)


class UpcastNorm(lumen.nn.Module):
    weight: lumen.Tensor
    eps: float

    def __call__(self, x):
        h = x.float()
        h = h / F.sqrt(F.mean(h * h, -1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype=x.dtype)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("n", [300, 1024, 4096])
def test_upcast_rms_norm_is_one_kernel(device, n):
    try:
        lumen.zeros([1], device=device)
    except RuntimeError as e:
        pytest.skip(str(e))
    weight = lumen.empty([n], dtype="bfloat16", device="meta")
    # The norm's eps traced as a runtime scalar (a module float is baked in until varied).
    args = (UpcastNorm(weight, 1e-6), lumen.empty([8, n], dtype="bfloat16", device="meta"))
    graph = tracer._settled(lambda m, a: m(a), args, "cpu", {(0, ("eps",))}, set(), set(), portable=True, split=False)[
        0
    ]
    (step,) = lumen.graph_compiler.Plan(graph, device, parameters=[2], scalars=[1]).steps()
    assert step["label"].endswith("div → cast(float32 -> bfloat16) → broadcast_in_dim → mul"), step["label"]
    if device == "mps":
        source = step["fusion"]["source"]
        cached = n <= 8 * 256
        assert ("float kept0[" in source) == cached
        assert source.count("_load0(in0, j)") == (1 if cached else 2), source
    x, w = rand(8, n), rand(n, seed=1)
    out = {}
    for target in ("cpu", device):
        f = lumen.compile(lambda m, a: m(a), device=target)
        norm = UpcastNorm(weight, 1e-6)
        f(norm, lumen.empty([8, n], dtype="bfloat16", device="meta"))
        norm.load_state_dict({"weight": lumen.from_numpy(w).to(dtype="bfloat16")})
        y = f(norm, lumen.from_numpy(x).to(dtype="bfloat16"))
        out[target] = lumen.to_numpy(y.to(dtype="float32"))
    np.testing.assert_allclose(out[device], out["cpu"], rtol=2**-7, atol=2**-7)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
def test_a_weight_cast_in_a_square_norm_is_per_column(device):
    def f(x, w):
        h = x.float()
        return (h / F.sqrt(F.mean(h * h, -1, keepdim=True) + 1e-6) * w.float()).to(dtype="bfloat16")

    x, w = rand(64, 64), rand(64, seed=1)
    out = {}
    for target in ("cpu", device):
        try:
            X, W = (lumen.from_numpy(a).to(target).to(dtype="bfloat16") for a in (x, w))
        except RuntimeError as e:
            pytest.skip(str(e))
        out[target] = lumen.to_numpy(lumen.compile(f)(X, W).to(dtype="float32"))
    np.testing.assert_allclose(out[device], out["cpu"], rtol=2**-7, atol=2**-7)


def _layer_norm(a, w):
    xc = a - F.mean(a, -1, keepdim=True)
    return xc / F.sqrt(F.mean(xc * xc, -1, keepdim=True) + 1e-5) * w


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA, CUDA], indirect=True)
@pytest.mark.parametrize(
    "f",
    [
        lambda a, w: a / F.sqrt(F.mean(a * a, -1, keepdim=True) + 1e-6) * w,
        lambda a, w: a / F.sqrt(F.sum(a * a, -1, keepdim=True) + 1e-6) * w,
        lambda a, w: a * (1.0 / F.sqrt(F.mean(a * a, -1, keepdim=True))),
        lambda a, w: (lambda e: e / F.sum(e, -1, keepdim=True))(F.exp(a - F.amax(a, -1, keepdim=True))),
        _layer_norm,
    ],
    ids=["rms mean", "rms sum", "rms reciprocal", "softmax written out", "layer norm"],
)
def test_normalizations_are_one_row_kernel(device, f):
    x, w = rand(64, 300), rand(300, seed=1)
    try:
        X, W = lumen.from_numpy(x).to(device), lumen.from_numpy(w).to(device)
    except RuntimeError as e:
        pytest.skip(str(e))
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(X, W), device).steps()
    assert "reduce_" in step["label"], step["label"]
    assert step["extra_outputs"] == [], step["extra_outputs"]
    expected = lumen.to_numpy(lumen.compile(f, device="cpu")(lumen.from_numpy(x), lumen.from_numpy(w)))
    np.testing.assert_allclose(lumen.to_numpy(lumen.compile(f)(X, W)), expected, rtol=1e-5, atol=1e-5)


NORMALIZATIONS = [
    lambda a, w: a / F.sqrt(F.mean(a * a, -1, keepdim=True) + 1e-6) * w,
    lambda a, w: a / F.sqrt(F.sum(a * a, -1, keepdim=True) + 1e-6) * w,
    lambda a, w: a * (1.0 / F.sqrt(F.mean(a * a, -1, keepdim=True))),
    lambda a, w: (lambda e: e / F.sum(e, -1, keepdim=True))(F.exp(a - F.amax(a, -1, keepdim=True))),
    _layer_norm,
]


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize(
    "f", NORMALIZATIONS, ids=["rms mean", "rms sum", "rms reciprocal", "softmax written out", "layer norm"]
)
def test_normalizations_train_in_one_row_kernel(device, f):
    x, w, c = rand(64, 300), rand(300, seed=1), rand(64, 300, seed=2)
    try:
        X, W, C = (lumen.from_numpy(a).to(device) for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    grad = lumen.grad(lambda a, w, c: F.sum(f(a, w) * c), (0, 1))
    labels = [s["label"] for s in lumen.graph_compiler.Plan(lumen.make_graph(grad)(X, W, C), device).steps()]
    if "sqrt" in str(labels):
        assert sum("sqrt" in label for label in labels) == 1, labels
    got = lumen.compile(grad)(X, W, C)
    want = lumen.compile(grad, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, c)))
    for g, e in zip(got, want):
        np.testing.assert_allclose(lumen.to_numpy(g), lumen.to_numpy(e), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA, CUDA], indirect=True)
@pytest.mark.parametrize("n", [12000, 100003], ids=["whole", "chunked"])
@pytest.mark.parametrize(
    "f", NORMALIZATIONS, ids=["rms mean", "rms sum", "rms reciprocal", "softmax written out", "layer norm"]
)
def test_wide_rows_are_one_row_kernel(device, n, f):
    x, w, c = rand(4, n), rand(n, seed=1), rand(4, n, seed=2)
    try:
        X, W, C = (lumen.from_numpy(a).to(device) for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    if device == "cuda":
        (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(X, W), device).steps()
        assert "reduce_" in step["label"], step["label"]
    cpu = [lumen.from_numpy(a) for a in (x, w, c)]
    got = lumen.to_numpy(lumen.compile(f)(X, W).to("cpu"))
    np.testing.assert_allclose(got, lumen.to_numpy(lumen.compile(f, device="cpu")(*cpu[:2])), rtol=1e-4, atol=1e-6)
    if device == "cuda":
        return
    grad = lumen.grad(lambda a, w, c: F.sum(f(a, w) * c), (0, 1))
    for g, e in zip(lumen.compile(grad)(X, W, C), lumen.compile(grad, device="cpu")(*cpu)):
        e = lumen.to_numpy(e)
        np.testing.assert_allclose(lumen.to_numpy(g.to("cpu")), e, rtol=1e-4, atol=1e-4 * np.abs(e).max())


def assert_rows_not_kept(steps, shape):
    kept = {b for s in steps for b, _, t in s.get("extra_outputs", []) if t == shape}
    for s in steps:
        if s["output"][2] == shape:
            read = kept & {b for b, _, _ in s["inputs"]}
            assert not read, (read, s["label"])


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
def test_rms_norm_backward_recomputes_its_normalized_input(device):
    x, w, c = rand(128, 300), rand(300, seed=1), rand(128, 300, seed=2)

    def step(x, w, c):
        loss = F.sum(F.rms_norm(x, 300, w) * c)
        loss.backward()
        return loss, x.grad, w.grad

    try:
        X, W, C = (lumen.from_numpy(a).to(device) for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    steps = lumen.graph_compiler.Plan(lumen.make_graph(step)(X, W, C), device).steps()
    (forward,) = [s for s in steps if "sqrt" in s["label"]]
    written = [o[2] for o in forward["extra_outputs"]]
    assert [128, 1] in written, (written, forward["label"])
    assert_rows_not_kept(steps, [128, 300])
    got = lumen.compile(step)(X, W, C)
    want = lumen.compile(step, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, c)))
    for g, e in zip(got, want):
        np.testing.assert_allclose(lumen.to_numpy(g), lumen.to_numpy(e), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA, CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_row_sum_rounds_in_accum_dtype(device, dtype):
    rng = np.random.default_rng(0)
    a = np.abs(rng.standard_normal((16, 256)).astype(np.float32)) + 0.1
    try:
        x = lumen.from_numpy(a).to(device).to(dtype=dtype)
        cpu_x = lumen.from_numpy(a).to(dtype=dtype)
    except RuntimeError as e:
        pytest.skip(str(e))
    f = lambda t: t / F.sum(t, -1, keepdim=True)  # noqa: E731
    got = lumen.to_numpy(lumen.compile(f)(x).to(dtype="float32"))
    want = lumen.to_numpy(lumen.compile(f, device="cpu")(cpu_x).to(dtype="float32"))
    tol = 5e-2 if dtype == "bfloat16" else 1e-2
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol * np.abs(want).max())


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA, CUDA], indirect=True)
def test_wide_rms_norm_of_a_residual_kept_in_float32_fuses(device):
    m, d = 64, 1024
    x, w, r, g = rand(m, d), rand(d, d, seed=1) / 32, rand(m, d, seed=2), rand(d, seed=3)

    def block(x, w, r, g):
        s = F.matmul(x.bfloat16(), w.t().bfloat16(), "float32", "float32") + r
        f = s.bfloat16().float()
        return (f / F.sqrt(F.mean(f * f, -1, keepdim=True) + 1e-6) * g).bfloat16(), s

    try:
        args = [lumen.from_numpy(a).to(device) for a in (x, w, r, g)]
    except RuntimeError as e:
        pytest.skip(str(e))
    with lumen.config.compiler.patch(linear_reordering=True):
        if device == "cuda":
            steps = lumen.graph_compiler.Plan(lumen.make_graph(block)(*args), device).steps()
            assert any(s["scratch"] is not None for s in steps), [(s["label"], s["scratch"]) for s in steps]
        got = lumen.compile(block)(*args)
    want = lumen.compile(block, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, r, g)))
    for a, b in zip(got, want):
        a, b = (lumen.to_numpy(t.to("cpu").to(dtype="float32")) for t in (a, b))
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
def test_residual_read_by_an_rms_norm_and_the_loss_trains(device):
    x, w, r, g = rand(64, 64), rand(64, 64, seed=1) / 8, rand(64, 64, seed=2), rand(64, seed=3)

    def loss(x, w, r, g):
        h = (F.matmul(x.bfloat16(), w.t().bfloat16(), "float32", "float32") + r).bfloat16()
        f = h.float()
        n = f / F.sqrt(F.mean(f * f, -1, keepdim=True) + 1e-6) * g
        return F.sum(n) + F.sum(f)

    step = lumen.value_and_grad(loss, (0, 1, 2, 3))
    try:
        args = [lumen.from_numpy(a).to(device) for a in (x, w, r, g)]
    except RuntimeError as e:
        pytest.skip(str(e))
    got = lumen.compile(step)(*args)
    want = lumen.compile(step, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, r, g)))
    got, want = [got[0], *got[1]], [want[0], *want[1]]
    for a, b in zip(got, want):
        np.testing.assert_allclose(lumen.to_numpy(a.to("cpu")), lumen.to_numpy(b), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize(
    "f, kernels",
    [
        (lambda x, w, c: F.sum(F.rms_norm(x, 300, w) * c), 3),
        (lambda x, w, c: F.sum(_layer_norm(x, w) * c), 4),
        (lambda x, w, c: F.sum(F.softmax(x * w, -1) * c), None),
    ],
    ids=["rms norm", "layer norm", "softmax"],
)
def test_normalization_backwards_are_row_kernels(device, f, kernels):
    x, w, c = rand(64, 300), rand(300, seed=1), rand(64, 300, seed=2)
    try:
        X, W, C = (lumen.from_numpy(a).to(device) for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    grad = lumen.grad(f, (0, 1))
    if kernels is not None:
        steps = lumen.graph_compiler.Plan(lumen.make_graph(grad)(X, W, C), device).steps()
        assert len(steps) == kernels, [s["label"] for s in steps]
    got = lumen.compile(grad)(X, W, C)
    want = lumen.compile(grad, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, c)))
    for g, e in zip(got, want):
        np.testing.assert_allclose(lumen.to_numpy(g), lumen.to_numpy(e), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("n", [16, 64])
@pytest.mark.parametrize(
    "f",
    [
        lambda x, w, c: F.sum(F.rms_norm(x, x.shape[-1], w) * c),
        lambda x, w, c: F.sum((_layer_norm(x, w) + w) * c),
        lambda x, w, c: F.sum(F.softmax(x * w, -1) * c),
    ],
    ids=["rms norm", "layer norm", "softmax"],
)
def test_short_rows_are_a_simd_group_each(device, f, n):
    x, w, c = rand(1003, n), rand(n, seed=1), rand(1003, n, seed=2)
    try:
        X, W, C = (lumen.from_numpy(a).to(device) for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    grad = lumen.grad(f, (0, 1))
    if device == "mps":
        steps = lumen.graph_compiler.Plan(lumen.make_graph(grad)(X, W, C), "mps").steps()
        rows = [s for s in steps if s["fusion"] and "simd_sum" in s["fusion"]["source"]]
        assert rows, [s["label"] for s in steps]
    got = [[lumen.to_numpy(g) for g in lumen.compile(grad)(X, W, C)] for _ in range(2)]
    want = lumen.compile(grad, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, c)))
    for g, a, e in zip(*got, want):
        np.testing.assert_array_equal(g, a)
        np.testing.assert_allclose(g, lumen.to_numpy(e), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize(
    "f, sums",
    [
        (lambda x, w, c: F.sum(F.rms_norm(x, 64, w) * c), 1),
        (lambda x, w, c: F.sum((_layer_norm(x, w) + w) * c), 2),
    ],
    ids=["rms norm", "layer norm"],
)
def test_normalization_backwards_sum_weight_gradients_as_they_go(device, f, sums):
    x, w, c = rand(1024, 64), rand(64, seed=1), rand(1024, 64, seed=2)
    try:
        X, W, C = (lumen.from_numpy(a).to(device) for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    grad = lumen.grad(f, (0, 1))
    steps = lumen.graph_compiler.Plan(lumen.make_graph(grad)(X, W, C), device).steps()
    final = [s for s in steps if s["label"].startswith("reduce_sum") and s["inputs"][0][2] != [1024, 64]]
    assert len(final) == sums, [s["label"] for s in steps]
    groups = final[0]["inputs"][0][2]
    assert groups[1] == 64 and groups[0] < 1024 and all(s["inputs"][0][2] == groups for s in final)
    backward = [s for s in steps if any(o[2] == groups for o in s["extra_outputs"])]
    assert len(backward) == 1, [s["label"] for s in steps]
    assert sum(o[2] == groups for o in backward[0]["extra_outputs"]) == sums
    got = [lumen.to_numpy(g) for g in lumen.compile(grad)(X, W, C)]
    again = [lumen.to_numpy(g) for g in lumen.compile(grad)(X, W, C)]
    want = lumen.compile(grad, device="cpu")(*(lumen.from_numpy(a) for a in (x, w, c)))
    for g, a, e in zip(got, again, want):
        np.testing.assert_array_equal(g, a)
        np.testing.assert_allclose(g, lumen.to_numpy(e), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("spelling", ["div", "rsqrt", "sum"])
def test_written_out_rms_norm_is_differentiated_as_rms_norm(device, spelling):
    from lumen import prims

    rows, n = 128, 256
    x, w, c = rand(rows, n), rand(n, seed=1), rand(rows, n, seed=2)
    spellings = {
        "div": lambda h: h / F.sqrt(F.mean(h * h, -1, keepdim=True) + 1e-6),
        "rsqrt": lambda h: h * prims.rsqrt(F.mean(h**2, -1, keepdim=True) + 1e-6),
        "sum": lambda h: h / F.sqrt(F.sum(h * h, -1, keepdim=True) / n + 1e-6),
    }
    norm = spellings[spelling]

    def loss(x, w, c):
        return F.sum((norm(x.float()).bfloat16() * w * c).float())

    def step(x, w, c):
        return (loss(x, w, c), *lumen.grad(loss, (0, 1))(x, w, c))

    try:
        X, W, C = (lumen.from_numpy(a).to(device).to(dtype="bfloat16") for a in (x, w, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    xs, ws, cs = (lumen.to_numpy(t.to(dtype="float32").to("cpu")).astype(np.float64) for t in (X, W, C))
    inv = 1 / np.sqrt((xs * xs).mean(-1, keepdims=True) + 1e-6)
    d = cs * ws
    want = [inv * (d - xs * inv * (d * xs * inv).mean(-1, keepdims=True)), (cs * xs * inv).sum(0)]
    got = [lumen.to_numpy(g.to(dtype="float32").to("cpu")) for g in lumen.compile(step, device=device)(X, W, C)[1:]]
    for g, e in zip(got, want):
        np.testing.assert_allclose(g, e, atol=2e-2 * np.abs(e).max())
    if device != "cpu":
        steps = lumen.graph_compiler.Plan(lumen.make_graph(step)(X, W, C), device).steps()
        written = [o[2] for s in steps for o in s.get("extra_outputs", [])]
        assert [rows, 1] in written, written
        assert_rows_not_kept(steps, [rows, n])

    def kept(x):
        h = x.float()
        rms = F.sqrt(F.mean(h * h, -1, keepdim=True) + 1e-6)
        return h / rms, rms

    assert rms_norms(lumen.make_graph(lambda x: kept(x))(X)) == []


@pytest.mark.parametrize("device", [CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("n", [16, 64, 300, 4096])
def test_cuda_softmax_row_kernel(device, dtype, n):
    x = rand(64, n)
    cpu = lumen.from_numpy(x).to(dtype=dtype)
    try:
        X = cpu.to(device)
    except RuntimeError as e:
        pytest.skip(str(e))
    f = lambda a: F.softmax(a, -1)  # noqa: E731
    if dtype in ("float16", "bfloat16"):
        with pytest.raises(RuntimeError, match="convert to float32"):
            lumen.compile(f)(X)
        return
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(X), device).steps()
    assert "reduce_" in step["label"], step["label"]
    got = lumen.to_numpy(lumen.compile(f)(X).to(dtype="float32"))
    want = lumen.to_numpy(lumen.compile(f, device="cpu")(cpu))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", [CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("n", [64, 300, 4096])
@pytest.mark.parametrize(
    "f",
    [
        lambda x, w, b: w
        * (x.float() / F.sqrt(F.mean(x.float() * x.float(), -1, keepdim=True) + 1e-5)).to(dtype=x.dtype),
        lambda x, w, b: w
        * (
            (x.float() - F.mean(x.float(), -1, keepdim=True))
            / F.sqrt(F.mean((x.float() - F.mean(x.float(), -1, keepdim=True)) ** 2, -1, keepdim=True) + 1e-5)
        ).to(dtype=x.dtype)
        + b,
    ],
    ids=["rmsnorm-upcast", "layernorm-upcast"],
)
def test_cuda_upcast_norms_are_one_row_kernel(device, dtype, n, f):
    arrays = [rand(64, n, seed=0), rand(n, seed=1), rand(n, seed=2)]
    cpu = [lumen.from_numpy(a).to(dtype=dtype) for a in arrays]
    try:
        args = [a.to(device) for a in cpu]
    except RuntimeError as e:
        pytest.skip(str(e))
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(*args), device).steps()
    assert "reduce_" in step["label"], step["label"]
    tol = 5e-3 if dtype == "float16" else 2e-2
    got = lumen.to_numpy(lumen.compile(f)(*args).to(dtype="float32"))
    want = lumen.to_numpy(lumen.compile(f, device="cpu")(*cpu).to(dtype="float32"))
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", [CUDA], indirect=True)
def test_cuda_row_kernel_multiple_outputs(device):
    x = rand(64, 512)
    cpu = lumen.from_numpy(x)
    try:
        X = cpu.to(device)
    except RuntimeError as e:
        pytest.skip(str(e))

    def norm_with_mean(a):
        m = F.mean(a, -1, keepdim=True)
        return a - m, m

    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(norm_with_mean)(X), device).steps()
    assert "reduce_" in step["label"], step["label"]
    got = [lumen.to_numpy(t) for t in lumen.compile(norm_with_mean)(X)]
    want = [lumen.to_numpy(t) for t in lumen.compile(norm_with_mean, device="cpu")(cpu)]
    for g, e in zip(got, want):
        np.testing.assert_allclose(g, e, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", [CUDA], indirect=True)
def test_cuda_row_cluster_n_heuristic(device, monkeypatch):
    import cutlass
    from cutlass.base_dsl.enums import Arch

    from lumen.codegen.row.cuda.kernel import cluster_n_for, threads_per_row_for

    try:
        lumen.zeros([1], device=device)
    except RuntimeError as e:
        pytest.skip(str(e))
    # SM86 has no clusters; ensure cluster_n stays 1 for wide rows.
    dsl = cutlass.base_dsl.BaseDSL._get_dsl()
    monkeypatch.setattr(dsl, "get_arch_enum", lambda: Arch.sm_86)
    assert cluster_n_for(32768, 16, threads_per_row_for(32768)) == 1
    assert cluster_n_for(128, 32, threads_per_row_for(128)) == 1

    # Verify SM90 / SM100 / SM120 cluster selection matches QuACK's thresholds.
    for arch, expected in [
        (Arch.sm_80, 1),
        (Arch.sm_86, 1),
        (Arch.sm_90, 8),
        (Arch.sm_100, 8),
        (Arch.sm_120, 8),
    ]:
        monkeypatch.setattr(dsl, "get_arch_enum", lambda a=arch: a)
        assert cluster_n_for(128 * 1024, 16, threads_per_row_for(128 * 1024)) == expected
    monkeypatch.setattr(dsl, "get_arch_enum", lambda: Arch.sm_90)
    assert cluster_n_for(512 * 1024, 16, threads_per_row_for(512 * 1024)) == 16
    monkeypatch.setattr(dsl, "get_arch_enum", lambda: Arch.sm_120)
    assert cluster_n_for(512 * 1024, 16, threads_per_row_for(512 * 1024)) == 8
