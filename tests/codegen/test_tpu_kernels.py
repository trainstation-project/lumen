"""Tests for TPU kernels: dots and their merging and epilogues, flash attention, row and reduction kernels, elementwise fusions, gathers and code dumps."""

import numpy as np
import pytest

import lumen
import lumen.functional as F
from lumen.graph.tracing import prims


pytestmark = pytest.mark.tpu


def floats(t):
    """Copies ``t`` to the host as a float32 numpy array."""
    return lumen.to_numpy(t.to("cpu").to(dtype="float32"))


@pytest.mark.parametrize("dtype, tol", [("float32", 1e-5), ("bfloat16", 1e-2)])
@pytest.mark.parametrize("g, x", [([128, 256], [128, 512]), ([4096, 1024], [4096, 2048])])
def test_a_transposed_lhs(g, x, dtype, tol):
    """A dot with a transposed left operand matches numpy in float32 and bfloat16."""
    rng = np.random.default_rng(0)
    a, b = (tpu(rng.standard_normal(s, dtype=np.float32), dtype) for s in (g, x))
    y = lumen.compile(lambda a, b: F.matmul(a.t(), b, "float32", a.dtype))(a, b)
    expected = floats(a).T @ floats(b)
    assert np.abs(floats(y) - expected).max() <= tol * np.abs(expected).max()


@pytest.mark.parametrize(
    "lhs, rhs",
    [
        ([128, 512], [512, 512]),
        ([2048, 1024], [1024, 2048]),
        ([2, 16, 256], [2, 256, 256]),
    ],
)
def test_bfloat16_dots_split_their_words_by_parity(lhs, rhs):
    """bfloat16 dots, 2-D and batched, give bfloat16 results matching numpy."""
    rng = np.random.default_rng(0)
    x, w = (tpu(rng.standard_normal(s, dtype=np.float32), "bfloat16") for s in (lhs, rhs))
    y = lumen.compile(lambda x, w: F.matmul(x, w, "float32", x.dtype))(x, w)
    assert y.dtype == "bfloat16"
    expected = floats(x) @ floats(w)
    assert np.abs(floats(y) - expected).max() <= 1e-2 * np.abs(expected).max()


def test_a_dot_the_kernel_cannot_run_says_why():
    """An int32 dot fails to compile, saying the kernel needs float32 accumulation."""
    x, w = lumen.zeros([8, 128], "int32").to("tpu"), lumen.zeros([128, 128], "int32").to("tpu")
    with pytest.raises(RuntimeError, match="accumulating in float32"):
        lumen.compile(lambda x, w: F.matmul(x, w, "int32", "int32"))(x, w)


def test_programs_of_other_primitives_say_they_do_not_run_yet():
    """Outside a kernel, a TPU program runs dots, elementwise primitives,
    reductions and Pallas kernels: another primitive (a cumulative sum) fails
    to compile, saying it does not run on a TPU yet."""
    x = lumen.ones([8, 128]).to("tpu")
    with pytest.raises(RuntimeError, match="cumsum does not run on TPU yet"):
        lumen.compile(lambda a: lumen.functional.cumsum(a, 0), device="tpu")(x)


@pytest.mark.all_devices
def test_the_profiler_times_each_tpu_program():
    """``ProfilerActivity.TPU``: each step's kernel run, timed by libtpu's
    profiler, on its device's row, inside the op that launched it: its
    kernel named and typed as an MPS kernel is."""
    from lumen.profiler import ProfilerActivity, profile

    if lumen.tpu.device_count() < 2:
        pytest.skip("needs a second TPU (tpu:1)")
    x = lumen.ones([256, 512]).to("tpu:1")
    f = lumen.compile(lambda x: lumen.functional.exp(x) * x)
    f(x)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.TPU], record_shapes=True) as prof:
        f(x)
    events = prof.events()
    runs = [e for e in events if e["kind"] == "gpu"]
    assert [e["name"] for e in runs] == ["exp → mul"]
    assert [e["kernel"] for e in runs] == ["elementwise_f32_256x512"]
    ops = {e["id"]: e for e in events if e["kind"] == "op"}
    for run in runs:
        assert run["device"] == "tpu:1"
        assert run["outputs"] == [("float32", [256, 512])]
        assert run["duration_us"] > 0
        assert ops[run["parent"]]["name"] == run["name"]
    (row,) = [r for r in prof.key_averages() if r.key == "exp → mul"]
    assert row.count == 1 and row.self_device_time_total == pytest.approx(runs[0]["duration_us"], rel=1e-3)


def test_a_sum_over_a_middle_dimension_says_so():
    """A sum over a middle axis fails to compile, saying it does not run on TPU yet."""
    x = lumen.ones([4, 64, 128]).to("tpu")
    with pytest.raises(RuntimeError, match="reduce_sum does not run on TPU yet"):
        lumen.compile(lambda x: lumen.functional.sum(x, 1))(x)


class Projections(lumen.nn.Module):
    """Several projections of one input, each negated."""

    ws: list

    def __call__(self, x):
        """Returns ``-(x @ w.T)`` for each weight."""
        return [-F.matmul(x, w.t(), "float32", x.dtype) for w in self.ws]


@pytest.mark.parametrize("dtype, tol", [("float32", 1e-5), ("bfloat16", 1e-2)], ids=["float32", "bfloat16"])
@pytest.mark.parametrize("sizes", [[256, 128, 128], [512, 512], [1024, 2048]], ids=["qkv", "pair", "wide"])
def test_dots_of_one_input_merge_into_one_matmul(sizes, dtype, tol):
    """Dots sharing an input and packable weights merge into one matmul with their epilogues, and match numpy."""
    d, m = 256, 64
    meta = lambda *shape: lumen.empty(list(shape), dtype, "meta")
    make = lambda: Projections([meta(h, d) for h in sizes])
    graph = lumen.make_graph(lambda model, x: model(x))(make(), meta(m, d))
    params = list(range(1, len(sizes) + 1))
    plan = lumen.graph_compiler.Plan(graph, "tpu", parameters=params, packable=params)
    assert plan.packed == [(params, 0)]
    labels = [s["label"] for s in plan.steps()]
    rounded = "" if dtype == "float32" else " → cast(float32 -> bfloat16)"
    assert labels == [f"{len(sizes)}x dot_general" + rounded + " → neg" * len(sizes)], labels
    rng = np.random.default_rng(0)
    values = [lumen.from_numpy(rng.standard_normal([h, d], dtype=np.float32)).to(dtype=dtype) for h in sizes]
    model = make()
    f = lumen.compile(lambda model, x: model(x), device="tpu")
    f(model, meta(m, d))
    model.load_state_dict({f"ws.{k}": v for k, v in enumerate(values)})
    x = lumen.from_numpy(rng.standard_normal([m, d], dtype=np.float32)).to(dtype=dtype).to("tpu")
    ys = f(model, x)
    for y, w in zip(ys, values):
        expected = -(floats(x) @ floats(w).T)
        assert np.abs(floats(y) - expected).max() <= tol * np.abs(expected).max()


class CastProjections(lumen.nn.Module):
    """Projections of one input by float32 weights rounded to bfloat16 on the way to the matmul."""

    ws: list

    def __call__(self, x):
        """Returns ``x @ w.T.bfloat16()`` for each weight, in bfloat16."""
        return [F.matmul(x, w.t().bfloat16(), "float32", "bfloat16") for w in self.ws]


def test_cast_weights_an_update_also_reads_merge_into_one_matmul():
    """Projections whose float32 weights are cast to bfloat16 for the matmul
    and also updated in the same step (as an optimizer does) merge into one
    matmul: each weight is whole tile rows of the packed block, read and
    written in place. The products and the updated weights match numpy."""
    d, h, m = 640, 640, 1024
    meta = lambda *shape, dtype="float32": lumen.empty(list(shape), dtype, "meta")

    def step(model, x):
        """The projections negated, then each weight halved in place."""
        ys = [-y for y in model(x)]
        for w in model.ws:
            w.copy_(w * 0.5)
        return ys

    model = CastProjections([meta(h, d) for _ in range(3)])
    f = lumen.compile(step, device="tpu")
    f(model, meta(m, d, dtype="bfloat16"))
    rng = np.random.default_rng(0)
    values = [rng.standard_normal([h, d], dtype=np.float32) / 25 for _ in range(3)]
    model.load_state_dict({f"ws.{k}": lumen.from_numpy(v) for k, v in enumerate(values)})
    x = tpu(rng.standard_normal([m, d], dtype=np.float32), "bfloat16")
    ys = f(model, x)
    plan = f._plans[f._latest[0]][6][0][0]
    assert plan.packed == [([1, 2, 3], 0)], plan.packed
    assert any(s["label"].startswith("3x dot_general") for s in plan.steps()), [s["label"] for s in plan.steps()]
    for y, w, v in zip(ys, model.ws, values):
        expected = -(floats(x) @ floats(tpu(v, "bfloat16")).T)
        np.testing.assert_allclose(floats(y), expected, rtol=1e-2, atol=1e-2 * np.abs(expected).max())
        np.testing.assert_array_equal(lumen.to_numpy(w._placed("tpu").to("cpu")), v * 0.5)


def tpu(a, dtype="float32"):
    """Returns numpy array ``a`` as a ``dtype`` tensor on the TPU."""
    return lumen.from_numpy(a).to(dtype=dtype).to("tpu")


@pytest.mark.parametrize(
    "f, expected, labels",
    [
        (
            lambda x, w, r: lumen.functional.relu(F.matmul(x, w, "float32", x.dtype)),
            lambda x, w, r: np.maximum(x @ w, 0),
            ["dot_general → max"],
        ),
        (
            lambda x, w, r: (F.matmul(x, w, "float32", x.dtype) * 2.0 + r).to(dtype="bfloat16"),
            lambda x, w, r: (x @ w) * 2 + r,
            ["dot_general → mul → add → cast(float32 -> bfloat16)"],
        ),
        (
            lambda x, w, r: (
                F.matmul(x, w, "float32", x.dtype),
                lumen.functional.exp(F.matmul(x, w, "float32", x.dtype)) - r,
            ),
            lambda x, w, r: (x @ w, np.exp(x @ w) - r),
            ["dot_general → exp → sub"],
        ),
    ],
    ids=["relu", "residual and cast", "the dot's value read too"],
)
def test_a_dots_elementwise_consumers_are_its_epilogue(f, expected, labels):
    """Elementwise consumers of a dot (also when the dot's value is read too) run as its kernel's epilogue."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal([256, 512], dtype=np.float32), rng.standard_normal([512, 384], dtype=np.float32) / 16
    c = rng.standard_normal([256, 384], dtype=np.float32)
    meta = lambda *shape: lumen.empty(list(shape), "float32", "meta")
    graph = lumen.make_graph(f)(meta(256, 512), meta(512, 384), meta(256, 384))
    plan = lumen.graph_compiler.Plan(graph, "tpu")
    assert [s["label"] for s in plan.steps() if not s["label"].startswith(("full", "broadcast"))] == labels
    got = lumen.compile(f)(tpu(a), tpu(b), tpu(c))
    want = expected(a, b, c)
    for g, e in zip(got if isinstance(got, tuple) else [got], want if isinstance(want, tuple) else [want]):
        np.testing.assert_allclose(floats(g), e, rtol=1e-2, atol=1e-2 * np.abs(e).max())


class GatedPair(lumen.nn.Module):
    """SwiGLU gate ``silu(x @ w1.T) * (x @ w2.T)``."""

    w1: lumen.Tensor
    w2: lumen.Tensor

    def __call__(self, x):
        """Returns the gated product of the two projections of ``x``."""
        g, u = F.matmul(x, self.w1.t(), "float32", x.dtype), F.matmul(x, self.w2.t(), "float32", x.dtype)
        return g * lumen.functional.sigmoid(g) * u


class Product(lumen.nn.Module):
    """The elementwise product of three projections of one input."""

    ws: list

    def __call__(self, x):
        """Returns ``(x @ w0.T) * (x @ w1.T) * (x @ w2.T)``."""
        q, k, v = (F.matmul(x, w.t(), "float32", x.dtype) for w in self.ws)
        return q * k * v


@pytest.mark.parametrize("dtype, tol", [("float32", 1e-4), ("bfloat16", 2e-2)], ids=["float32", "bfloat16"])
@pytest.mark.parametrize(
    "make, steps, expected",
    [
        (
            lambda meta, h, d: GatedPair(meta(h, d), meta(h, d)),
            ["2x dot_general → logistic → mul → mul"],
            lambda x, ws: (lambda g, u: g / (1 + np.exp(-g)) * u)(x @ ws[0].T, x @ ws[1].T),
        ),
        (
            lambda meta, h, d: Product([meta(h, d) for _ in range(3)]),
            ["3x dot_general → mul → mul"],
            lambda x, ws: (x @ ws[0].T) * (x @ ws[1].T) * (x @ ws[2].T),
        ),
    ],
    ids=["swiglu", "three"],
)
def test_merged_members_combined_are_one_epilogue(make, steps, expected, dtype, tol):
    """Merged dots whose results combine elementwise run as one kernel with one epilogue, and match numpy."""
    d, h, m = 256, 512, 64
    meta = lambda *shape: lumen.empty(list(shape), dtype, "meta")
    model = make(meta, h, d)
    n = len(list(model.named_parameters()))
    graph = lumen.make_graph(lambda model, x: model(x))(model, meta(m, d))
    params = list(range(1, n + 1))
    plan = lumen.graph_compiler.Plan(graph, "tpu", parameters=params, packable=params)
    assert plan.packed == [(params, 0)]
    rounded = "" if dtype == "float32" else " → cast(float32 -> bfloat16)"
    assert [s["label"] for s in plan.steps()] == [
        label.replace("dot_general", "dot_general" + rounded) for label in steps
    ]
    rng = np.random.default_rng(0)
    ws = [rng.standard_normal([h, d], dtype=np.float32) / 16 for _ in range(n)]
    x = rng.standard_normal([m, d], dtype=np.float32)
    f = lumen.compile(lambda model, x: model(x), device="tpu")
    f(model, meta(m, d))
    names = [name for name, _ in model.named_parameters()]
    model.load_state_dict({name: lumen.from_numpy(w).to(dtype=dtype) for name, w in zip(names, ws)})
    xd = tpu(x, dtype)
    wd = [floats(lumen.from_numpy(w).to(dtype=dtype)) for w in ws]
    want = expected(floats(xd), wd)
    np.testing.assert_allclose(floats(f(model, xd)), want, rtol=tol, atol=tol * np.abs(want).max())


class QKV(lumen.nn.Module):
    """Query, key and value projections of one input."""

    ws: list

    def __call__(self, x):
        """Returns ``x @ w.T`` for each weight."""
        return [F.matmul(x, w.t(), "float32", x.dtype) for w in self.ws]


@pytest.mark.parametrize("d, h, m", [(256, 256, 128), (640, 640, 1024)], ids=["one column block", "five"])
def test_projections_backward_merges_into_two_dots(d, h, m):
    """The backward of three projections merges into one dot for the weight
    gradients and one for the input's, without concatenates. The weight
    gradients' dot splits its rows into the three weights' and writes each
    weight's column blocks only on its own rows' steps (with several, a
    weight's later steps once wrote blocks it never computed)."""
    meta = lambda *shape: lumen.empty(list(shape), "float32", "meta")

    def step(model, x, g):
        """Backpropagates ``g`` through ``q * k * v`` and returns the weight and input gradients."""
        q, k, v = model(x)
        (q * k * v).backward(g)
        return [w.grad for w in model.ws] + [x.grad]

    graph = lumen.make_graph(step)(QKV([meta(h, d) for _ in range(3)]), meta(m, d), meta(m, h))
    plan = lumen.graph_compiler.Plan(graph, "tpu", parameters=[2, 3, 4], packable=[2, 3, 4])
    assert plan.packed == [([2, 3, 4], 0)]
    labels = [s["label"] for s in plan.steps()]
    [label for label in labels if "dot_general" in label]
    assert labels == ["3x dot_general" + " → mul" * 5, "3x dot_general", "dot_general"], labels
    assert not any("concatenate" in label for label in labels), labels
    rng = np.random.default_rng(0)
    ws = [rng.standard_normal([h, d], dtype=np.float32) / 16 for _ in range(3)]
    x, g = rng.standard_normal([m, d], dtype=np.float32), rng.standard_normal([m, h], dtype=np.float32)
    model = QKV([meta(h, d) for _ in range(3)])
    f = lumen.compile(step, device="tpu")
    f(model, meta(m, d), meta(m, h))
    model.load_state_dict({f"ws.{i}": lumen.from_numpy(w) for i, w in enumerate(ws)})
    got = [floats(t) for t in f(model, tpu(x), tpu(g))]
    q, k, v = (x @ w.T for w in ws)
    dq, dk, dv = g * k * v, g * q * v, g * q * k
    expected = [dq.T @ x, dk.T @ x, dv.T @ x, dq @ ws[0] + dk @ ws[1] + dv @ ws[2]]
    for a, b in zip(got, expected):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(b).max())


class SwiGLU(lumen.nn.Module):
    """SwiGLU MLP ``(silu(x @ w1.T) * (x @ w3.T)) @ w2.T``."""

    w1: lumen.Tensor
    w3: lumen.Tensor
    w2: lumen.Tensor

    def __call__(self, x):
        """Returns the SwiGLU MLP of ``x``."""
        g, u = F.matmul(x, self.w1.t(), "float32", x.dtype), F.matmul(x, self.w3.t(), "float32", x.dtype)
        return F.matmul(g * lumen.functional.sigmoid(g) * u, self.w2.t(), "float32", x.dtype)


def test_a_swiglu_backward_merges_its_gate_and_up():
    """A SwiGLU backward merges the gate and up projections' dots, without concatenates, and matches numpy."""
    d, h, m = 256, 512, 128
    meta = lambda *shape: lumen.empty(list(shape), "float32", "meta")

    def step(model, x, dy):
        """Backpropagates ``dy`` through the MLP and returns the gradients of its weights and ``x``."""
        model(x).backward(dy)
        return [model.w1.grad, model.w3.grad, model.w2.grad, x.grad]

    make = lambda: SwiGLU(meta(h, d), meta(h, d), meta(d, h))
    graph = lumen.make_graph(step)(make(), meta(m, d), meta(m, d))
    plan = lumen.graph_compiler.Plan(graph, "tpu", parameters=[2, 3, 4], packable=[2, 3, 4])
    assert plan.packed == [([2, 3], 0)]
    labels = [s["label"] for s in plan.steps()]
    assert len(labels) == 5 and labels[0].startswith("2x dot_general →") and "2x dot_general" in labels, labels
    assert not any("concatenate" in label for label in labels), labels
    rng = np.random.default_rng(0)
    w1, w3, w2 = (rng.standard_normal(s, dtype=np.float32) / 16 for s in ([h, d], [h, d], [d, h]))
    x, dy = (rng.standard_normal([m, d], dtype=np.float32) for _ in range(2))
    model = make()
    f = lumen.compile(step, device="tpu")
    f(model, meta(m, d), meta(m, d))
    model.load_state_dict({"w1": lumen.from_numpy(w1), "w3": lumen.from_numpy(w3), "w2": lumen.from_numpy(w2)})
    got = [floats(t) for t in f(model, tpu(x), tpu(dy))]
    g, u = x @ w1.T, x @ w3.T
    s = 1 / (1 + np.exp(-g))
    dh = dy @ w2
    dg, du = dh * u * (s + g * s * (1 - s)), dh * g * s
    for a, b in zip(got, [dg.T @ x, du.T @ x, dy.T @ (g * s * u), dg @ w1 + du @ w3]):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(b).max())


def _attention_reference(q, k, v, causal):
    """Numpy attention over ``[batch, seq, heads, head_dim]`` inputs, repeating key/value heads for grouped queries."""
    b, s, n, h = q.shape
    group = n // k.shape[2]
    k, v = np.repeat(k, group, axis=2), np.repeat(v, group, axis=2)
    scores = np.einsum("bqnh,bknh->bnqk", q, k) / np.sqrt(h)
    if causal:
        scores = np.where(np.triu(np.ones((s, s), bool), 1), -np.inf, scores)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bnqk,bknh->bqnh", p, v)


@pytest.mark.parametrize("dtype, tol", [("float32", 2e-4), ("bfloat16", 3e-2)], ids=["float32", "bfloat16"])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("n, nkv", [(4, 4), (4, 2)], ids=["mha", "gqa"])
def test_flash_attention_is_one_kernel_each_way(causal, n, nkv, dtype, tol):
    """Flash attention forward is one kernel and its backward two, for full and causal, MHA and GQA, with no step
    moving heads between them (`layout_assignment`: the forward writes its output as the backward and the caller read
    it); gradients match finite differences."""
    b, s, h = 2, 256, 128
    rng = np.random.default_rng(0)
    q, g = (tpu(rng.standard_normal([b, s, n * h], dtype=np.float32), dtype) for _ in range(2))
    k, v = (tpu(rng.standard_normal([b, s, nkv * h], dtype=np.float32), dtype) for _ in range(2))

    def attention(q, k, v):
        """Returns flash attention over ``q``, ``k``, ``v`` split into heads of size ``h``, heads merged back."""
        heads = [t.reshape(b, s, -1, h) for t in (q, k, v)]
        return F.flash_attention(*heads, is_causal=causal).reshape(b, s, n * h)

    def step(q, k, v, g):
        """Returns the attention output and the gradients of ``q``, ``k`` and ``v`` for cotangent ``g``."""
        o = attention(q, k, v)
        o.backward(g)
        return o, q.grad, k.grad, v.grad

    meta = lambda *shape: lumen.empty(list(shape), dtype, "meta")
    graph = lumen.make_graph(step)(meta(b, s, n * h), meta(b, s, nkv * h), meta(b, s, nkv * h), meta(b, s, n * h))
    labels = [st["label"] for st in lumen.graph_compiler.Plan(graph, "tpu").steps()]
    assert labels.count("flash_attention") == 1, labels
    assert sum(label.startswith("flash_attention_backward") for label in labels) == 2, labels
    assert not any(label in ("transpose", "reshape") for label in labels), labels
    o, dq, dk, dv = (floats(t) for t in lumen.compile(step)(q, k, v, g))
    q, k, v, g = (floats(t) for t in (q, k, v, g))
    heads = [t.reshape(b, s, -1, h) for t in (q, k, v)]
    want = _attention_reference(*heads, causal).reshape(b, s, n * h)
    np.testing.assert_allclose(o, want, atol=tol * np.abs(want).max())
    # Each gradient is checked along a random direction against a central difference.
    eps = 1e-3
    for x, got in ((0, dq), (1, dk), (2, dv)):
        args = [t.copy() for t in (q, k, v)]
        direction = rng.standard_normal(args[x].shape).astype(np.float32)
        args[x] = args[x] + eps * direction
        hi = (_attention_reference(*[t.reshape(b, s, -1, h) for t in args], causal).reshape(b, s, n * h) * g).sum()
        args[x] = args[x] - 2 * eps * direction
        lo = (_attention_reference(*[t.reshape(b, s, -1, h) for t in args], causal).reshape(b, s, n * h) * g).sum()
        np.testing.assert_allclose((got * direction).sum(), (hi - lo) / (2 * eps), rtol=100 * tol)


def _softmax(x):
    """Numpy softmax over the last axis."""
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _layer_norm(x, w, b):
    """Layer norm over the last axis with weight ``w`` and bias ``b``, in lumen ops."""
    mean = F.mean(x, -1, keepdim=True)
    centered = x - mean
    return centered / F.sqrt(F.mean(centered * centered, -1, keepdim=True) + 1e-5) * w + b


@pytest.mark.parametrize(
    "f, expected, rounded",
    [
        (lambda x, w, b: F.softmax(x, -1), lambda x, w, b: _softmax(x), False),
        (
            lambda x, w, b: F.rms_norm(x, 512, w),
            lambda x, w, b: x / np.sqrt((x * x).mean(-1, keepdims=True) + np.finfo(np.float32).eps) * w,
            False,
        ),
        (
            _layer_norm,
            lambda x, w, b: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * w + b,
            False,
        ),
        (
            lambda x, w, b: F.rms_norm(x.bfloat16().float(), 512, w).bfloat16(),
            lambda x, w, b: x / np.sqrt((x * x).mean(-1, keepdims=True) + np.finfo(np.float32).eps) * w,
            True,
        ),
    ],
    ids=["softmax", "rms_norm", "layer_norm", "rms_norm bfloat16"],
)
def test_a_normalization_is_one_row_kernel(f, expected, rounded):
    """A normalization diamond (XLA's ``SoftmaxRewriterTriton``: a row's
    reductions and the elementwise work around them) runs as one kernel
    over blocks of whole rows, its weight read once for every row."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal([4, 64, 512], dtype=np.float32)
    w, b = rng.standard_normal([512], dtype=np.float32), rng.standard_normal([512], dtype=np.float32)
    meta = lambda *shape: lumen.empty(list(shape), "float32", "meta")
    graph = lumen.make_graph(f)(meta(4, 64, 512), meta(512), meta(512))
    assert len(lumen.graph_compiler.Plan(graph, "tpu").steps()) == 1
    tpu = lambda a: lumen.from_numpy(a).to("tpu")
    got = floats(lumen.compile(f)(tpu(x), tpu(w), tpu(b)))
    want = expected(floats(lumen.from_numpy(x).to(dtype="bfloat16")) if rounded else x, w, b)
    np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2)


def test_a_softmax_backward_is_one_row_kernel():
    """A softmax's backward runs as one row kernel and matches the analytic gradient."""
    rng = np.random.default_rng(0)
    x, dy = (rng.standard_normal([256, 512], dtype=np.float32) for _ in range(2))

    def grad(x, dy):
        """Returns the gradient of ``sum(softmax(x) * dy)`` with respect to ``x``."""
        return lumen.grad(lambda x: F.sum(F.softmax(x, -1) * dy))(x)

    meta = lumen.empty([256, 512], "float32", "meta")
    assert len(lumen.graph_compiler.Plan(lumen.make_graph(grad)(meta, meta), "tpu").steps()) == 1
    got = floats(lumen.compile(grad)(lumen.from_numpy(x).to("tpu"), lumen.from_numpy(dy).to("tpu")))
    p = _softmax(x)
    np.testing.assert_allclose(got, p * (dy - (p * dy).sum(-1, keepdims=True)), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize(
    "shape, dims",
    [
        ([512, 1024], -1),
        ([4, 64, 1024], -1),
        ([512, 1024], 0),
        ([4, 64, 1024], (0, 1)),
        ([512, 1024], (0, 1)),
        ([4096], 0),
        ([32, 32, 640], 0),
        ([2, 3, 16, 256], (0, 1)),
    ],
    ids=["rows", "rows 3d", "columns", "columns 3d", "total", "total 1d", "slabs", "slabs 4d"],
)
@pytest.mark.parametrize("op", ["sum", "max"])
def test_a_reduction_is_one_kernel(op, shape, dims, dtype):
    """A reduction over the last axis (rows), every other axis (columns),
    leading axes (slabs) or all of them (total) runs as the reduce template,
    one kernel with its operand's cast."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal(shape, dtype=np.float32)
    if op == "sum":
        f = lambda x: F.sum(x.float(), dims)  # noqa: E731
        want = lambda x: x.sum(dims)  # noqa: E731
    else:
        f = lambda x: F.amax(x, dims)  # noqa: E731
        want = lambda x: x.max(dims)  # noqa: E731
    x = lumen.from_numpy(a).to(dtype=dtype).to("tpu")
    meta = lumen.empty(shape, dtype, "meta")
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(meta), "tpu").steps()
    got = floats(lumen.compile(f)(x))
    np.testing.assert_allclose(got, want(floats(x)), rtol=1e-2 if dtype == "bfloat16" else 1e-5, atol=1e-2)


@pytest.mark.parametrize(
    "f, ref, shapes",
    [
        (lambda x, y, s: [x * s, y * s + 1], lambda x, y, s: [x * s, y * s + 1], [[1984, 640], [1984, 640], []]),
        (lambda x, r: [F.exp(x - r), x * r], lambda x, r: [np.exp(x - r), x * r], [[1024, 1984], [1024, 1]]),
        (lambda x, r: F.sum(F.exp(x - r), -1), lambda x, r: np.exp(x - r).sum(-1), [[1024, 1984], [1024, 1]]),
        (
            lambda x, r: F.sum(F.exp(x - r.reshape(1024, 1)), -1),
            lambda x, r: np.exp(x - r[:, None]).sum(-1),
            [[1024, 1984], [1024]],
        ),
        (
            lambda x: F.amax(x, -1) + F.log(F.sum(F.exp(x - F.amax(x, -1).reshape(1024, 1)), -1)),
            lambda x: x.max(-1) + np.log(np.exp(x - x.max(-1, keepdims=True)).sum(-1)),
            [[1024, 1984]],
        ),
    ],
    ids=["shared scalar", "shared column", "column into a sum", "flat row into a sum", "max then logsumexp"],
)
def test_a_broadcast_fuses_into_every_kernel_reading_it(f, ref, shapes):
    """A broadcast is never a kernel of its own: one read by several
    kernels is copied into each, and a reduction reading a per-row value
    (a column, or a flat row reshaped to one) runs as a row kernel, which
    reads and writes per-row values flat. Each result matches numpy."""
    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s).astype(np.float32) for s in shapes]
    graph = lumen.make_graph(f)(*[lumen.empty(s, "float32", "meta") for s in shapes])
    labels = [s["label"] for s in lumen.graph_compiler.Plan(graph, "tpu").steps()]
    assert not any(label in ("broadcast_in_dim", "reshape") for label in labels), labels
    got = lumen.compile(f)(*[tpu(a) for a in args])
    got, want = (v if isinstance(v, list) else [v] for v in (got, ref(*args)))
    for a, b in zip(got, want):
        np.testing.assert_allclose(floats(a), b, rtol=1e-5, atol=1e-5 * np.abs(b).max())


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
@pytest.mark.parametrize("shape, dims", [([512, 1024], (0, 1)), ([4096], 0)], ids=["total", "total 1d"])
def test_an_integer_maximum_over_everything_is_exact(shape, dims, dtype):
    """A 32-bit integer's maximum over every axis is exact, though the
    kernel reduces through float32 (each 16-bit half of a value exact in
    float32): 16777217 is not taken for 16777216, nor the largest value
    for a neighbour; an unsigned maximum starts from 0."""
    info = np.iinfo(dtype)
    rng = np.random.default_rng(0)
    for low, high in [(info.min, info.max), (0, 1 << 20)]:
        a = rng.integers(low, high, shape, dtype=dtype)
        a.flat[:2] = [16777216, 16777217] if high > 16777217 else [5, 7]
        got = lumen.to_numpy(lumen.compile(lambda x: F.amax(x, dims))(lumen.from_numpy(a).to("tpu")))
        assert got == a.max(), (got, a.max())


@pytest.mark.parametrize("dtype", ["float32", "int32"])
@pytest.mark.parametrize(
    "shape, indices, axis",
    [
        ([3, 40, 300], [2, 33, 260], 2),
        ([3, 40, 300], [2, 50, 260], 1),
        ([5, 24, 200], [9, 20, 130], 0),
        ([20, 1000], [17, 700], 1),
        ([300, 64], [500, 60], 0),
    ],
    ids=["last", "second-last", "outer", "rows", "columns"],
)
def test_take_along_axis_reads_the_tiles_in_place(shape, indices, axis, dtype):
    """``take_along_axis`` (``F.gather``) on TPU reads the operand where it
    lies in its tiles, never flattened: along the last axis a register of
    128 columns at a time (300 and 1000 columns, three and eight
    registers), along the second-last a register of 8 rows at a time (40
    and 300 rows), along an earlier axis one block per position; each
    value exactly NumPy's."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape).astype(np.float32)
    x = x if dtype == "float32" else (x * 1000).astype(np.int32)
    ids = rng.integers(0, shape[axis], indices).astype(np.int32)
    t = lumen.from_numpy(x).to("tpu")
    got = lumen.compile(lambda x, i: F.gather(x, axis, i))(t, lumen.from_numpy(ids).to("tpu"))
    want = np.take_along_axis(
        x[tuple(slice(n) if d != axis else slice(None) for d, n in enumerate(indices))], ids, axis
    )
    np.testing.assert_array_equal(lumen.to_numpy(got.to("cpu")), want)


def test_a_strided_view_into_a_compiled_call_says_why():
    """A transposed TPU tensor passed to a compiled program fails with an
    error saying strided TPU views aren't supported (its tiles are laid out
    by the shape it was made with, which a view doesn't keep), not a
    crash."""
    x = lumen.from_numpy(np.ones((6, 5, 4), np.float32)).to("tpu").transpose(0, 2)
    with pytest.raises(ValueError, match="a strided view on tpu is not supported"):
        lumen.compile(lambda x: x * 2.0)(x)


def test_an_integer_power_keeps_its_exponents_parity():
    """``x ** n`` of a bfloat16 or float32 ``x`` and an int32 ``n`` takes
    its sign from ``n``'s parity: ``(-1) ** 257`` is -1 (257 is 256 in
    bfloat16), ``(-0.0) ** -1`` is -inf; its magnitude ``|x| ** n``
    rounded once."""
    n = np.array([257, 256, 3, 2, -1, -3, 0, 1 << 25 | 1] * 128, dtype=np.int32)
    x = np.array([-1.0, -1.0, -2.0, -2.0, -0.0, -0.5, -3.0, -1.0] * 128, dtype=np.float32)
    for dtype in ("float32", "bfloat16"):
        got = floats(lumen.compile(lambda x, n: x**n)(tpu(x, dtype), tpu(n, "int32")))
        exact = np.power(x.astype(np.float64), n.astype(np.float64)).astype(np.float32)
        want = floats(lumen.from_numpy(exact).to(dtype=dtype))
        np.testing.assert_array_equal(np.signbit(got), np.signbit(want))
        np.testing.assert_allclose(got, want, rtol=1e-2 if dtype == "bfloat16" else 1e-6)


def test_a_reductions_prologue_and_epilogue_are_its_kernel():
    """``mean(x * x) * 2`` over rows: the product read in blocks, the mean's
    division and the scale on the results, one kernel."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal([512, 1024], dtype=np.float32)
    f = lambda x: F.mean(x.float() * x.float(), -1) * 2.0  # noqa: E731
    meta = lumen.empty([512, 1024], "bfloat16", "meta")
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(meta), "tpu").steps()
    x = lumen.from_numpy(a).to(dtype="bfloat16").to("tpu")
    b = floats(x)
    np.testing.assert_allclose(floats(lumen.compile(f)(x)), (b * b).mean(-1) * 2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "f, expected, shapes",
    [
        (lambda x, v: x - v.reshape(1024, 1), lambda x, v: x - v[:, None], [[1024, 2048], [1024]]),
        (lambda x, v: x + v, lambda x, v: x + v, [[1024, 2048], [2048]]),
        (lambda x, v: x[64:128] * 2.0, lambda x, v: x[64:128] * 2, [[1024, 2048], [8]]),
        (lambda x, v: x.transpose(0, 1) * 2.0, lambda x, v: x.transpose(1, 0, 2, 3) * 2, [[4, 8, 64, 128], [8]]),
        (
            lambda x, v: x + prims.iota("int32", (1024, 2048), 1).float(),
            lambda x, v: x + np.arange(2048, dtype=np.float32),
            [[1024, 2048], [8]],
        ),
    ],
    ids=["a value a row", "a value a column", "slice", "transpose", "iota"],
)
def test_layout_is_an_elementwise_fusions_index_maps(f, expected, shapes):
    """Broadcasts, slices at whole blocks, transposes of major dimensions
    and iota in an elementwise fusion: each operand read in blocks of its own (where the
    layout puts them), one kernel."""
    rng = np.random.default_rng(0)
    x, v = (rng.standard_normal(s, dtype=np.float32) for s in shapes)
    metas = [lumen.empty(s, "float32", "meta") for s in shapes]
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(*metas), "tpu").steps()
    got = floats(lumen.compile(f)(lumen.from_numpy(x).to("tpu"), lumen.from_numpy(v).to("tpu")))
    np.testing.assert_array_equal(got, expected(x, v))


def test_independent_small_elementwise_fusions_are_one_kernel():
    """Horizontal fusion: elementwise fusions of one shape that don't read each other run
    as one kernel writing each its output."""
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal([256, 512], dtype=np.float32) for _ in range(4)]

    def f(a, b, c, d):
        """Returns four independent elementwise results of ``a``, ``b``, ``c`` and ``d``."""
        return a * 2.0 + 1.0, F.exp(b), c - d, d * d

    metas = [lumen.empty([256, 512], "float32", "meta")] * 4
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(*metas), "tpu").steps()
    got = lumen.compile(f)(*(lumen.from_numpy(x).to("tpu") for x in xs))
    a, b, c, d = xs
    for g, want in zip(got, [a * 2 + 1, np.exp(b), c - d, d * d]):
        np.testing.assert_allclose(floats(g), want, rtol=1e-6)


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_an_attentions_elementwise_consumers_are_its_epilogue(training):
    """A cast and a scale of attention's output are its kernel's epilogue,
    applied to each output block: one kernel in inference; in training the
    kernel also writes the raw output (heads merged) its backward reads.
    The same values as unfused."""
    b, s, n, h = 2, 256, 4, 128
    rng = np.random.default_rng(0)
    q, k, v, g = (tpu(rng.standard_normal([b, s, n * h], dtype=np.float32), "bfloat16") for _ in range(4))
    g = g.to(dtype="float32")

    def attention(q, k, v):
        """Returns causal flash attention over ``q``, ``k``, ``v``, heads merged, cast to float32 and halved."""
        heads = [t.reshape(b, s, n, h) for t in (q, k, v)]
        return F.flash_attention(*heads, is_causal=True).reshape(b, s, n * h).float() * 0.5

    def step(q, k, v, g):
        """Returns the attention output, and in training also the input gradients for cotangent ``g``."""
        e = attention(q, k, v)
        if not training:
            return (e,)
        e.backward(g)
        return e, q.grad, k.grad, v.grad

    meta = [lumen.empty(list(t.shape), str(t.dtype), "meta") for t in (q, k, v, g)]
    labels = [st["label"] for st in lumen.graph_compiler.Plan(lumen.make_graph(step)(*meta), "tpu").steps()]
    assert labels[0] == "flash_attention → reshape → cast(bfloat16 -> float32) → mul", labels
    assert len(labels) == (4 if training else 1), labels
    got = [floats(t) for t in lumen.compile(step)(q, k, v, g)]
    with lumen.config.compiler.patch(contraction_epilogues=False):
        want = [floats(t) for t in lumen.compile(step)(q, k, v, g)]
    for a, w in zip(got, want):
        np.testing.assert_array_equal(a, w)


@pytest.mark.parametrize("h", [64, 128])
def test_attention_writes_its_heads_where_the_output_projection_reads_them(h):
    """Attention writes its heads in token order, where the output projection reads them: 128-wide heads a lane
    block each, 64-wide ones two to a block, written one after the other. No transpose or reshape kernel runs
    between attention and the projection. The same values as numpy."""
    b, s, n, nkv = 1, 256, 4, 2
    rng = np.random.default_rng(0)
    q = tpu(rng.standard_normal([b, s, n * h], dtype=np.float32), "bfloat16")
    k, v = (tpu(rng.standard_normal([b, s, nkv * h], dtype=np.float32), "bfloat16") for _ in range(2))
    wo = tpu(rng.standard_normal([256, n * h], dtype=np.float32) / np.sqrt(n * h), "bfloat16")

    def block(q, k, v, wo):
        """Returns causal flash attention over ``q``, ``k``, ``v`` split into heads, heads merged and projected."""
        heads = [t.reshape(b, s, -1, h) for t in (q, k, v)]
        a = F.flash_attention(*heads, is_causal=True).reshape(b, s, n * h)
        return F.matmul(a, wo.t(), "float32", "bfloat16")

    meta = [lumen.empty(list(t.shape), str(t.dtype), "meta") for t in (q, k, v, wo)]
    labels = [st["label"] for st in lumen.graph_compiler.Plan(lumen.make_graph(block)(*meta), "tpu").steps()]
    assert labels[labels.index("flash_attention") + 1 :] == ["dot_general → cast(float32 -> bfloat16)"], labels
    got = floats(lumen.compile(block)(q, k, v, wo))
    q, k, v, wo = (floats(t) for t in (q, k, v, wo))
    attention = _attention_reference(*[t.reshape(b, s, -1, h) for t in (q, k, v)], True).reshape(b, s, n * h)
    want = attention @ wo.T
    np.testing.assert_allclose(got, want, atol=3e-2 * np.abs(want).max())


@pytest.mark.parametrize("h", [64, 128])
def test_decode_attention_writes_its_heads_as_the_output_projections_row(h):
    """A decode step's attention (one query a head) writes its heads side by side in the row the output projection
    reads, not as the rows of a matrix: no reshape kernel between attention and the projection. The CPU's values."""
    n, nkv, tokens, pos = 4, 2, 32, 5
    rng = np.random.default_rng(0)
    q = rng.standard_normal([1, 1, n, h], dtype=np.float32)
    caches = [rng.standard_normal([1, nkv, tokens, h], dtype=np.float32) for _ in range(2)]
    wo = rng.standard_normal([256, n * h], dtype=np.float32) / np.sqrt(n * h)

    def step(q, cache_k, cache_v, wo, pos):
        """Returns decode attention of ``q`` over the caches' keys up to ``pos``, heads merged and projected."""
        a = F.attention_decode(q, cache_k.transpose(1, 2), cache_v.transpose(1, 2), pos)
        return F.matmul(a.reshape(1, 1, n * h), wo.t(), "float32", "bfloat16")

    def run(device):
        """``step``'s result on ``device``, and its compiled function."""
        f = lumen.compile(step, device=device)
        args = [lumen.from_numpy(a).to(dtype="bfloat16").to(device) for a in (q, *caches, wo)]
        return f, floats(f(*args, lumen.tensor(pos, dtype=lumen.int32, device=device)))

    _, want = run("cpu")
    f, got = run("tpu")
    np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2)
    labels = [s["label"] for s in list(f._plans.values())[-1][6][0][0].steps()]
    assert labels[labels.index("flash_attention") + 1 :] == ["dot_general → cast(float32 -> bfloat16)"], labels


def test_dump_code_writes_each_launchs_pallas_and_mosaic(tmp_path):
    """``dump_code`` writes each launch's Mosaic MLIR and a Pallas script that rebuilds it: an elementwise fusion's script
    is its generated program."""
    x = lumen.ones([256, 512]).to("tpu")
    f = lumen.compile(lambda x: F.exp(x) * x)
    f(x)
    (loop,) = f.dump_code(tmp_path)
    text = loop.read_text()
    assert loop.suffix == ".mlir" and text.startswith("// step 0: exp → mul\n") and "math.exp" in text
    pallas = loop.with_name(loop.stem + ".pallas.py")
    script = pallas.read_text()
    assert "def program(device):" in script and 'prims.bind("exp", x0)' in script
    scope = {}
    exec(script, scope)
    assert scope["mosaic"] in text
    assert not (tmp_path / "pallas").exists()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "int32"])
@pytest.mark.parametrize(
    "vocab, width, ids",
    [(1000, 256, [64]), (20000, 512, [4, 256]), (300, 128, [2, 3]), (2048, 8192, [8, 128]), (100, 384, [3, 8, 16])],
)
def test_an_embeddings_lookup_is_its_rows_exactly(vocab, width, ids, dtype):
    """An embedding lookup returns the table's rows bit for bit, NaNs, infinities and subnormals included."""
    rng = np.random.default_rng(0)
    table = rng.standard_normal([vocab, width], dtype=np.float32)
    table[:4, :2] = [[np.nan, -0.0], [np.inf, 0.0], [-np.inf, -1.0], [1e-40, -1e-40]]
    index = rng.integers(0, vocab, ids).astype(np.int32)
    index.flat[: min(4, index.size)] = np.arange(min(4, index.size))
    t = lumen.from_numpy(table if dtype != "int32" else table.view(np.int32)).to(dtype=dtype).to("tpu")
    meta = (lumen.empty([vocab, width], dtype, "meta"), lumen.empty(ids, "int32", "meta"))
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(lambda t, i: t[i])(*meta), "tpu").steps()
    got = lumen.compile(lambda t, i: t[i])(t, lumen.from_numpy(index).to("tpu"))
    assert got.device == "tpu:0" and list(got.shape) == [*ids, width]
    exact = "float32" if dtype == "bfloat16" else dtype
    host = lumen.to_numpy(t.to("cpu").to(dtype=exact))
    np.testing.assert_array_equal(
        lumen.to_numpy(got.to("cpu").to(dtype=exact)).view(np.uint8), host[index].view(np.uint8)
    )


def test_the_transformers_embedding_runs_on_tpu():
    """A transformer's token-plus-position embedding runs on TPU and matches numpy exactly."""
    batch, seq, vocab, dim = 4, 128, 512, 256
    rng = np.random.default_rng(0)
    tokens, positions = rng.standard_normal([vocab, dim], dtype=np.float32), rng.standard_normal(
        [seq, dim], dtype=np.float32
    )
    ids = rng.integers(0, vocab, [batch, seq]).astype(np.int32)

    def embed(t, p, i):
        """Returns the embedded tokens ``i`` plus positions, flattened to ``[batch * seq, dim]``."""
        return (t[i] + p).reshape(batch * seq, dim)

    got = lumen.compile(embed)(tpu(tokens), tpu(positions), lumen.from_numpy(ids).to("tpu"))
    np.testing.assert_array_equal(floats(got), (tokens[ids] + positions).reshape(batch * seq, dim))


@pytest.mark.parametrize(
    "dtype, width, ids, kernel",
    [
        ("float32", 768, [4, 300], "gather_sparse_core_f32"),
        ("int32", 1024, [3, 7, 5], "gather_sparse_core_i32"),
        ("float32", 128, [1], "gather_sparse_core_f32"),
        ("float32", 8192, [4, 256], "gather_f32"),
        ("bfloat16", 1024, [4, 256], "gather_bf16"),
    ],
)
def test_32_bit_tables_are_gathered_on_the_sparse_core(dtype, width, ids, kernel, tmp_path):
    """32-bit tables of moderate width are gathered by the SparseCore kernel, others by the TensorCore gather; values exact."""
    rng = np.random.default_rng(0)
    table = rng.standard_normal([2000, width], dtype=np.float32)
    index = rng.integers(0, 2000, ids).astype(np.int32)
    t = lumen.from_numpy(table if dtype != "int32" else table.view(np.int32)).to(dtype=dtype).to("tpu")
    f = lumen.compile(lambda t, i: t[i])
    got = f(t, lumen.from_numpy(index).to("tpu"))
    exact = "float32" if dtype == "bfloat16" else dtype
    want = lumen.to_numpy(t.to("cpu").to(dtype=exact))[index]
    np.testing.assert_array_equal(lumen.to_numpy(got.to("cpu").to(dtype=exact)).view(np.uint8), want.view(np.uint8))
    (launched,) = f.dump_code(tmp_path)
    assert kernel in launched.name, launched.name


def _rms(x, w):
    """Numpy RMS norm over the last axis with weight ``w``."""
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.finfo(np.float32).eps) * w


@pytest.mark.parametrize("flat", [False, True], ids=["ids", "flattened ids"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("ids", [[1, 1], [1, 42], [1, 64]])
def test_an_embedding_lookup_joins_the_norm_reading_it(ids, dtype, flat):
    """An embedding lookup feeding an RMS norm (a transformer's first) runs in the norm's row kernel, which fetches
    the table's rows itself: one step, the looked-up rows still returned bit for bit (the residual stream) and the
    norm as numpy's. A lookup at flattened ids reshaped back (Llama's) joins too."""
    vocab, width = 1000, 256
    rng = np.random.default_rng(len(ids) + ids[-1])
    table = rng.standard_normal([vocab, width], dtype=np.float32)
    table[:2, :2] = [[-0.0, np.inf], [1e-40, -1e-40]]
    index = rng.integers(0, vocab, ids).astype(np.int32)
    index.flat[:2] = [0, 1][: index.size]
    weight = rng.standard_normal([width], dtype=np.float32)

    def f(t, i, w):
        """The looked-up rows and their RMS norm in float32."""
        h = t[i.reshape(-1)].reshape(*i.shape, -1) if flat else t[i]
        return h, F.rms_norm(h.float(), width, w)

    meta = (
        lumen.empty([vocab, width], dtype, "meta"),
        lumen.empty(ids, "int32", "meta"),
        lumen.empty([width], "float32", "meta"),
    )
    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(f)(*meta), "tpu").steps()
    assert step["label"].startswith("gather"), step["label"]
    t = lumen.from_numpy(table).to(dtype=dtype).to("tpu")
    h, y = lumen.compile(f)(t, lumen.from_numpy(index).to("tpu"), lumen.from_numpy(weight).to("tpu"))
    rows = lumen.to_numpy(t.to("cpu").to(dtype="float32"))[index]
    np.testing.assert_array_equal(lumen.to_numpy(h.to("cpu").to(dtype="float32")).view(np.uint8), rows.view(np.uint8))
    finite = np.isfinite(rows).all(-1)
    np.testing.assert_allclose(lumen.to_numpy(y.to("cpu"))[finite], _rms(rows, weight)[finite], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "f, expected, dtype, shapes",
    [
        (
            lambda x, a, w, r: F.rms_norm(F.matmul(x, a, "float32", "float32"), 1024, w),
            lambda x, a, w, r: _rms(x @ a, w),
            "float32",
            ([512, 256], [256, 1024], [1024], [512, 1024]),
        ),
        (
            lambda x, a, w, r: F.softmax(F.matmul(x, a.t(), "float32", "float32"), -1),
            lambda x, a, w, r: _softmax(x @ a.T),
            "float32",
            ([256, 512], [2048, 512], [2048], [256, 2048]),
        ),
        (
            lambda x, a, w, r: _layer_norm(F.matmul(x, a, "float32", "float32") + r.float(), w.float(), w.float()),
            lambda x, a, w, r: (
                lambda h: (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5) * w + w
            )(x @ a + r),
            "bfloat16",
            ([2, 128, 1024], [1024, 768], [768], [2, 128, 768]),
        ),
    ],
    ids=["rms_norm", "softmax", "layer_norm bfloat16"],
)
def test_a_dots_row_diamond_is_its_epilogue(f, expected, dtype, shapes):
    """A row normalization of a dot's result runs as the dot's epilogue and matches numpy."""
    rng = np.random.default_rng(0)
    arrays = [rng.standard_normal(s, dtype=np.float32) / (8 if i == 1 else 1) for i, s in enumerate(shapes)]
    metas = [lumen.empty(s, dtype, "meta") for s in shapes]
    step = lumen.graph_compiler.Plan(lumen.make_graph(f)(*metas), "tpu").steps()[-1]
    assert step["label"].startswith("dot_general → "), step["label"]
    got = floats(lumen.compile(f)(*(tpu(a, dtype) for a in arrays)))
    rounded = [floats(tpu(a, dtype)) for a in arrays]
    np.testing.assert_allclose(got, expected(*rounded), rtol=2e-2 if dtype == "bfloat16" else 1e-4, atol=1e-3)


def test_a_dot_read_elsewhere_keeps_its_own_kernel():
    """A dot whose result is also read by another consumer is not fused into the row kernel's epilogue."""

    def f(x, a, w):
        """Returns the RMS norm of ``x @ a`` and the doubled product."""
        y = F.matmul(x, a, "float32", "float32")
        return F.rms_norm(y, 1024, w), y * 2.0

    metas = [lumen.empty(s, "float32", "meta") for s in ([256, 256], [256, 1024], [1024])]
    labels = [s["label"] for s in lumen.graph_compiler.Plan(lumen.make_graph(f)(*metas), "tpu").steps()]
    assert not any(label.startswith("dot_general → mul → reduce_sum") for label in labels), labels


@pytest.mark.parametrize("dtype", ["int32", "float32"])
@pytest.mark.parametrize(
    "shape, to",
    [([1, 32, 32], [1024]), ([5, 7], [35]), ([35], [5, 7]), ([2, 3, 40], [12, 20])],
    ids=["targets", "flatten", "unflatten", "last dim"],
)
def test_a_small_reshape_between_tiles_moves_each_value(shape, to, dtype):
    """A small 32-bit reshape the tiled copy can't do (it moves values
    between tiles: to or from one dimension, or changing the last one)
    copies each value to its row-major place through SMEM, exactly."""
    x = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    got = lumen.compile(lambda a: (a + 1).reshape(*to))(lumen.from_numpy(x).to("tpu"))
    np.testing.assert_array_equal(lumen.to_numpy(got.to("cpu")), (x + 1).reshape(to))


class _GatedMLP(lumen.autograd.Function):
    """``(sigmoid(x @ wg.T) * (x @ wu.T)) @ wd.T`` with a hand-written backward that saves bfloat16 activations
    (the transformer example's MLP)."""

    @staticmethod
    def forward(ctx, x, wg, wu, wd):
        """The gated MLP of ``x``, saving the gate and up activations in bfloat16."""
        g = F.matmul(x, wg.t().bfloat16(), accum_dtype="float32", output_dtype="float32")
        u = F.matmul(x, wu.t().bfloat16(), accum_dtype="float32", output_dtype="float32")
        g_sig = F.sigmoid(g)
        h = g_sig * u
        g_sig, u, h = g_sig.bfloat16(), u.bfloat16(), h.bfloat16()
        ctx.save_for_backward(x, g_sig, u, wg, wu, wd)
        return F.matmul(h, wd.t().bfloat16(), "float32", "float32")

    @staticmethod
    def backward(ctx, dy):
        """Gradients of ``x`` and of the weights, recomputing ``h`` from the saved activations."""
        x, g_sig, u, wg, wu, wd = ctx.saved_tensors
        g_sig_f32, u_f32 = g_sig.float(), u.float()
        h = (g_sig_f32 * u_f32).bfloat16()
        dy = dy.bfloat16()
        dh = F.matmul(dy, wd.bfloat16(), "float32", "float32")
        dwd = F.matmul(dy.t(), h, "float32", "float32")
        du = (dh.float() * g_sig_f32).bfloat16()
        dg_sig = dh * u_f32
        dg = (dg_sig.float() * g_sig_f32 * (1 - g_sig_f32)).bfloat16()
        dx = F.matmul(dg, wg.bfloat16(), "float32", "float32") + F.matmul(du, wu.bfloat16(), "float32", "float32")
        dwg = F.matmul(dg.t(), x, "float32", "float32")
        dwu = F.matmul(du.t(), x, "float32", "float32")
        return dx.bfloat16(), dwg, dwu, dwd


def test_a_gated_mlp_backward_writes_each_output_it_fuses():
    """The gated MLP's hand-written backward leaves a constant nothing reads
    (its ``1 - g``'s ones, which the dot's epilogue makes again): horizontal
    fusion drops it rather than merging it as an output no step writes,
    which once wrote it over the gate's gradient. Each weight's gradient is
    the CPU's."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1024, 640)).astype(np.float32)
    wg, wu = (rng.standard_normal((256, 640)).astype(np.float32) / 25 for _ in range(2))
    wd = rng.standard_normal((640, 256)).astype(np.float32) / 16
    c = rng.standard_normal((1024, 640)).astype(np.float32)

    def step(x, wg, wu, wd, c):
        """The weights' gradients of ``sum(mlp(x) * c)``."""
        F.sum(_GatedMLP.apply(x.bfloat16(), wg, wu, wd) * c).backward()
        return [wg.grad, wu.grad, wd.grad]

    got, want = (
        [
            lumen.to_numpy(t.to("cpu"))
            for t in lumen.compile(step)(*[lumen.from_numpy(a).to(d) for a in (x, wg, wu, wd, c)])
        ]
        for d in ("tpu", "cpu")
    )
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-2 * np.abs(b).max())


class _SelfAttention(lumen.nn.Module):
    """Causal self-attention written as math on ``[batch * seq, dim]`` with bfloat16 matmuls (the transformer
    example's), then its output projection."""

    wq: lumen.Tensor
    wk: lumen.Tensor
    wv: lumen.Tensor
    wo: lumen.Tensor

    def __call__(self, x, batch, heads):
        """Attends ``x`` of ``batch`` sequences with ``heads`` heads."""
        tokens, dim = x.shape
        q, k, v = (
            F.matmul(x.bfloat16(), w.t().bfloat16(), accum_dtype="float32", output_dtype="bfloat16")
            .reshape(batch, tokens // batch, heads, dim // heads)
            .transpose(-2, -3)
            for w in (self.wq, self.wk, self.wv)
        )
        x = F.matmul(q, k.transpose(-1, -2), accum_dtype="float32", output_dtype="float32")
        x = F.softmax(x, dim=-1).to("bfloat16")
        x = F.matmul(x, v, accum_dtype="float32", output_dtype="bfloat16").transpose(-2, -3)
        return F.matmul(x.reshape(tokens, dim), self.wo.t().bfloat16(), "float32", "float32")


def test_a_trained_attention_writes_its_heads_where_the_projection_reads_them():
    """Trained, an attention's forward kernel writes its output where the output projection reads it (heads side by
    side in each token's row) and its backward kernels read it there too (`layout_assignment`): no step moves heads
    between them. The weights' gradients are the CPU's."""
    tokens, dim, batch, heads = 64, 640, 2, 5
    meta = lambda *shape: lumen.empty(list(shape), "float32", "meta")

    def step(m, x, c):
        """The weights' gradients of ``sum(attention(x) * c)``."""
        F.sum(m(x, batch, heads) * c).backward()
        return [m.wq.grad, m.wk.grad, m.wv.grad, m.wo.grad]

    rng = np.random.default_rng(0)
    values = [rng.standard_normal([dim, dim]).astype(np.float32) / 25 for _ in range(4)]
    x, c = (rng.standard_normal([tokens, dim]).astype(np.float32) for _ in range(2))
    got = {}
    for device in ("tpu", "cpu"):
        model = _SelfAttention(*[meta(dim, dim) for _ in range(4)])
        f = lumen.compile(step, device=device)
        f(model, meta(tokens, dim), meta(tokens, dim))
        model.load_state_dict({n: lumen.from_numpy(v) for n, v in zip(("wq", "wk", "wv", "wo"), values)})
        got[device] = [floats(t) for t in f(model, *[lumen.from_numpy(a).to(device) for a in (x, c)])]
        if device == "tpu":
            labels = [s["label"] for s in f._plans[f._latest[0]][6][0][0].steps()]
            assert labels.count("flash_attention") == 1, labels
            assert not any(label in ("transpose", "reshape") for label in labels), labels
    for a, b in zip(got["tpu"], got["cpu"]):
        np.testing.assert_allclose(a, b, rtol=5e-2, atol=5e-2 * np.abs(b).max())


@pytest.mark.parametrize("transposed", [False, True], ids=["w", "w.T"])
def test_a_weights_cast_runs_in_the_prologue_of_each_matmul_reading_it(transposed):
    """A float32 weight cast to bfloat16 for two matmuls (a forward and an input gradient's) is cast in each matmul's
    prologue, block by block as fetched (cheaper, by `codegen::devices::tpu::cost`, than a cast kernel and bfloat16
    reads): the matmuls read float32 and no step casts alone. The products match numpy's of the rounded operands."""
    rng = np.random.default_rng(0)
    x, g = (rng.standard_normal([1024, 640]).astype(np.float32) for _ in range(2))
    w = rng.standard_normal([640, 640]).astype(np.float32) / 25

    def f(x, g, w):
        """``x @ w.T`` and ``g @ w`` (or ``x @ w`` and ``g @ w.T``), the weight cast once."""
        wb = w.bfloat16()
        a, b = (wb.t(), wb) if transposed else (wb, wb.t())
        return [F.matmul(x.bfloat16(), a, "float32", "float32"), F.matmul(g.bfloat16(), b, "float32", "float32")]

    meta = [lumen.empty([1024, 640], "float32", "meta")] * 2 + [lumen.empty([640, 640], "float32", "meta")]
    steps = lumen.graph_compiler.Plan(lumen.make_graph(f)(*meta), "tpu").steps()
    # The activations' casts, read by one matmul each, go into the prologues too.
    cast = "cast(float32 -> bfloat16)"
    assert [s["label"] for s in steps] == [f"{cast} → {cast} → dot_general"] * 2, steps
    assert all(dtype == "float32" for s in steps for _, dtype, _ in s["inputs"]), steps
    got = [floats(t) for t in lumen.compile(f)(tpu(x), tpu(g), tpu(w))]
    rounded = lambda a: floats(tpu(a, "bfloat16"))  # noqa: E731
    wr = rounded(w)
    want = [rounded(x) @ (wr.T if transposed else wr), rounded(g) @ (wr if transposed else wr.T)]
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3 * np.abs(b).max())


@pytest.mark.parametrize("m, d, dtype", [(8, 2048, "bfloat16"), (256, 1024, "float32")])
def test_a_matmul_reads_the_weight_block_the_kernel_before_it_started(m, d, dtype):
    """Each matmul after the first takes its first weight block from the window the matmul before it started
    (``prefetch_weights``): the results match numpy and are the same bits as without it."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal([m, d], dtype=np.float32)
    ws = [rng.standard_normal([d, d], dtype=np.float32) / np.sqrt(d) for _ in range(3)]

    def f(x, w1, w2, w3):
        """Three matmuls, each reading the one before's output."""
        h = F.relu(F.matmul(x, w1, "float32", x.dtype))
        h = F.exp(F.matmul(h, w2, "float32", x.dtype) * 0.01)
        return F.matmul(h, w3, "float32", x.dtype)

    args = [tpu(a, dtype) for a in [x, *ws]]
    got = {}
    for on in [True, False]:
        with lumen.config.compiler.patch(prefetch_weights=on):
            got[on] = floats(lumen.compile(f)(*args))
    want = np.exp(np.maximum(x @ ws[0], 0) @ ws[1] * 0.01) @ ws[2]
    np.testing.assert_array_equal(got[True], got[False])
    np.testing.assert_allclose(got[True], want, rtol=1e-2, atol=1e-2 * np.abs(want).max())
