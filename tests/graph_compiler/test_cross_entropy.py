import re

import numpy as np
import pytest
from helpers import CPU, CUDA, MPS, TPU, TRITON_CUDA

import lumen
import lumen.functional as F


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("n, vocab", [(64, 16), (16, 16), (300, 1000), (128, 32000)])
def test_cross_entropy_is_one_row_kernel(device, n, vocab):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((n, vocab)) * 3).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int64)
    c = rng.standard_normal(n).astype(np.float32)

    def step(x, t, c):
        loss = F.cross_entropy(x, t)
        F.sum(loss * c).backward()
        return loss, x.grad

    try:
        X, T, C = (lumen.from_numpy(a).to(device) for a in (x, t, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    if device == "mps":
        (forward,) = lumen.graph_compiler.Plan(lumen.make_graph(F.cross_entropy)(X, T), "mps").steps()
        assert forward["output"][2] == [n] and "reduce_max" in forward["label"], forward["label"]
        source = forward["fusion"]["source"]
        assert source.count("for (uint c") + source.count("for (uint e = 0") == 1, source
        steps = lumen.graph_compiler.Plan(lumen.make_graph(step)(X, T, C), "mps").steps()
        assert [s["output"][2] for s in steps] == [[n, vocab]], [s["label"] for s in steps]
        assert [o[2] for o in steps[0]["extra_outputs"]] == [[n]], steps[0]["label"]
    m = x.max(-1, keepdims=True).astype(np.float64)
    lse = (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[:, 0]
    hit = np.zeros_like(x, dtype=np.float64)
    hit[np.arange(n), t] = 1
    loss, grad = (lumen.to_numpy(v) for v in lumen.compile(step)(X, T, C))
    np.testing.assert_allclose(loss, lse - x[np.arange(n), t], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad, (np.exp(x - lse[:, None]) - hit) * c[:, None], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("rows_read", ["its own", "every row's"])
@pytest.mark.parametrize("n, vocab", [(64, 16), (128, 32000)])
def test_cross_entropy_gradient_reading_the_losses(device, n, vocab, rows_read):
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((n, vocab)) * 3).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int64)
    of = {"its own": lambda loss: F.sum(loss * loss), "every row's": lambda loss: F.mean(loss) * F.mean(loss)}

    def step(x, t):
        loss = F.cross_entropy(x, t)
        of[rows_read](loss).backward()
        return loss, x.grad

    try:
        X, T = (lumen.from_numpy(a).to(device) for a in (x, t))
    except RuntimeError as e:
        pytest.skip(str(e))
    if device == "mps":
        steps = lumen.graph_compiler.Plan(lumen.make_graph(step)(X, T), "mps").steps()
        labels = [s["label"] for s in steps]
        if rows_read == "its own":
            assert [s["output"][2] for s in steps] == [[n, vocab]], labels
        else:
            assert [s["output"][2] for s in steps] == [[n], [n], [n, vocab]], labels
            assert [o[2] for o in steps[0]["extra_outputs"]] == [[n]] and "reduce" not in steps[2]["label"], labels
    xr = x.astype(np.float64)
    m = xr.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(xr - m).sum(-1, keepdims=True)))[:, 0]
    hit = np.zeros_like(xr)
    hit[np.arange(n), t] = 1
    loss = lse - xr[np.arange(n), t]
    g = 2 * loss[:, None] if rows_read == "its own" else 2 * loss.mean() / n
    _, grad = (lumen.to_numpy(v) for v in lumen.compile(step)(X, T))
    np.testing.assert_allclose(grad, g * (np.exp(xr - lse[:, None]) - hit), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA, TPU], indirect=True)
@pytest.mark.parametrize(
    "n, d, vocab, dtype", [(5, 16, 7, "float32"), (300, 64, 1000, "float32"), (128, 256, 32000, "bfloat16")]
)
def test_linear_cross_entropy(device, n, d, vocab, dtype):
    if device == "cpu" and vocab > 1000:
        pytest.skip("slow on the CPU")
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int32)
    c = rng.standard_normal(n).astype(np.float32)

    def loss(h, w, t):
        return F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t)

    def step(h, w, t, c):
        losses = loss(h, w, t)
        F.sum(losses * c).backward()
        return losses, h.grad, w.grad

    try:
        H, W, T, C = (lumen.from_numpy(a).to(device) for a in (h, w, t, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    H, W = H.to(dtype=dtype), W.to(dtype=dtype)
    if device in ("mps", "cuda"):
        steps = lumen.graph_compiler.Plan(lumen.make_graph(loss)(H, W, T), device).steps()
        assert steps[0]["label"] == "linear_cross_entropy" and steps[0]["output"][2] == [2, n], steps
    hr, wr = (lumen.to_numpy(v.to(dtype="float32")).astype(np.float64) for v in (H, W))
    x = hr @ wr.T
    m = x.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[:, 0]
    hit = np.zeros_like(x)
    hit[np.arange(n), t] = 1
    dx = (np.exp(x - lse[:, None]) - hit) * c[:, None]
    losses, dh, dw = (lumen.to_numpy(v.to(dtype="float32")) for v in lumen.compile(step)(H, W, T, C))
    np.testing.assert_allclose(losses, lse - x[np.arange(n), t], rtol=1e-5, atol=1e-5)
    tol = dict(rtol=1e-4, atol=1e-5) if dtype == "float32" else dict(rtol=2e-2, atol=2e-3)
    np.testing.assert_allclose(dh, dx @ wr, **tol)
    np.testing.assert_allclose(dw, dx.T @ hr, **tol)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("n, d, vocab", [(64, 32, 16), (256, 128, 32000)])
def test_cross_entropy_of_a_matmul_is_linear_cross_entropy(device, n, d, vocab):
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int64)

    def loss(h, w, t):
        return F.cross_entropy(F.matmul(h, w.t().bfloat16(), "float32", "float32"), t)

    def both(h, w, t):
        logits = F.matmul(h, w.t().bfloat16(), "float32", "float32")
        return F.cross_entropy(logits, t), logits

    try:
        H, W, T = (lumen.from_numpy(a).to(device) for a in (h, w, t))
    except RuntimeError as e:
        pytest.skip(str(e))
    H = H.to(dtype="bfloat16")
    steps = lumen.graph_compiler.Plan(lumen.make_graph(loss)(H, W, T), device).steps()
    assert "linear_cross_entropy" in [s["label"] for s in steps], [s["label"] for s in steps]
    assert all(s["output"][2] != [n, vocab] for s in steps), [s["label"] for s in steps]
    if device == "mps":
        steps = lumen.graph_compiler.Plan(lumen.make_graph(both)(H, W, T), "mps").steps()
        assert "linear_cross_entropy" not in [s["label"] for s in steps], [s["label"] for s in steps]
    hr = lumen.to_numpy(H.to(dtype="float32")).astype(np.float64)
    wr = lumen.to_numpy(W.to(dtype="bfloat16").to(dtype="float32")).astype(np.float64)
    x = hr @ wr.T
    m = x.max(-1, keepdims=True)
    want = (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[:, 0] - x[np.arange(n), t]
    np.testing.assert_allclose(lumen.to_numpy(lumen.compile(loss)(H, W, T)), want, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(lumen.to_numpy(lumen.compile(both)(H, W, T)[0]), want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("reduce", ["mean", "weighted", "squared"])
@pytest.mark.parametrize(
    "n, d, vocab, chunks, head",
    [
        (64, 32, 16, 4, "bfloat16"),
        (1000, 256, 5000, 8, "bfloat16"),
        (1024, 64, 1984, 32, "float32"),
        (64, 32, 16, 1, "bfloat16"),
    ],
)
def test_chunked_linear_cross_entropy(device, n, d, vocab, chunks, reduce, head):
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int64)
    c = (rng.random(n) / n).astype(np.float32)

    def trained(f):
        def step(h, w, t, c):
            losses = f(h, w, t)
            of = {
                "mean": lambda: F.mean(losses),
                "weighted": lambda: F.sum(losses * c),
                "squared": lambda: F.mean(losses) * F.mean(losses),
            }
            loss = of[reduce]()
            loss.backward()
            return loss, h.grad, w.grad

        return step

    def unfused(h, w, t):
        w = w.bfloat16() if head == "float32" else w
        return F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t)

    try:
        H, W, T, C = (lumen.from_numpy(a).to(device) for a in (h, w, t, c))
    except RuntimeError as e:
        pytest.skip(str(e))
    H, W = H.to(dtype="bfloat16"), W.to(dtype=head)
    step = trained(unfused)
    config = lumen.config.compiler
    with config.patch(fused_linear_cross_entropy_num_chunks=chunks):
        plan = lumen.graph_compiler.Plan(lumen.make_graph(step)(H, W, T, C), device)
        got = [lumen.to_numpy(v.to(dtype="float32")) for v in lumen.compile(step)(H, W, T, C)]
    chunk = -(-n // chunks) if chunks else n
    sizes = [min(chunk, n - start) for start in range(0, n, chunk)]
    # A cotangent reading every row's loss leaves the losses whole: one chunk of every row.
    if reduce == "squared":
        sizes = [n]
    steps = plan.steps()
    labels = [s["label"] for s in steps]
    # The program the chunks are measured against runs its cross entropy whole.
    with config.patch(fused_linear_cross_entropy_num_chunks=0):
        baseline = lumen.graph_compiler.Plan(lumen.make_graph(trained(unfused))(H, W, T, C), device)
    if len(sizes) == 1:

        def kernels(labels):
            parts = [p for label in labels for p in label.split(" | ")]
            return sorted(p for p in parts if not re.fullmatch(r"(\d+x )?(full|dynamic_update_slice)", p))

        assert kernels(labels) == kernels(s["label"] for s in baseline.steps()), labels
    else:
        assert all(s["output"][2] != [n, vocab] for s in steps), labels
        assert "linear_cross_entropy" not in labels, labels
        logits = [s["output"][2][0] for s in steps if s["label"] == "dot_general" and s["output"][2][1:] == [vocab]]
        rows = [
            s
            for s in steps
            if s["output"][2][1:] == [vocab] and [o[2] for o in s.get("extra_outputs", [])] == [s["output"][2][:1]]
        ]
        # A row this narrow runs in its matmul's kernel.
        one = vocab <= 64
        assert sorted(logits) == ([] if one else sorted(sizes)), labels
        assert sorted(s["output"][2][0] for s in rows) == sorted(sizes), labels
        assert all(("dot_general" in s["label"]) == one for s in rows), labels
        if vocab > d:
            assert plan.workspace_bytes < baseline.workspace_bytes / 2, (
                plan.workspace_bytes,
                baseline.workspace_bytes,
            )
    want = [lumen.to_numpy(v.to(dtype="float32")) for v in lumen.compile(trained(unfused))(H, W, T, C)]
    np.testing.assert_allclose(got[0], want[0], rtol=1e-6)
    for g, e in zip(got[1:], want[1:]):
        np.testing.assert_allclose(g, e, rtol=2.0**-7, atol=2.0**-7 * np.abs(e).max())


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
def test_chunked_gradients_alone_keep_no_logits(device):
    rng = np.random.default_rng(0)
    n, d, vocab, chunks = 256, 64, 1024, 4
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int32)
    loss = lambda h, w, t: F.sum(F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t))  # noqa: E731
    grads = lumen.grad(loss, (0, 1))
    try:
        H, W, T = (lumen.from_numpy(a).to(device) for a in (h, w, t))
    except RuntimeError as e:
        pytest.skip(str(e))
    want = [lumen.to_numpy(g) for g in lumen.compile(grads)(H, W, T)]
    config = lumen.config.compiler
    with config.patch(fused_linear_cross_entropy_num_chunks=chunks):
        plan = lumen.graph_compiler.Plan(lumen.make_graph(grads)(H, W, T), device)
        got = [lumen.to_numpy(g) for g in lumen.compile(grads)(H, W, T)]
    labels = [s["label"] for s in plan.steps()]
    assert all(s["output"][2] != [n, vocab] for s in plan.steps()), labels
    assert labels.count("linear_cross_entropy") == 1, labels
    for g, e in zip(got, want):
        np.testing.assert_allclose(g, e, rtol=1e-4, atol=1e-4 * np.abs(e).max())


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("n, vocab", [(6, 5), (64, 1000)])
def test_cross_entropy_ignores_rows(device, n, vocab):
    rng = np.random.default_rng(0)
    ignore = -100
    x = (rng.standard_normal((n, vocab)) * 3).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int64)
    t[::3] = ignore
    g = rng.standard_normal(n).astype(np.float32)
    kept = t != ignore
    safe = np.where(kept, t, 0)

    try:
        X, T, S, G = (lumen.from_numpy(a).to(device) for a in (x, t, safe, g))
    except RuntimeError as e:
        pytest.skip(str(e))

    def loss(a, b):
        return F.cross_entropy(a, b, ignore_index=ignore)

    def trained(f):
        return lambda a, b, c: F.sum(f(a, b) * c)

    got = lumen.to_numpy(lumen.compile(loss)(X, T))
    whole = lumen.to_numpy(lumen.compile(lambda a, b: F.cross_entropy(a, b))(X, S))
    np.testing.assert_allclose(got, np.where(kept, whole, 0.0), rtol=1e-6, atol=1e-6)

    masked = lumen.to_numpy(lumen.compile(lumen.grad(trained(loss)))(X, T, G))
    unmasked = lumen.to_numpy(lumen.compile(lumen.grad(trained(F.cross_entropy)))(X, S, G))
    assert not masked[~kept].any(), masked[~kept]
    np.testing.assert_allclose(masked[kept], unmasked[kept], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("chunks", [1, 4, 8])
def test_chunked_cross_entropy_ignores_rows(device, chunks):
    rng = np.random.default_rng(0)
    n, d, vocab, ignore = 64, 32, 50, -100
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int32)
    t[::3] = ignore
    c = rng.standard_normal(n).astype(np.float32)

    def trained(h, w, t, c):
        losses = F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t, ignore_index=ignore)
        return F.sum(losses * c)

    grads = lumen.grad(trained, (0, 1))
    try:
        H, W, T, C = (lumen.from_numpy(a).to(device) for a in (h, w, t, c))
    except RuntimeError as e:
        pytest.skip(str(e))

    config = lumen.config.compiler
    with config.patch(fused_linear_cross_entropy_num_chunks=chunks):
        plan = lumen.graph_compiler.Plan(lumen.make_graph(grads)(H, W, T, C), device)
        got = [lumen.to_numpy(g) for g in lumen.compile(grads)(H, W, T, C)]

    kept = t != ignore
    safe = np.where(kept, t, 0)
    x = h.astype(np.float64) @ w.astype(np.float64).T
    m = x.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[:, 0]
    hit = np.zeros_like(x)
    hit[np.arange(n), safe] = 1
    dx = (np.exp(x - lse[:, None]) - hit) * (c * kept)[:, None]
    if device != "cpu" and chunks > 1:
        assert all(s["output"][2] != [n, vocab] for s in plan.steps()), [s["label"] for s in plan.steps()]
    for g, e in zip(got, [dx @ w.astype(np.float64), dx.T @ h.astype(np.float64)]):
        np.testing.assert_allclose(g, e, rtol=1e-4, atol=1e-4 * np.abs(e).max())


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize(
    "reduce, chunked",
    [("scaled", True), ("shifted", True), ("squared", False), ("sum_of_squares", False)],
)
def test_chunked_cross_entropy_keeps_the_losses_whole(device, reduce, chunked):
    rng = np.random.default_rng(0)
    n, d, vocab, chunks = 128, 32, 512, 4
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(np.int32)

    def step(h, w, t):
        losses = F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t)
        loss = {
            "scaled": lambda: F.mean(losses) * 3.0,
            "shifted": lambda: F.sum(losses) - 1.0,
            "squared": lambda: F.mean(losses) * F.mean(losses),
            "sum_of_squares": lambda: F.sum(losses * losses),
        }[reduce]()
        loss.backward()
        return loss, h.grad, w.grad

    try:
        H, W, T = (lumen.from_numpy(a).to(device) for a in (h, w, t))
    except RuntimeError as e:
        pytest.skip(str(e))

    config = lumen.config.compiler
    with config.patch(fused_linear_cross_entropy_num_chunks=chunks):
        plan = lumen.graph_compiler.Plan(lumen.make_graph(step)(H, W, T), device)
        got = [lumen.to_numpy(v) for v in lumen.compile(step)(H, W, T)]
    with config.patch(fused_linear_cross_entropy_num_chunks=0):
        want = [lumen.to_numpy(v) for v in lumen.compile(step)(H, W, T)]

    rows = {s["output"][2][0] for s in plan.steps() if s["output"][2][1:] == [vocab]}
    assert rows == ({n // chunks} if chunked else {n}), [s["label"] for s in plan.steps()]
    for g, e in zip(got, want):
        np.testing.assert_allclose(g, e, rtol=1e-5, atol=1e-5 * max(1.0, np.abs(e).max()))


@pytest.mark.parametrize("device", [CUDA], indirect=True)
@pytest.mark.parametrize("n, d, vocab", [(5, 16, 7), (300, 64, 1000), (128, 256, 32000)])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("target_dtype", ["int32", "int64"])
def test_linear_cross_entropy_cuda(device, n, d, vocab, dtype, target_dtype):
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((n, d)) / np.sqrt(d)).astype(np.float32)
    w = rng.standard_normal((vocab, d)).astype(np.float32)
    t = rng.integers(0, vocab, n).astype(target_dtype)

    def loss(h, w, t):
        return F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t)

    try:
        H, W, T = (lumen.from_numpy(a).to(device) for a in (h, w, t))
    except RuntimeError as e:
        pytest.skip(str(e))
    H, W = H.to(dtype=dtype), W.to(dtype=dtype)

    steps = lumen.graph_compiler.Plan(lumen.make_graph(loss)(H, W, T), device).steps()
    assert steps[0]["label"] == "linear_cross_entropy" and steps[0]["output"][2] == [2, n], steps
    assert all(s["output"][2] != [n, vocab] for s in steps), steps

    hr, wr = (lumen.to_numpy(v.to(dtype="float32")).astype(np.float64) for v in (H, W))
    x = hr @ wr.T
    m = x.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(x - m).sum(-1, keepdims=True)))[:, 0]
    want = lse - x[np.arange(n), t]
    got = lumen.to_numpy(lumen.compile(loss)(H, W, T))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", [CUDA], indirect=True)
def test_linear_cross_entropy_cuda_rejects_float32(device):
    rng = np.random.default_rng(0)
    h = rng.standard_normal((16, 32)).astype(np.float32)
    w = rng.standard_normal((64, 32)).astype(np.float32)
    t = rng.integers(0, 64, 16).astype(np.int32)

    try:
        H, W, T = (lumen.from_numpy(a).to(device) for a in (h, w, t))
    except RuntimeError as e:
        pytest.skip(str(e))

    with pytest.raises(RuntimeError, match="linear_cross_entropy"):
        lumen.graph_compiler.Plan(
            lumen.make_graph(lambda a, b, c: F.cross_entropy(F.matmul(a, b.t(), "float32", "float32"), c))(H, W, T),
            device,
        )
