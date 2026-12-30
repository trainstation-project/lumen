import numpy as np
import pytest
from helpers import CPU, MPS, TPU, TRITON_CUDA

import lumen
import lumen.functional as F


DEVICES = [
    CPU,
    MPS,
    TRITON_CUDA,
    TPU,
]


def _run(f, *arrays, device="cpu"):
    try:
        args = [lumen.from_numpy(np.asarray(a, np.float32)).to(device) for a in arrays]
    except RuntimeError as e:
        pytest.skip(str(e))
    out = lumen.compile(f)(*args)
    outs = out if isinstance(out, tuple) else (out,)
    return [lumen.to_numpy(o).tolist() for o in outs]


X = np.arange(4.0)


def _add_one(t):
    t.copy_(t + 1.0)


def assign_then_read(x):
    y = x * 2.0
    _add_one(y)
    return y * 10.0


def reshape_view_reads_base(x):
    y = x * 2.0
    z = y.reshape(2, 2)
    _add_one(y)
    return z * 1.0


def base_reads_reshape_view(x):
    y = x * 2.0
    _add_one(y.reshape(2, 2))
    return y * 1.0


def base_reads_slice(x):
    y = x * 2.0
    _add_one(y[1:3])
    return y * 1.0


def base_reads_index(x):
    y = x * 2.0
    _add_one(y[2])
    return y * 1.0


def base_reads_narrow(x):
    y = x * 2.0
    _add_one(y.narrow(0, 3, 1))
    return y * 1.0


def base_reads_split_piece(x):
    y = x * 2.0
    _add_one(y.split(2)[1])
    return y * 1.0


def base_reads_transposed_row(x):
    y = x * 2.0
    _add_one(y.reshape(2, 2).t()[0])
    return y * 1.0


def sibling_view(x):
    y = x * 2.0
    a, b = y[0:2], y.reshape(2, 2)
    _add_one(a)
    return b * 1.0


def view_after_twice(x):
    y = x * 2.0
    _add_one(y[1:])
    _add_one(y[2:])
    return y.reshape(2, 2) * 1.0


def permuted_reshape_copies(x):
    y = x * 2.0
    _add_one(y.reshape(2, 2).t().reshape(4))
    return y * 1.0


def both_returned(x):
    y = x * 2.0
    v = y[1:3]
    _add_one(v)
    return y * 1.0, v * 1.0


# each case and its expected outputs on X = [0, 1, 2, 3]
CASES = {
    assign_then_read: [[10, 30, 50, 70]],
    reshape_view_reads_base: [[[1, 3], [5, 7]]],
    base_reads_reshape_view: [[1, 3, 5, 7]],
    base_reads_slice: [[0, 3, 5, 6]],
    base_reads_index: [[0, 2, 5, 6]],
    base_reads_narrow: [[0, 2, 4, 7]],
    base_reads_split_piece: [[0, 2, 5, 7]],
    base_reads_transposed_row: [[1, 2, 5, 6]],
    sibling_view: [[[1, 3], [4, 6]]],
    view_after_twice: [[[0, 3], [6, 8]]],
    permuted_reshape_copies: [[0, 2, 4, 6]],
    both_returned: [[0, 3, 5, 6], [3, 5]],
}


@pytest.mark.parametrize("device", DEVICES, indirect=True)
@pytest.mark.parametrize("f", list(CASES), ids=lambda f: f.__name__)
def test_views_read_assignments(device, f):
    assert _run(f, X, device=device) == CASES[f]


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_arguments_assigned_are_written_back(device):
    try:
        a = lumen.from_numpy(np.zeros(4, np.float32)).to(device)
        b = lumen.from_numpy(np.ones(4, np.float32)).to(device)
    except RuntimeError as e:
        pytest.skip(str(e))

    def f(a, b):
        a[1:3].copy_(a[1:3] + b[1:3])
        return b * 2.0

    f = lumen.compile(f)
    f(lumen.empty([4], device="meta"), lumen.empty([4], device="meta"))
    out = f(a, b)
    assert lumen.to_numpy(a).tolist() == [0, 1, 1, 0]
    assert lumen.to_numpy(b).tolist() == [1, 1, 1, 1]
    assert lumen.to_numpy(out).tolist() == [2, 2, 2, 2]
    f(a, b)
    assert lumen.to_numpy(a).tolist() == [0, 2, 2, 0]

    g = lumen.compile(lambda a: a.copy_(a * 3.0))
    g(a)
    assert lumen.to_numpy(a).tolist() == [0, 6, 6, 0]


class _Weights(lumen.nn.Module):
    w: lumen.Tensor


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_weights_assigned_through_views_are_written_back(device):
    m = _Weights(lumen.empty([2, 3], device="meta"))

    def step(m):
        m.w[1].copy_(m.w[1] + 1.0)
        return m.w * 1.0

    step = lumen.compile(step, device=device)
    step(m)
    m.load_state_dict({"w": lumen.from_numpy(np.zeros((2, 3), np.float32))})
    step(m)
    out = step(m)
    assert lumen.to_numpy(out).tolist() == [[0, 0, 0], [2, 2, 2]]


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_gradients_through_view_assignments(device):
    rng = np.random.default_rng(0)
    x, z, w = rng.standard_normal(5), rng.standard_normal(2), rng.standard_normal(5)

    def loss(x, z, w):
        y = x * 2.0
        y[1:3].copy_(z)
        return F.sum(y * w)

    gx, gz = (np.array(g) for g in _run(lumen.grad(loss, (0, 1)), x, z, w, device=device))
    want = 2 * w.astype(np.float32)
    want[1:3] = 0
    np.testing.assert_allclose(gx, want, rtol=1e-6)
    np.testing.assert_allclose(gz, w[1:3], rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_weight_read_after_its_new_value(device):
    m = _Weights(lumen.empty([2, 3], device="meta"))

    def step(m):
        new = m.w + 1.0
        later = m.w * 3.0
        m.w.copy_(new)
        return later

    step = lumen.compile(step, device=device)
    step(m)
    m.load_state_dict({"w": lumen.from_numpy(np.ones((2, 3), np.float32))})
    out = step(m)
    assert lumen.to_numpy(out).tolist() == [[3] * 3] * 2
    assert lumen.to_numpy(m.w._placed(device)).tolist() == [[2] * 3] * 2


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_weight_assigned_in_place(device):
    m = _Weights(lumen.empty([2, 3], device="meta"))

    def step(m):
        m.w.copy_(m.w * 2.0)
        return m.w * 1.0

    step = lumen.compile(step, device=device)
    step(m)
    m.load_state_dict({"w": lumen.from_numpy(np.ones((2, 3), np.float32))})
    memory = m.w._placed(device)
    step(m)
    graph = lumen.make_graph(lambda m: (m.w.copy_(m.w * 2.0), m.w * 1.0)[1])(m)
    plan = str(lumen.graph_compiler.Plan(graph, device, donate_into=[(0, 1)], parameters=[0]))
    assert "in0:f32[2,3] = " in plan, plan
    assert m.w._placed(device).storage_id == memory.storage_id
    assert lumen.to_numpy(memory).tolist() == [[2] * 3] * 2


def _iadd(t):
    t += 2.0


def _isub(t):
    t -= 2.0


def _imul(t):
    t *= 3.0


def _idiv(t):
    t /= 4.0


def _setitem(t):
    t[0] = 7.0


# each in-place op and the numpy result it must assign
INPLACE = {
    "add_": (lambda t: t.add_(1.5), lambda a: a + 1.5),
    "add_ alpha": (lambda t: t.add_(t * 1.0, alpha=2), lambda a: a + 2 * a),
    "sub_ alpha": (lambda t: t.sub_(1.0, alpha=3), lambda a: a - 3),
    "mul_": (lambda t: t.mul_(t * 1.0), lambda a: a * a),
    "div_": (lambda t: t.div_(2.0), lambda a: a / 2),
    "neg_": (lambda t: t.neg_(), lambda a: -a),
    "exp_": (lambda t: t.exp_(), np.exp),
    "log_": (lambda t: t.log_(), np.log),
    "sqrt_": (lambda t: t.sqrt_(), np.sqrt),
    "tanh_": (lambda t: t.tanh_(), np.tanh),
    "sigmoid_": (lambda t: t.sigmoid_(), lambda a: 1 / (1 + np.exp(-a))),
    "relu_": (lambda t: t.add_(-1.5).relu_(), lambda a: np.maximum(a - 1.5, 0)),
    "clamp_": (lambda t: t.clamp_(1.0, 2.0), lambda a: np.clip(a, 1, 2)),
    "clamp_min_": (lambda t: t.clamp_min_(1.5), lambda a: np.maximum(a, 1.5)),
    "clamp_max_": (lambda t: t.clamp_max_(1.5), lambda a: np.minimum(a, 1.5)),
    "zero_": (lambda t: t.zero_(), np.zeros_like),
    "fill_": (lambda t: t.fill_(3.0), lambda a: np.full_like(a, 3)),
    "masked_fill_": (lambda t: t.masked_fill_(t > 1.5, -1.0), lambda a: np.where(a > 1.5, -1, a)),
    "+=": (_iadd, lambda a: a + 2),
    "-=": (_isub, lambda a: a - 2),
    "*=": (_imul, lambda a: a * 3),
    "/=": (_idiv, lambda a: a / 4),
    "[0] =": (_setitem, lambda a: np.concatenate([[7.0], a[1:]])),
}


@pytest.mark.parametrize("device", DEVICES, indirect=True)
@pytest.mark.parametrize("op", list(INPLACE))
def test_inplace_ops(device, op):
    f, want = INPLACE[op]
    x = np.array([0.5, 1.0, 2.0, 4.0], np.float32)

    def whole(x):
        y = x * 1.0
        f(y)
        return y * 1.0

    def through_view(x):
        y = x * 1.0
        f(y[1:3])
        return y * 1.0

    (got,) = _run(whole, x, device=device)
    np.testing.assert_allclose(got, want(x), rtol=1e-6)
    (got,) = _run(through_view, x, device=device)
    expected = x.copy()
    expected[1:3] = want(x[1:3])
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_inplace_ops_return_their_tensor():
    def f(x):
        y = x * 1.0
        assert y.add_(1.0) is y and y.mul_(2.0).clamp_(max=3.0) is y
        return y

    assert _run(f, [0.0, 1.0]) == [[2.0, 3.0]]


def test_augmented_assignment_is_in_place():
    def f(x):
        y = x * 2.0
        z = y[0:2]
        y += 1.0
        return z * 1.0

    assert _run(f, X) == [[1.0, 3.0]]


def test_inplace_op_errors():
    m = lambda shape, dtype="float32": lumen.empty(shape, dtype=dtype, device="meta")  # noqa: E731
    trace = lambda f, *args: lumen.make_graph(f)(*args)  # noqa: E731
    with pytest.raises(RuntimeError, match="doesn't match the broadcast shape"):
        trace(lambda x, y: x.add_(y), m([3]), m([2, 3]))
    trace(lambda x, y: x.add_(y), m([2, 3]), m([3]))
    with pytest.raises(TypeError):
        trace(lambda x: x.add_(1.5), m([3], "int32"))
    with pytest.raises(TypeError):
        trace(lambda x: x.div_(2), m([3], "int32"))
    with pytest.raises(TypeError, match="boolean"):
        trace(lambda x, y: x.masked_fill_(y, 0.0), m([3]), m([3]))
    with pytest.raises(RuntimeError, match="cannot be broadcast"):
        trace(lambda x, y: x.__setitem__(slice(0, 2), y), m([4]), m([3]))
    with pytest.raises(RuntimeError, match="at least one"):
        trace(lambda x: x.clamp_(), m([3]))


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_inplace_ops_on_arguments_and_weights(device):
    m = _Weights(lumen.empty([2, 3], device="meta"))

    def step(m, a):
        a += 1.0
        m.w[0] = 5.0
        return a * 1.0

    step = lumen.compile(step, device=device)
    step(m, lumen.empty([3], device="meta"))
    m.load_state_dict({"w": lumen.from_numpy(np.zeros((2, 3), np.float32))})
    try:
        a = lumen.from_numpy(np.zeros(3, np.float32)).to(device)
    except RuntimeError as e:
        pytest.skip(str(e))
    step(m, a)
    step(m, a)
    assert lumen.to_numpy(a).tolist() == [2.0] * 3
    assert lumen.to_numpy(m.w._placed(device)).tolist() == [[5.0] * 3, [0.0] * 3]


@pytest.mark.parametrize("device", DEVICES, indirect=True)
def test_gradients_through_inplace_ops(device):
    rng = np.random.default_rng(1)
    x, z = rng.standard_normal(4), rng.standard_normal(())

    def loss(x, z):
        y = x * 2.0
        y *= x
        y[0] = z
        return F.sum(y)

    gx, gz = (np.array(g) for g in _run(lumen.grad(loss, (0, 1)), x, np.array([z]).reshape(()), device=device))
    want = 4 * x.astype(np.float32)
    want[0] = 0
    np.testing.assert_allclose(gx, want, rtol=1e-6)
    np.testing.assert_allclose(gz, 1.0)


def _meta(*shape):
    return lumen.empty(list(shape), device="meta")


def test_inplace_code_costs_no_memory():
    def inplace(x, w):
        y = F.matmul(x, w, "float32", "float32")
        y += 1.0
        y *= 2.0
        y.clamp_(max=3.0)
        return F.sum(y)

    def out_of_place(x, w):
        y = F.matmul(x, w, "float32", "float32")
        y = y + 1.0
        y = y * 2.0
        y = F.minimum(y, 3.0)
        return F.sum(y)

    args = _meta(8, 16), _meta(16, 32)
    graphs = [lumen.make_graph(f)(*args) for f in (inplace, out_of_place)]
    assert str(graphs[0]) == str(graphs[1])
    for device in ("cpu", "meta"):
        plans = [lumen.graph_compiler.Plan(g, device, parameters=[0, 1]) for g in graphs]
        assert plans[0].workspace_bytes == plans[1].workspace_bytes


def test_view_assignment_updates_its_base_in_place():
    def f(x, w):
        y = F.matmul(x, w, "float32", "float32")
        y[:, :8] += 1.0
        return F.sum(y)

    graph = lumen.make_graph(f)(_meta(8, 16), _meta(16, 32))
    plan = lumen.graph_compiler.Plan(graph, "cpu", parameters=[0, 1])
    (step,) = [line for line in str(plan).splitlines() if "dynamic_update_slice" in line]
    written, operand = step.split(":")[0].strip(), step.split("dynamic_update_slice ")[1].split()[0]
    assert written == operand, plan
    y, part = 8 * 32 * 4, 8 * 8 * 4
    assert plan.workspace_bytes <= y + 2 * part + 1024, plan
