"""Tests of the compiler settings in `lumen.config.compiler` and the passes each flag controls."""

import numpy as np
import pytest
from helpers import MPS, TRITON_CUDA

import lumen
import lumen.functional as F
from lumen.graph_compiler.config import CompilerConfig


@pytest.fixture
def compiler():
    """``lumen.config.compiler``, its settings reset to their defaults after
    the test."""
    yield lumen.config.compiler
    lumen.config.compiler.reset()


def _manual_softmax(a):
    """Softmax over the last axis written out of primitives."""
    e = F.exp(a - F.amax(a, -1, keepdim=True))
    return e / F.sum(e, -1, keepdim=True)


def _labels(f, *args, device="mps"):
    """Step labels of `f` traced on `args` and planned for `device`, skipping when it is unavailable."""
    try:
        return [s["label"] for s in lumen.graph_compiler.Plan(lumen.make_graph(f)(*args), device).steps()]
    except RuntimeError as e:
        pytest.skip(str(e))


def test_compiler_flags_defaults(compiler):
    """The compiler has one set of settings (``lumen.config.compiler``),
    every device's compiler reading the flags it has a use for: every
    program runs as traced, but for online softmax, flash attention, fused
    linear cross entropy and split-K (on)."""
    assert isinstance(compiler, CompilerConfig)
    assert (compiler.merge_dots, compiler.flash_attention, compiler.memory_limit) == (True, True, 0)
    assert compiler.fused_linear_cross_entropy_num_chunks == 8 and compiler.dump_to is None
    assert (compiler.fuse, compiler.normalization_diamonds) == (True, True)
    assert (compiler.reduction_epilogues, compiler.multi_output_fusion) == (True, True)
    assert compiler.contraction_epilogues is True and compiler.horizontal_fusion is True
    assert compiler.online_softmax is True and compiler.row_cache == 8
    assert compiler.split_k is True and compiler.deterministic is False
    assert compiler.fused_linear_cross_entropy is True
    assert compiler.autotune is True and compiler.neural_engine is False
    assert (compiler.use_triton_backend, compiler.cuda_graphs) == (False, True)
    assert compiler.linear_reordering is False and compiler.preserve_precision is False
    assert repr(compiler).startswith("lumen.config.compiler(merge_dots=True, flash_attention=True")
    assert "online_softmax=True" in repr(compiler)
    compiler.online_softmax, compiler.row_cache = False, 4
    assert not lumen.config.compiler.online_softmax and lumen.config.compiler.row_cache == 4
    compiler.reset()
    assert compiler.online_softmax and compiler.row_cache == 8
    compiler.fused_linear_cross_entropy_num_chunks = 16
    assert "fused_linear_cross_entropy_num_chunks=16" in repr(compiler)
    compiler.fused_linear_cross_entropy_num_chunks = 0
    assert "fused_linear_cross_entropy_num_chunks=0" in repr(compiler)
    with pytest.raises(TypeError):
        compiler.fuse = "yes"
    with pytest.raises(OverflowError):
        compiler.row_cache = -1
    with pytest.raises(AttributeError):
        compiler.fast = True
    with pytest.raises(AttributeError):
        _ = compiler.mps


def test_stub_defaults_are_the_compilers(compiler):
    """The defaults ``lumen/graph_compiler/config/_C.pyi`` shows for the compiler's flags
    (``split_k: bool = True``) are the ones it starts from, every flag given
    one."""
    import ast
    import pathlib

    stub = ast.parse((pathlib.Path(lumen.__file__).parent / "graph_compiler" / "config" / "_C.pyi").read_text())
    (cls,) = [c for c in stub.body if isinstance(c, ast.ClassDef) and c.name == "CompilerConfig"]
    documented = {a.target.id: ast.literal_eval(a.value) for a in cls.body if isinstance(a, ast.AnnAssign)}
    compiler.reset()
    actual = {k for k in dir(compiler) if not k.startswith("_") and k not in ("reset", "patch")}
    assert set(documented) == actual
    assert {k: getattr(compiler, k) for k in documented} == documented


def test_patch_sets_settings_while_in_use():
    """``patch`` sets settings while in use, as a ``with`` block or a
    function decorator (its name and signature kept, so pytest still sees
    its fixtures), and restores the earlier values on the way out, after an
    exception too and nested; an unknown setting fails up front, a rejected
    value restores the ones already set. ``lumen.config.patch`` does the
    same for the allocator's size."""
    import inspect

    compiler = lumen.config.compiler
    with compiler.patch(linear_reordering=True, split_k=False, dump_to="dumps"):
        assert (compiler.linear_reordering, compiler.split_k, compiler.dump_to) == (True, False, "dumps")
    assert (compiler.linear_reordering, compiler.split_k, compiler.dump_to) == (False, True, None)

    @compiler.patch(fuse=False)
    def fused(device, n=1):
        """Whether ``fuse`` is on inside the call."""
        return compiler.fuse

    assert fused("mps") is False and compiler.fuse
    assert fused.__name__ == "fused" and list(inspect.signature(fused).parameters) == ["device", "n"]
    with pytest.raises(ValueError), compiler.patch(fuse=False):
        raise ValueError
    assert compiler.fuse
    patch = compiler.patch(row_cache=4)
    with patch, compiler.patch(row_cache=2):
        assert compiler.row_cache == 2
        with patch:
            assert compiler.row_cache == 4
        assert compiler.row_cache == 2
    assert compiler.row_cache == 8
    with pytest.raises(AttributeError):
        compiler.patch(fast=True)
    with pytest.raises(TypeError), compiler.patch(fuse=False, split_k="yes"):
        pass
    assert compiler.fuse and compiler.split_k
    before = lumen.config.tpu_kind
    with lumen.config.patch(tpu_kind="TPU v7"):
        assert lumen.config.tpu_kind == "TPU v7"
    assert lumen.config.tpu_kind == before


@pytest.mark.mps
def test_compiler_flags_change_what_compiles(compiler):
    """Each flag turns its pass or kernel shape on or off (on MPS)."""
    x = lumen.empty([64, 300], device="meta")
    assert len(_labels(_manual_softmax, x)) == 1
    with compiler.patch(normalization_diamonds=False):
        assert len(_labels(_manual_softmax, x)) > 1

    cast = lambda a: F.sum(a.float(), -1).half()  # noqa: E731
    h = lumen.empty([64, 300], dtype="float16", device="meta")
    assert len(_labels(cast, h)) == 1
    with compiler.patch(reduction_epilogues=False):
        assert len(_labels(cast, h)) == 2

    with compiler.patch(fuse=False):
        assert "fusion" not in " ".join(_labels(_manual_softmax, x)) and len(_labels(_manual_softmax, x)) > 3

    big = lumen.empty([8, 65536], device="meta")
    online = lambda: lumen.graph_compiler.Plan(lumen.make_graph(_manual_softmax)(big), "mps").steps()[0]  # noqa: E731
    assert "maxima" in online()["fusion"]["source"]
    with compiler.patch(online_softmax=False):
        assert "maxima" not in online()["fusion"]["source"]

    loss = lambda h, w, t: F.cross_entropy(F.matmul(h, w.t(), "float32", "float32"), t)  # noqa: E731
    args = (lumen.empty([64, 32], device="meta"), lumen.empty([1000, 32], device="meta"))
    args += (lumen.empty([64], dtype="int64", device="meta"),)
    assert "linear_cross_entropy" in _labels(loss, *args)
    with compiler.patch(fused_linear_cross_entropy=False):
        assert "linear_cross_entropy" not in _labels(loss, *args)

    (step,) = lumen.graph_compiler.Plan(lumen.make_graph(_manual_softmax)(x), "mps").steps()
    assert "kept0[" in step["fusion"]["source"]
    with compiler.patch(row_cache=0):
        (step,) = lumen.graph_compiler.Plan(lumen.make_graph(_manual_softmax)(x), "mps").steps()
    assert "kept0[" not in step["fusion"]["source"]

    apart = lambda a, b: (F.exp(a) + 1.0, b * 2.0 - 1.0)  # noqa: E731
    assert len(_labels(apart, x, x)) == 1
    with compiler.patch(horizontal_fusion=False):
        assert len(_labels(apart, x, x)) == 2


def _read_early_and_late(a, w):
    """A chain of matmuls reading `h` early and again at the end, so it stays alive across the chain."""
    h = F.matmul(a, w, "float32", "float32")
    b = F.matmul(h, w, "float32", "float32")
    e = F.matmul(F.matmul(b, w, "float32", "float32"), b, "float32", "float32")
    return F.sum(F.matmul(e, w, "float32", "float32") * h, -1)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
def test_dump_to_writes_each_pass(compiler, tmp_path, device):
    """``dump_to``: each compiled graph written before its passes and after
    each, a file each, named by its pipeline, step and pass (XLA's
    ``--xla_dump_to``); the CPU's pipeline runs CSE and simplifies, checks what it runs, then simplifies fully; the MPS
    pipeline's last passes place the slices
    read in place, wrap the lone nodes left in elementwise fusions, copy the
    concatenations left unable to be written in place, then merge the small independent
    kernels left, its fusions still awaiting their
    kernels (generated once the plan is laid out); the Triton pipeline's fuses."""
    f = lambda x: F.exp(x) * 2.0 + 1.0  # noqa: E731
    graph = lumen.make_graph(f)(lumen.empty([8], device="meta"))
    available = getattr(lumen, device).is_available()
    devices = ["cpu"] + ([device] if available else [])
    with compiler.patch(dump_to=str(tmp_path)):
        for d in devices:
            lumen.graph_compiler.Plan(graph, d)
    steps = {p.name.split(".", 1)[1] for p in tmp_path.iterdir()}
    assert {"cpu.00.input.txt", "cpu.01.cse.txt", "cpu.02.simplify.txt"} <= steps
    assert {"cpu.03.unsupported.txt", "cpu.04.simplify.txt"} <= steps
    if "mps" in devices:
        mps = sorted(s for s in steps if s.startswith("mps."))
        tail = ["place_views", "alone", "concats", "horizontal_fusion"]
        assert [s.split(".")[2] for s in mps[-4:]] == tail, mps
        assert any(".fusion." in s for s in mps)
        assert (
            "pending#" in (tmp_path / next(p.name for p in tmp_path.iterdir() if p.name.endswith(mps[-1]))).read_text()
        )
    if "cuda" in devices:
        assert any(s.startswith("triton.") and ".fusion." in s for s in steps), steps
    count = len(list(tmp_path.iterdir()))
    lumen.graph_compiler.Plan(graph, "cpu")
    assert len(list(tmp_path.iterdir())) == count


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
def test_memory_limit_recomputes(compiler, device):
    """Under ``memory_limit``, a value read early and late is computed again
    for its late reader rather than kept alive (rematerialization): ``h``,
    alive with ``b``, ``b @ w`` and ``e`` where four values are, is
    recomputed for the last matmul: a matmul more, a value less of
    workspace, the same results."""
    a, w = lumen.empty([512, 512], device="meta"), lumen.empty([512, 512], device="meta")

    def plan():
        """Plans the chain for `device`, skipping when it is unavailable."""
        try:
            return lumen.graph_compiler.Plan(lumen.make_graph(_read_early_and_late)(a, w), device)
        except RuntimeError as e:
            pytest.skip(str(e))

    def dots(p):
        """Number of dot steps in plan `p`."""
        return sum("dot_general" in s["label"] for s in p.steps())

    kept = plan()
    with compiler.patch(memory_limit=1):
        recomputed = plan()
    if device == "mps":
        assert recomputed.workspace_bytes == kept.workspace_bytes - 512 * 512 * 4
        assert dots(recomputed) == dots(kept) + 1
    rng = np.random.default_rng(0)
    a, w = (lumen.from_numpy(rng.standard_normal((512, 512)).astype(np.float32) / 16).to(device) for _ in range(2))
    with compiler.patch(memory_limit=1):
        got = lumen.to_numpy(lumen.compile(_read_early_and_late)(a, w).to("cpu"))
    want = lumen.to_numpy(lumen.compile(_read_early_and_late)(a, w).to("cpu"))
    if device == "mps":
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5 * np.abs(want).max())


@pytest.mark.mps
@pytest.mark.parametrize("n", [300, 65536])
def test_online_softmax_agrees(compiler, n):
    """With ``online_softmax`` (the default) a softmax's max and sum are one
    pass; it agrees with softmax as traced (off) to rounding.
    ``lumen.compile`` compiles again when a flag changes."""
    x = np.random.default_rng(0).standard_normal((8, n)).astype(np.float32) * 3
    try:
        t = lumen.from_numpy(x).to("mps")
    except RuntimeError as e:
        pytest.skip(str(e))
    from lumen.profiler import ProfilerActivity, profile

    f = lumen.compile(lambda a: F.softmax(a, -1))

    def run():
        """Runs the softmax under the profiler, returning its output and the one GPU kernel it launched."""
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MPS]) as prof:
            out = lumen.to_numpy(f(t))
        (kernel,) = [e["kernel"] for e in prof.events() if e["kind"] == "gpu" and not e["name"].startswith("copy")]
        return out, kernel

    online, online_kernel = run()
    with compiler.patch(online_softmax=False):
        exact, exact_kernel = run()
    assert online_kernel != exact_kernel
    e = np.exp(x - x.max(-1, keepdims=True))
    np.testing.assert_allclose(exact, e / e.sum(-1, keepdims=True), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(online, exact, rtol=1e-5, atol=1e-7)
