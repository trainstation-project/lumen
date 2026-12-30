"""Tests of matmul kernels: dots against numpy in every layout, vector dots, folded batches, tiles and tuning."""

import numpy as np
import pytest
from helpers import CPU, MPS, TPU, TRITON_CUDA, floats, placed

import lumen
import lumen.autotune
import lumen.functional as F
from lumen import prims
from lumen.profiler import ProfilerActivity, profile


@pytest.mark.parametrize("device", [CPU, MPS, TPU, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize(
    "lhs, rhs, dtype, transposed, output",
    [
        ([256, 512], [512, 384], "float32", False, None),
        ([64, 1024], [1024, 128], "float32", False, None),
        ([1, 256], [256, 256], "float32", False, None),
        ([2, 3, 256], [256, 128], "float32", False, None),
        ([2, 64, 256], [2, 256, 384], "float32", False, None),
        ([4, 8], [8, 16], "float32", False, None),
        ([3, 100], [100, 30], "bfloat16", False, None),
        ([64, 256], [384, 256], "float32", True, None),
        ([8, 1024], [512, 1024], "bfloat16", True, None),
        ([8, 1024], [512, 1024], "bfloat16", True, "float32"),
    ],
)
def test_dots_agree_with_numpy(device, lhs, rhs, dtype, transposed, output):
    """A dot, in float32 on the operands as placed, within its operands'
    dtype's precision of its largest output (float32's when it writes
    float32)."""
    x, w = placed(lhs, dtype, device), placed(rhs, dtype, device, seed=1)
    out = output or dtype
    y = lumen.compile(lambda x, w: F.matmul(x, w.t() if transposed else w, "float32", out))(x, w)
    assert y.device == f"{device}:0" and y.dtype == out
    a, b = floats(x), floats(w)
    expected = a @ (b.T if transposed else b)
    assert list(y.shape) == list(expected.shape)
    tol = 1e-5 if out == "float32" else 1e-2
    assert np.abs(floats(y) - expected).max() <= tol * np.abs(expected).max()


@pytest.mark.parametrize("device", [CPU, MPS, TRITON_CUDA, TPU], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_dot_of_two_vectors_is_a_product_and_a_sum(device, dtype):
    """``rowsum(dO * O)`` as attention's backward traces it, a dot with no
    free dimensions: dot strength reduction's product and row sum, in
    float32."""
    x, y = placed([2, 8, 1024, 128], dtype, device), placed([2, 8, 1024, 128], dtype, device, seed=1)
    out = lumen.compile(lambda x, y: F.einsum("bhsd,bhsd->bhs", x, y, accum_dtype="float32", output_dtype=x.dtype))(
        x, y
    )
    assert out.device == f"{device}:0" and list(out.shape) == [2, 8, 1024]
    expected = (floats(x) * floats(y)).sum(-1)
    assert np.abs(floats(out) - expected).max() <= {"float32": 1e-5, "bfloat16": 1e-2}[dtype] * np.abs(expected).max()


@pytest.mark.parametrize("device", [CPU, MPS, TPU, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_dot_batched_over_split_dimensions_agrees_with_numpy(device, dtype):
    """Attention's scores written out, ``q [B, S, H, D] . k [B, S, H, D]``
    batched over B and H (a sequence apart) and contracting D: the matmul
    kernels read each operand in its own layout, transposed first where they
    can't."""
    q, k = placed([2, 64, 4, 32], dtype, device), placed([2, 96, 4, 32], dtype, device, seed=1)
    dims = (((3,), (3,)), ((0, 2), (0, 2)))
    out = lumen.compile(lambda q, k: prims.dot_general(q, k, dims, "float32").to(dtype=dtype))(q, k)
    assert out.device == f"{device}:0" and list(out.shape) == [2, 4, 64, 96]
    expected = np.einsum("bshd,bthd->bhst", floats(q), floats(k))
    assert np.abs(floats(out) - expected).max() <= {"float32": 1e-5, "bfloat16": 1e-2}[dtype] * np.abs(expected).max()


def test_matmul_folds_a_batch_times_a_matrix():
    """A batch times a matrix (``x @ w``, a weight) is one matmul of the
    batch's rows, as torch folds it: the matrix read as it is, never
    broadcast over the batch (a copy); its gradient one matmul too, not a
    sum of the batch's."""
    m = lambda *s: lumen.empty(list(s), device="meta")  # noqa: E731
    g = lumen.make_graph(lambda x, w: F.matmul(x, w, "float32", x.dtype))(m(2, 3, 4), m(4, 5))
    assert "broadcast_in_dim" not in str(g) and "f32[6,5] = dot_general" in str(g), g
    grad = lumen.make_graph(lumen.grad(lambda x, w: F.sum(F.matmul(x, w, "float32", x.dtype)), 1))(m(2, 3, 4), m(4, 5))
    assert str(grad).count("dot_general") == 1 and "reduce_sum" not in str(grad), grad


@pytest.mark.mps
@pytest.mark.parametrize("m, tiles", [(64, "mid"), (192, "mid"), (16, "small"), (256, "large")])
def test_matmul_tiles_fit_its_rows(m, tiles):
    """Untuned (``autotune`` off), a float matmul runs on 128x64 tiles; on
    64x64 ones where M leaves 33 to 64 rows of a last one (M of 64, 192:
    half a large tile idle, the 32x32 tiles reading the operands twice as
    often); on 32x32 where it leaves 32 or fewer (or the large tiles are too
    few to fill the GPU). With an epilogue too (its kernel's ``_mid``,
    ``_small`` variant). Tuned, it runs on whichever tile was fastest. The
    results NumPy's either way."""
    rng = np.random.default_rng(0)
    k, n = 256, 2048
    try:
        a, b = (
            lumen.from_numpy(rng.standard_normal(s).astype(np.float32)).to("mps").to(dtype="bfloat16")
            for s in ((m, k), (k, n))
        )
    except RuntimeError as e:
        pytest.skip(str(e))
    product = lumen.to_numpy(a.to(dtype="float32")).astype(np.float64) @ lumen.to_numpy(b.to(dtype="float32"))

    def plain(a, b):
        """float32 matmul."""
        return F.matmul(a, b, "float32", "float32")

    def fused(a, b):
        """relu of the float32 matmul."""
        return F.relu(plain(a, b))

    for tuned in (False, True):
        with lumen.config.compiler.patch(autotune=tuned):
            for f, want in ((plain, product), (fused, np.maximum(product, 0))):
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.MPS]) as prof:
                    got = lumen.to_numpy(lumen.compile(f)(a, b))
                (kernel,) = {e["kernel"] for e in prof.events() if e["kind"] == "gpu" and e["name"] != "copy_d2h"}
                ran = "small" if "small" in kernel else "mid" if "mid" in kernel else "large"
                assert tuned or ran == tiles, kernel
                np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype, output", [("bfloat16", "bfloat16"), ("float16", "float16"), ("bfloat16", "float32")])
@pytest.mark.parametrize("lhs_k, rhs_k", [(1, 0), (1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize(
    "batch, m, k, n",
    [
        (None, 128, 64, 128),
        (None, 200, 72, 136),
        (None, 256, 72, 256),
        (None, 256, 64, 136),
        (None, 200, 64, 256),
        (None, 512, 256, 384),
        (3, 64, 96, 80),
        (None, 16, 32, 15),
        (None, 100, 30, 50),
        (None, 13, 7, 9),
        (2, 33, 17, 11),
    ],
)
def test_cuda_gemm_matches_numpy_in_every_layout(dtype, output, lhs_k, rhs_k, batch, m, k, n):
    """On the CUDA backend (CuTe DSL), a matmul of float16 or bfloat16 runs on the Ampere GEMM, accumulating in
    float32: either operand may be transposed (contracting its first dimension rather than its last, or its last rather
    than its first), tiles may be left partial at the edges (200 x 136 of 128-wide tiles), it may be batched, and it
    may write float32. Extents need not be multiples of 8: each tensor moves by the widest vector its extents allow (8
    or 4 bytes for 100 x 30 x 50, one element for 13 x 7 x 9). Each matches NumPy within its output dtype's
    rounding."""
    rng = np.random.default_rng(0)
    lead = () if batch is None else (batch,)
    shapes = (lead + ((m, k) if lhs_k == 1 else (k, m)), lead + ((k, n) if rhs_k == 0 else (n, k)))
    try:
        a, b = (lumen.from_numpy(rng.standard_normal(s).astype(np.float32)).to("cuda").to(dtype=dtype) for s in shapes)
    except RuntimeError as e:
        pytest.skip(str(e))
    x, y = (lumen.to_numpy(t.to(dtype="float32")).astype(np.float64) for t in (a, b))
    swap = lambda t: np.swapaxes(t, -1, -2)  # noqa: E731
    want = (x if lhs_k == 1 else swap(x)) @ (y if rhs_k == 0 else swap(y))
    offset = len(lead)
    batch_dims = ((0,), (0,)) if batch is not None else ((), ())
    dims = (((lhs_k + offset,), (rhs_k + offset,)), batch_dims)
    got = lumen.compile(lambda a, b: prims.dot_general(a, b, dims, "float32").to(dtype=output))(a, b)
    assert got.dtype == output and list(got.shape) == list(want.shape)
    rtol = {"float32": 1e-5, "float16": 2**-9, "bfloat16": 2**-6}[output]
    np.testing.assert_allclose(lumen.to_numpy(got.to(dtype="float32")), want, rtol=rtol, atol=rtol * 16)


@pytest.mark.cuda
@pytest.mark.parametrize("m, k, n", [(128, 4096, 4096), (1024, 1024, 1024)])
def test_cuda_gemm_autotunes_its_tile(m, k, n, capfd):
    """With autotuning on, a CUDA matmul of at least 1024^3 multiply-adds times every GEMM tile candidate and runs the
    fastest, still matching NumPy (a short output, where small tiles win, and a square one)."""
    rng = np.random.default_rng(0)
    try:
        a, b = (
            lumen.from_numpy(rng.standard_normal(s).astype(np.float32)).to("cuda").to(dtype="bfloat16")
            for s in ((m, k), (k, n))
        )
    except RuntimeError as e:
        pytest.skip(str(e))
    x, y = (lumen.to_numpy(t.to(dtype="float32")).astype(np.float64) for t in (a, b))
    dims = (((1,), (0,)), ((), ()))
    lumen.config.compiler.autotune = True
    try:
        got = lumen.compile(lambda a, b: prims.dot_general(a, b, dims, "float32"))(a, b)
    finally:
        lumen.config.compiler.reset()
    assert "autotuned dot_general" in capfd.readouterr().err
    np.testing.assert_allclose(lumen.to_numpy(got), x @ y, rtol=1e-3, atol=1e-2)


def _bf16_operands(shapes):
    """bfloat16 CUDA operands of `shapes`, standard normal, and their float64 copies (skips without CUDA)."""
    rng = np.random.default_rng(0)
    try:
        tensors = [
            lumen.from_numpy(rng.standard_normal(s).astype(np.float32)).to("cuda").to(dtype="bfloat16") for s in shapes
        ]
    except RuntimeError as e:
        pytest.skip(str(e))
    return tensors, [lumen.to_numpy(t.to(dtype="float32")).astype(np.float64) for t in tensors]


@pytest.mark.cuda
@pytest.mark.parametrize("config", lumen.autotune.CudaGemmConfig.candidates(), ids=repr)
@pytest.mark.parametrize("lhs_k, rhs_k", [(1, 0), (1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize(
    "batch, m, k, n",
    [(None, 256, 256, 512), (None, 200, 72, 136), (None, 256, 72, 136), (3, 128, 96, 200), (None, 130, 70, 15)],
    ids=["aligned", "partial", "partial n and k", "batched", "unaligned"],
)
def test_cuda_gemm_runs_every_candidate(config, lhs_k, rhs_k, batch, m, k, n):
    """Forced by ``lumen.autotune.use``, each of the CUDA GEMM's autotuning candidates matches NumPy, in every
    layout: on a shape every tile divides, one none does (partial tiles, a partial last k-tile), one only m's tiles
    divide (each dim's bounds checks apart), batched, and one of extents no multiple of 8 (narrower copies)."""
    lead = () if batch is None else (batch,)
    shapes = (lead + ((m, k) if lhs_k == 1 else (k, m)), lead + ((k, n) if rhs_k == 0 else (n, k)))
    (a, b), (x, y) = _bf16_operands(shapes)
    xm = x if lhs_k == 1 else np.swapaxes(x, -1, -2)
    yk = y if rhs_k == 0 else np.swapaxes(y, -1, -2)
    want = xm @ yk
    b0 = ((0,), (0,)) if batch else ((), ())
    dims = (((len(lead) + lhs_k,), (len(lead) + rhs_k,)), b0)
    with lumen.autotune.use(config):
        try:
            got = lumen.compile(lambda a, b: prims.dot_general(a, b, dims, "float32").to(dtype="bfloat16"))(a, b)
        except ValueError as e:
            # The candidates are every GPU's; a GPU of less shared memory than an A100's 164KB (an A6000's
            # 100KB) fits fewer stages. Forcing one it cannot fit raises, and the autotuner passes it over.
            if "do not fit shared memory" not in str(e):
                raise
            pytest.skip(str(e))
    np.testing.assert_allclose(lumen.to_numpy(got.to(dtype="float32")), want, rtol=2**-6, atol=2**-2)


@pytest.mark.cuda
def test_cuda_gemm_runs_a_forced_config(capfd):
    """A ``lumen.autotune.use`` config is what the GEMM runs: one too big for shared memory (128 x 256 x 64 at 5
    stages) fails to compile inside the block and the program runs again once it exits; and with autotuning on,
    a forced config's matmul is not timed."""
    (a, b), (x, y) = _bf16_operands(((1024, 1024), (1024, 1024)))
    dims = (((1,), (0,)), ((), ()))

    def f(a, b):
        """float32 matmul."""
        return prims.dot_general(a, b, dims, "float32")

    with lumen.autotune.use(lumen.autotune.CudaGemmConfig(128, 256, 64, 8, stages=5)):
        with pytest.raises(Exception):
            lumen.compile(f)(a, b)
    np.testing.assert_allclose(lumen.to_numpy(lumen.compile(f)(a, b)), x @ y, rtol=1e-3, atol=1e-2)

    capfd.readouterr()
    with (
        lumen.config.compiler.patch(autotune=True),
        lumen.autotune.use(lumen.autotune.CudaGemmConfig(128, 128, 32, 4)),
    ):
        got = lumen.compile(f)(a, b)
    assert "autotuning" not in capfd.readouterr().err
    np.testing.assert_allclose(lumen.to_numpy(got), x @ y, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("device", [MPS, TRITON_CUDA], indirect=True)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("lhs_k, rhs_k", [(1, 0), (1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize("m, k, n", [(512, 256, 512), (300, 200, 260), (5, 4096, 1000), (1, 4096, 4096)])
def test_tuned_matmul_matches_numpy_in_every_layout(device, dtype, lhs_k, rhs_k, m, k, n):
    """Tuned, a float matmul of 64K or more outputs, or of a few rows,
    runs on whichever candidate was fastest: lumen's simdgroup kernels,
    where Metal Performance Primitives compile ``matmul_mpp``, and for a
    few rows ``matmul_skinny``. Either operand may be transposed
    (contracting its first dimension rather than its last, or its last
    rather than its first), tiles may be left partial at the edges (300 x
    260 of 64-wide tiles, 5 rows of 8-row ones), and the result may round
    to bfloat16. Each matches NumPy, on CUDA (Triton's GEMM) too."""
    rng = np.random.default_rng(0)
    shapes = ((m, k) if lhs_k == 1 else (k, m), (k, n) if rhs_k == 0 else (n, k))
    try:
        a, b = (lumen.from_numpy(rng.standard_normal(s).astype(np.float32)).to(device).to(dtype=dtype) for s in shapes)
    except RuntimeError as e:
        pytest.skip(str(e))
    x, y = (lumen.to_numpy(t.to(dtype="float32")).astype(np.float64) for t in (a, b))
    want = (x if lhs_k == 1 else x.T) @ (y if rhs_k == 0 else y.T)
    dims = (((lhs_k,), (rhs_k,)), ((), ()))
    got = lumen.compile(lambda a, b: prims.dot_general(a, b, dims, "float32").to(dtype=dtype))(a, b)
    rtol = 1e-4 if dtype == "float32" else 2**-6
    np.testing.assert_allclose(lumen.to_numpy(got.to(dtype="float32")), want, rtol=rtol, atol=rtol * 16)


@pytest.mark.cuda
@pytest.mark.parametrize("config", lumen.autotune.TritonGemmConfig.candidates(), ids=repr)
@pytest.mark.parametrize("lhs_k, rhs_k", [(1, 0), (1, 1), (0, 0), (0, 1)])
@pytest.mark.parametrize("m, k, n", [(256, 256, 512), (200, 72, 136)])
def test_triton_gemm_runs_every_candidate(config, lhs_k, rhs_k, m, k, n):
    """Forced by ``lumen.autotune.use``, each of the Triton GEMM's autotuning candidates matches NumPy, in every
    layout, on a shape every tile divides and one none does."""
    shapes = ((m, k) if lhs_k == 1 else (k, m), (k, n) if rhs_k == 0 else (n, k))
    (a, b), (x, y) = _bf16_operands(shapes)
    want = (x if lhs_k == 1 else x.T) @ (y if rhs_k == 0 else y.T)
    dims = (((lhs_k,), (rhs_k,)), ((), ()))
    with lumen.config.compiler.patch(use_triton_backend=True), lumen.autotune.use(config):
        got = lumen.compile(lambda a, b: prims.dot_general(a, b, dims, "float32"))(a, b)
    np.testing.assert_allclose(lumen.to_numpy(got), want, rtol=1e-3, atol=1e-2)


# Matmuls each Metal GEMM algorithm runs, (m, k, n, rhs_k): tiled and MPP tiles over a whole matmul, skinny few
# output rows, GEMV a vector times a matrix contiguous along K (B as (n, k)) or a matrix times a column.
MPS_GEMM_SHAPES = {
    "tiled": [(256, 256, 512, 0)],
    "mpp": [(256, 256, 512, 0)],
    "skinny": [(8, 4096, 1024, 0)],
    "gemv": [(1, 512, 1024, 1), (1024, 512, 1, 0)],
}


# The Metal GEMM's candidates, in a build with Metal.
MPS_GEMM_CANDIDATES = lumen.autotune.MpsGemmConfig.candidates() if lumen.autotune.MpsGemmConfig else []


@pytest.mark.mps
@pytest.mark.parametrize("config", MPS_GEMM_CANDIDATES, ids=repr)
def test_mps_gemm_runs_every_candidate(config):
    """Forced by ``lumen.autotune.use``, each of the Metal GEMM's autotuning candidates matches NumPy on the bfloat16
    matmuls its algorithm runs (``MPS_GEMM_SHAPES``)."""
    rng = np.random.default_rng(0)
    for m, k, n, rhs_k in MPS_GEMM_SHAPES[config.algorithm]:
        try:
            a, b = (
                lumen.from_numpy(rng.standard_normal(s).astype(np.float32)).to("mps").to(dtype="bfloat16")
                for s in ((m, k), (k, n) if rhs_k == 0 else (n, k))
            )
        except RuntimeError as e:
            pytest.skip(str(e))
        x, y = (lumen.to_numpy(t.to(dtype="float32")).astype(np.float64) for t in (a, b))
        dims = (((1,), (rhs_k,)), ((), ()))
        with lumen.autotune.use(config):
            got = lumen.compile(lambda a, b: prims.dot_general(a, b, dims, "float32"))(a, b)
        np.testing.assert_allclose(lumen.to_numpy(got), x @ (y if rhs_k == 0 else y.T), rtol=1e-3, atol=1e-2)
