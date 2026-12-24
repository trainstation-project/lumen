"""Ref indexing tests ported from JAX Pallas: ref.at views, strided and dynamic slices, scalar loads on TPU."""

import numpy as np
import pytest

import lumen
from lumen.kernels import pallas as pl


pytestmark = pytest.mark.tpu


def tpu(a, dtype=None):
    """Numpy array ``a`` on the TPU, as ``dtype`` (cast on the host)."""
    t = lumen.from_numpy(np.ascontiguousarray(a))
    if dtype is not None and t.dtype != str(dtype):
        t = t.to(dtype=str(dtype))
    return t.to("tpu")


def host(t):
    """A tensor's values as numpy (16-bit floats as float32)."""
    t = t.to("cpu")
    if t.dtype in ("bfloat16", "float16"):
        t = t.to(dtype="float32")
    return lumen.to_numpy(t)


def run(call, *args):
    """``call`` (a ``pl.pallas_call``) compiled for the TPU, on ``args``."""
    return lumen.compile(call, device="tpu")(*args)


_INDEXING_TEST_CASES = [
    ((4, 8, 128), (...,), (4, 8, 128)),
    ((4, 8, 128), (0,), (8, 128)),
    ((4, 8, 128), (pl.ds(1, 2),), (2, 8, 128)),
    ((4, 8, 128), (pl.ds(2, 2),), (2, 8, 128)),
    ((4, 8, 128), (pl.ds(2, 2), 0), (8, 128)),
    ((4, 8, 128), (pl.ds(2, 2), 1), (8, 128)),
    ((4, 8, 128), (slice(2, 4), 1), (8, 128)),
    ((4, 8, 128), (slice(2, 4), slice(0, 1), 0), (8, 128)),
    ((4, 8, 128), ((0, pl.ds(0, 8), pl.ds(0, 128)), ...), (8, 128)),
    ((4, 8, 128), (..., (0, pl.ds(0, 8), pl.ds(0, 128)), ...), (8, 128)),
]
_INDEXING_IDS = [
    "ellipsis",
    "int",
    "ds_1_2",
    "ds_2_2",
    "ds_2_2_then_0",
    "ds_2_2_then_1",
    "slice_then_1",
    "slice_slice_then_0",
    "tuple_then_ellipsis",
    "ellipsis_tuple_ellipsis",
]


def _maybe_ds_to_slice(x):
    """Converts a `pl.ds` to the equivalent Python slice for numpy reference indexing."""
    if isinstance(x, pl.ds):
        return slice(x.start, x.start + x.size)
    return x


def test_simple_ndindexer():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_invalid_ndindexer():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


@pytest.mark.parametrize("case", ["int_oob", "slice_oob", "Slice_2_2_oob", "Slice_0_4_oob"])
def test_invalid_ndindexer_oob(case):
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_padding():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_ellipsis():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_slices():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_arrays():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_arrays_and_broadcasting():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_arrays_and_invalid_broadcasting():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_ref():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_transformed_ref():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_multiple_refs():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_ref_and_int():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_indexer_with_all_types():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_symbolic_shape():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer_with_symbolic_shape_full_slice():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


@pytest.mark.parametrize("case", ["slice_indexer", "int_indexer"])
def test_ndindexer_with_symbolic_shape_skips_bounds_check(case):
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_ndindexer():
    """Skipped: covers JAX's NDIndexer internals, which lumen.kernels.pallas doesn't have."""
    pytest.skip("JAX's NDIndexer internals")


def test_multi_indexing_interpreter_only():
    """Skipped: needs JAX's interpret mode."""
    pytest.skip("Only supported in interpret mode")


def test_multi_indexing_destination_ref():
    """Skipped: needs JAX's interpret mode."""
    pytest.skip("Only supported in interpret mode")


def test_ellipsis_indexing_iterpret_only():
    """Skipped: needs JAX's interpret mode."""
    pytest.skip("Only supported in interpret mode")


def test_vmap_nd_indexing():
    """Skipped: vmap of nd-indexing is not enabled."""
    pytest.skip("TODO(necula): enable this test; was in jax_triton.")


@pytest.mark.parametrize("case", _INDEXING_TEST_CASES, ids=_INDEXING_IDS)
def test_can_load_with_ref_at(case):
    """Loads through chained `ref.at[...]` views match numpy indexing."""
    in_shape, indexers, out_shape = case
    dtype = "float32"

    def body(x_ref, y_ref):
        """Narrows `x_ref` by all but the last indexer, then loads with the last."""
        for indexer in indexers[:-1]:
            x_ref = x_ref.at[indexer]
        x = x_ref[indexers[-1]]
        y_ref[...] = x

    x = np.random.default_rng(0).standard_normal(in_shape, dtype=np.float32)
    y = x
    for indexer in indexers:
        if not isinstance(indexer, tuple):
            indexer = (indexer,)
        indexer = tuple(map(_maybe_ds_to_slice, indexer))
        y = y[indexer]
    assert y.shape == out_shape
    out = run(pl.pallas_call(body, out_shape=pl.ShapeDtypeStruct(y.shape, dtype)), tpu(x))
    np.testing.assert_allclose(host(out), y)


@pytest.mark.parametrize("case", _INDEXING_TEST_CASES, ids=_INDEXING_IDS)
def test_can_store_with_ref_at(case):
    """Stores through chained `ref.at[...]` views land where numpy indexing puts them."""
    in_shape, indexers, val_shape = case
    dtype = "float32"

    def body(x_ref, y_ref):
        """Zeroes the output, narrows it by all but the last indexer and stores the input there."""
        y_ref[...] = lumen.zeros(y_ref.shape, dtype=y_ref.dtype)
        for indexer in indexers[:-1]:
            y_ref = y_ref.at[indexer]
        x = x_ref[...]
        y_ref[indexers[-1]] = x

    val = np.random.default_rng(0).standard_normal(val_shape, dtype=np.float32)
    x = np.zeros(in_shape, dtype=dtype)
    y = x
    for indexer in indexers:
        if not isinstance(indexer, tuple):
            indexer = (indexer,)
        indexer = tuple(map(_maybe_ds_to_slice, indexer))
        y = y[indexer]
    assert y.shape == val_shape
    y[...] = val
    out = run(pl.pallas_call(body, out_shape=pl.ShapeDtypeStruct(x.shape, dtype)), tpu(val))
    np.testing.assert_allclose(host(out), x)


def _strided_cases(count=10):
    """Returns `count` seeded random (ref shape, start indices, strides) cases."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(count):
        ref_shape = ((8, 8, 32), (7, 7, 33))[rng.integers(2)]
        indices = (int(rng.integers(0, 7)), int(rng.integers(0, 7)), int(rng.integers(0, 32)))
        strides = tuple(int(s) for s in rng.integers(1, 11, 3))
        cases.append(pytest.param(ref_shape, indices, strides, id=f"{ref_shape}-{indices}-{strides}"))
    return cases


@pytest.mark.parametrize("slice_type", ["slice", "ds"])
@pytest.mark.parametrize("ref_shape, indices, strides", _strided_cases())
def test_strided_load_and_store(slice_type, ref_shape, indices, strides):
    """Strided loads and stores via `slice` or `pl.ds` with a stride match numpy strided slicing."""
    ref_shape = (*ref_shape, 128)
    indices = (*indices, 0)
    strides = (*strides, 1)
    vec_shape = [(n - i + s - 1) // s for n, i, s in zip(ref_shape, indices, strides)]
    dtype = "float32"

    def body(x_ref, y_ref1, y_ref2):
        """Loads a strided slice into `y_ref1`, then stores it back strided into `y_ref2`."""
        if slice_type == "slice":
            slices = tuple(slice(i, rs, s) for i, rs, s in zip(indices, ref_shape, strides))
        else:
            slices = tuple(pl.ds(i, vs, s) for i, vs, s in zip(indices, vec_shape, strides))
        y_ref1[...] = x_ref[slices]
        y_ref2[slices] = y_ref1[...]

    x = np.random.default_rng(0).standard_normal(ref_shape, dtype=np.float32)
    call = pl.pallas_call(
        body, out_shape=[pl.ShapeDtypeStruct(vec_shape, dtype), pl.ShapeDtypeStruct(ref_shape, dtype)]
    )
    y1, y2 = run(call, tpu(x))
    slices = tuple(slice(i, n, s) for n, i, s in zip(ref_shape, indices, strides))
    expected = x[slices]
    np.testing.assert_allclose(host(y1), expected, err_msg="Strided Load Error")
    np.testing.assert_allclose(host(y2)[slices], expected, err_msg="Strided Store Error")


def _stride_0_cases(count=10):
    """Returns `count` seeded random (shape, strides, indices) cases with stride 0 or 1 on the leading dims."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(count):
        rank = int(rng.integers(2, 5))
        shape = (*(int(s) for s in rng.integers(1, 11, rank - 1)), 128)
        strides = (*(int(s) for s in rng.integers(0, 2, rank - 1)), 1)
        indices = tuple(int(rng.integers(0, n)) if s == 0 else 0 for n, s in zip(shape, strides))
        cases.append(pytest.param(shape, strides, indices, id=f"{shape}-{strides}-{indices}"))
    return cases


@pytest.mark.parametrize("shape, strides, indices", _stride_0_cases())
def test_load_and_broadcast_with_stride_0(shape, strides, indices):
    """A `pl.ds` with stride 0 loads one index broadcast along that dimension."""
    dtype = "float32"

    def body(x_ref, y_ref):
        """Loads with stride-0 `pl.ds` on the selected dims."""
        slices = tuple(pl.ds(i, n, s) for i, n, s in zip(indices, shape, strides))
        y_ref[...] = x_ref[slices]

    x = np.random.default_rng(33).standard_normal(shape, dtype=np.float32)
    y = run(pl.pallas_call(body, out_shape=pl.ShapeDtypeStruct(shape, dtype)), tpu(x))
    slices = tuple(slice(i, n, 1) if s != 0 else slice(i, i + 1, 1) for i, n, s in zip(indices, shape, strides))
    expected = np.broadcast_to(x[slices], shape)
    np.testing.assert_allclose(host(y), expected)


def vmem_smem():
    """Returns in_specs placing the first operand in VMEM and the second in SMEM."""
    return [pl.BlockSpec(memory_space=pl.VMEM), pl.BlockSpec(memory_space=pl.SMEM)]


def test_load_with_dynamic_2nd_minor_index():
    """Loads `k` rows starting at an SMEM-held index on the second-to-last dimension."""
    m, n = 32, 128
    k = 10
    start = 2

    def kernel(x_ref, indices, y_ref):
        """Copies rows `indices[0]..indices[0] + k` of `x_ref`."""
        y_ref[...] = x_ref[pl.ds(indices[0], k)]

    x = np.arange(m * n, dtype=np.int32).reshape((m, n))
    indices = np.array([start], np.int32)
    call = pl.pallas_call(kernel, out_shape=pl.ShapeDtypeStruct((k, n), "int32"), in_specs=vmem_smem())
    res = host(run(call, tpu(x), tpu(indices)))
    np.testing.assert_array_equal(res, x[start : start + k, :])


def test_store_with_dynamic_2nd_minor_index():
    """Stores into rows starting at an SMEM-held index on the second-to-last dimension."""
    m, n = 10, 128
    k = 32
    start = 2

    def kernel(x_ref, indices, y_ref):
        """Writes `x_ref` into rows starting at `indices[0]`."""
        y_ref[pl.ds(indices[0], m)] = x_ref[...]

    x = np.arange(m * n, dtype=np.int32).reshape((m, n))
    indices = np.array([start], np.int32)
    call = pl.pallas_call(kernel, out_shape=pl.ShapeDtypeStruct((k, n), "int32"), in_specs=vmem_smem())
    res = host(run(call, tpu(x), tpu(indices)))
    np.testing.assert_array_equal(res[start : start + m, :], x)


def test_load_one_row_with_dynamic_2nd_minor_index():
    """Loads a single row at a dynamic index from a 3-D ref."""
    b, m, n = 4, 16, 256
    start = 3

    def kernel(x_ref, indices, y_ref):
        """Copies row `indices[0]` of every leading slice."""
        y_ref[...] = x_ref[:, pl.ds(indices[0], 1), :]

    x = np.arange(b * m * n, dtype=np.int32).reshape((b, m, n))
    indices = np.array([start], np.int32)
    call = pl.pallas_call(kernel, out_shape=pl.ShapeDtypeStruct((b, 1, n), "int32"), in_specs=vmem_smem())
    res = host(run(call, tpu(x), tpu(indices)))
    np.testing.assert_array_equal(res, x[:, start : start + 1, :])


def test_store_one_row_with_dynamic_2nd_minor_index():
    """Stores a single row at a dynamic index into a 3-D ref."""
    b, m, n = 4, 16, 256
    start = 3

    def kernel(x_ref, indices, y_ref):
        """Writes `x_ref` into row `indices[0]` of every leading slice."""
        y_ref[:, pl.ds(indices[0], 1), :] = x_ref[...]

    x = np.arange(b * 1 * n, dtype=np.int32).reshape((b, 1, n))
    indices = np.array([start], np.int32)
    call = pl.pallas_call(kernel, out_shape=pl.ShapeDtypeStruct((b, m, n), "int32"), in_specs=vmem_smem())
    res = host(run(call, tpu(x), tpu(indices)))
    np.testing.assert_array_equal(res[:, start : start + 1, :], x)


def test_scalar_load_from_vmem():
    """A scalar loaded from VMEM indexes both a store and a DMA between output slices."""

    def kernel(x_ref, o_ref, sem_ref):
        """Writes `x[1, 2]` into output slice `x[1, 2]` and DMAs that slice into the next one."""
        o_ref[...] = lumen.zeros(o_ref.shape, dtype=o_ref.dtype)
        scalar_val = x_ref[1, 2]
        o_ref[scalar_val] = lumen.ones(o_ref.shape[1:], dtype=o_ref.dtype) * scalar_val
        desc = pl.make_async_copy(o_ref.at[scalar_val], o_ref.at[scalar_val + 1], sem_ref)
        desc.start()
        desc.wait()

    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    call = pl.pallas_call(
        kernel,
        out_shape=pl.ShapeDtypeStruct((8, 8, 128), "int32"),
        grid=(1,),
        scratch_shapes=[pl.SemaphoreType.DMA],
    )
    res = host(run(call, tpu(x)))
    expected = np.zeros_like(res)
    expected[6] = np.ones((8, 128), np.int32) * 6
    expected[7] = np.ones((8, 128), np.int32) * 6
    np.testing.assert_array_equal(res, expected)


_ADVANCED_INDEXER_TEST_CASES = [
    ((3, 2), lambda arr, a, b, c, d: arr[2]),
    ((12, 12), lambda arr, a, b, c, d: arr[::4, ::4]),
    ((16, 16), lambda arr, a, b, c, d: arr[1:14:2, 2:13:4]),
    ((8, 2), lambda arr, a, b, c, d: arr[1::3, :]),
    ((4, 3), lambda arr, a, b, c, d: arr[a]),
    ((4, 3, 2), lambda arr, a, b, c, d: arr[c, c]),
    ((4, 3), lambda arr, a, b, c, d: arr[2, a]),
    ((4, 3), lambda arr, a, b, c, d: arr[a, 2]),
    ((4, 3), lambda arr, a, b, c, d: arr[a, :]),
    ((4, 3), lambda arr, a, b, c, d: arr[:, a]),
    ((6, 8, 3), lambda arr, a, b, c, d: arr[c, ::3]),
    ((8, 6, 3), lambda arr, a, b, c, d: arr[::3, c]),
    ((8, 8, 3), lambda arr, a, b, c, d: arr[::4, ::2, a]),
    ((8, 8, 3), lambda arr, a, b, c, d: arr[::4, a, ::2]),
    ((8, 8, 3, 7), lambda arr, a, b, c, d: arr[b, ::4, a, ::2]),
    ((3, 8, 8, 7), lambda arr, a, b, c, d: arr[b, a, ::4, ::2]),
    ((16, 3, 6, 2), lambda arr, a, b, c, d: arr[::4, a, 1::2, b]),
    ((8, 8, 3, 6), lambda arr, a, b, c, d: arr[b, ::4, a, a]),
    ((8, 8, 3, 6), lambda arr, a, b, c, d: arr[b[:, None], ::4, a[None], a[:, None]]),
    ((5, 8, 8, 3), lambda arr, a, b, c, d: arr[2, ::4, ::2, a]),
    ((5, 8, 8, 3), lambda arr, a, b, c, d: arr[2, ::4, a, ::2]),
]


@pytest.mark.parametrize(
    "in_shape, indexing_func",
    _ADVANCED_INDEXER_TEST_CASES,
    ids=[str(i) for i in range(len(_ADVANCED_INDEXER_TEST_CASES))],
)
def test_advanced_indexer(in_shape, indexing_func):
    """Skipped: numpy-style advanced indexing of refs is not supported on TPU."""
    pytest.skip("Advanced indexers are not supported on TPU")

    a = np.array([1, 1, 1, 1, 1], dtype=np.int32)
    b = np.array([1, 2, 2, 2, 2], dtype=np.int32)
    c = np.array([1, 0, 2, 2, -1, 1], dtype=np.int32)
    d = np.array([1, 0, 0, 0, 0, 1], dtype=np.bool_)

    x = np.arange(np.prod(in_shape), dtype=np.float32).reshape(in_shape)
    y = indexing_func(x, a, b, c, d)

    def kernel(x_ref, a_ref, b_ref, c_ref, d_ref, o_ref):
        """Applies `indexing_func` to `x_ref` with the loaded index arrays."""
        a = a_ref[...]
        b = b_ref[...]
        c = c_ref[...]
        d = d_ref[...]
        o = indexing_func(x_ref, a, b, c, d)
        o_ref[...] = o

    call = pl.pallas_call(kernel, out_shape=pl.ShapeDtypeStruct(y.shape, "float32"))
    y_ = run(call, tpu(x), tpu(a), tpu(b), tpu(c), tpu(d))
    np.testing.assert_array_equal(host(y_), y)
