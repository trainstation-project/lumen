from lumen.functional.functions import eq, iota


def _one_hot(target, n, dtype):
    hit = eq(target.reshape(*target.shape, 1), iota(target.dtype, [n], 0))
    return hit.to(dtype=dtype)
