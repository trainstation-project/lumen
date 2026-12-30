"""Helpers shared by the cross-entropy functions."""

from lumen.functional.functions import eq, iota


def _one_hot(target, n, dtype):
    """``target``'s classes of ``n`` as ``dtype`` rows of zeros and a one."""
    hit = eq(target.reshape(*target.shape, 1), iota(target.dtype, [n], 0))
    return hit.to(dtype=dtype)
