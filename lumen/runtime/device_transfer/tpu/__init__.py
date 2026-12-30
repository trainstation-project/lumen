from lumen.codegen.devices.tpu import pallas
from lumen.kernels import pallas as pl


def program(spec):
    """A copy of the host rows to the row of scalar 0; with ``device_rows``, of that many rows from the row of scalar 0
    to the row of scalar 1, in device memory."""
    if "device_rows" in spec:
        n = spec["device_rows"]

        def kernel(rows, memory, result, sem):
            src, dst = rows[0], rows[1]
            pl.async_copy(memory.of(src).at[pl.ds(src, n)], result.of(dst).at[pl.ds(dst, n)], sem).wait()

        return pallas.program(kernel, spec, scratch=[pl.SemaphoreType.DMA])

    n = spec["host_rows"]

    def kernel(rows, host, memory, result, sem):
        dst = rows[0]
        pl.async_copy(host, result.of(dst).at[pl.ds(dst, n)], sem).wait()

    return pallas.program(kernel, spec, scratch=[pl.SemaphoreType.DMA])
