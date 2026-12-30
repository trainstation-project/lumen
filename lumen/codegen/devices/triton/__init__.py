import contextlib
import importlib
import linecache
import struct

import triton
import triton.language as tl
from triton.language.extra import libdevice

from lumen.codegen.random.triton.philox import philox_bits


kernels = {}


@triton.jit
def swap_pairs(x):
    a, b = tl.split(tl.reshape(x, (x.numel // 2, 2)))
    return tl.reshape(tl.join(b, a), x.shape)


def compiled(name, source):
    if name not in kernels:
        filename = f"<lumen {name}>"
        # Register the source with linecache so tracebacks and Triton's source inspection can see it.
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        scope = {
            "__name__": __name__,
            "triton": triton,
            "tl": tl,
            "libdevice": libdevice,
            "philox_bits": philox_bits,
            "swap_pairs": swap_pairs,
        }
        exec(compile(source, filename, "exec"), scope)
        kernels[name] = scope[name]
    return kernels[name]


@contextlib.contextmanager
def on_stream(stream):
    driver = triton.runtime.driver.active
    before = vars(driver).get("get_current_stream")
    driver.get_current_stream = lambda device=None: stream
    try:
        yield
    finally:
        if before is None:
            del driver.get_current_stream
        else:
            driver.get_current_stream = before


def functions(specs):
    return {param: compiled(name, source) for param, name, source in specs}


def scalar(x):
    # Pass float64 as int64 bits because Triton types Python float args as float32.
    if x.dtype == "float64":
        return struct.unpack("<q", struct.pack("<d", x.item()))[0]
    return x.item()


def compiled_launch(kernel, grid, args, kwargs):
    c = kernel.warmup(*args, grid=grid, **kwargs)
    c._init_handles()
    signature, types = c.src.signature, []

    def flat(t):
        if isinstance(t, tuple):
            for x in t:
                flat(x)
        else:
            types.append(t)

    for i, p in enumerate(kernel.params):
        if not p.is_constexpr:
            flat(signature[p.name] if p.name in signature else signature[i])
    md = c.metadata
    plain = (
        md.num_ctas == 1
        and not md.launch_cooperative_grid
        and not md.launch_pdl
        and not md.global_scratch_size
        and not md.profile_scratch_size
    )
    return int(c.function), md.num_warps, md.shared, plain, types


def template(module, kernel, tensors, scalars, specs, constexprs, programs, block_size, warps, compile=False):
    if programs == 0:
        return None
    kernel = getattr(importlib.import_module(module), kernel)
    extra = tuple(scalar(x) if k in scalars else x for k, x in enumerate(tensors))
    kwargs = dict(**functions(specs), **constexprs, BLOCK_SIZE=block_size, num_warps=warps, enable_fp_fusion=False)
    if compile:
        return compiled_launch(kernel, (programs,), (extra,), kwargs)
    kernel[(programs,)](extra, **kwargs)


def launch(name, source, inputs, scalars, out, specs, n, programs, block_size, warps, compile=False):
    if n == 0:
        return None
    args = [*(scalar(x) if k in scalars else x for k, x in enumerate(inputs)), out, n]
    kernel = compiled(name, source)
    kwargs = dict(**functions(specs), BLOCK_SIZE=block_size, num_warps=warps, enable_fp_fusion=False)
    if compile:
        return compiled_launch(kernel, (programs,), args, kwargs)
    kernel[(programs,)](*args, **kwargs)
