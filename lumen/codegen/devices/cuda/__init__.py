import builtins
import linecache
import tempfile

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr


VECTOR_BYTES = 16

# Keep loaded modules alive so their CUfunction handles remain valid.
modules = []


def compile(name, source, dtypes, aligned, threads, step_bytes):
    filename = f"<lumen {name}>"
    # CuTe reads its functions' source, so register the generated module's with linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"__name__": name}
    exec(builtins.compile(source, filename, "exec"), scope)

    align = VECTOR_BYTES if aligned else None
    types = [getattr(cutlass, d.removeprefix("cutlass.")) for d in dtypes]
    pointers = [make_ptr(t, VECTOR_BYTES, cute.AddressSpace.gmem, assumed_align=align) for t in types]
    compiled, cubin = compiled_cubin(scope["launch"], *pointers, 1, cuda.CUstream(0), aligned, threads, step_bytes)
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, name)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, name)

    return int(function), threads // 32, 0, True, ["*"] * len(dtypes)


def compiled_cubin(f, *args):
    """Isolated dump dir per compile because CuTe names cubins after the kernel, which collide across lumen kernels."""
    with tempfile.TemporaryDirectory() as dump:
        compiled = cute.compile(f, *args, options=f"--dump-dir={dump} --keep-cubin")
        return compiled, compiled.artifacts.CUBIN


def check(status, name):
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{name}: loading its CuTe kernel failed ({status.name})")
