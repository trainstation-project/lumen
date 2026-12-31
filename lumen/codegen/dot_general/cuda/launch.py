import builtins
import linecache
import types

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr

from lumen.codegen.devices.cuda import VECTOR_BYTES, check, compiled_cubin, modules
from lumen.codegen.dot_general.cuda.ampere import AmpereGemm


DTYPES = {"float16": cutlass.Float16, "bfloat16": cutlass.BFloat16, "float32": cutlass.Float32}


def tensor_bytes(rank):
    return 8 + (4 * rank + 7) // 8 * 8 + 8 * (rank - 1)


def _module(name, source):
    filename = f"<lumen {name}>"
    # CuTe inspects generated functions' source via linecache.
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    module = types.ModuleType(name)
    exec(builtins.compile(source, filename, "exec"), vars(module))
    return module


def _launcher(gemm, pointers, inputs, fused):
    names = [f"p{i}" for i in range(pointers)]
    params = "".join(f"{p}, " for p in names)
    d = "None" if fused else "d"
    source = (
        f"def launch(a, b, {'' if fused else 'd, '}{params}stream):\n"
        f"    gemm(a, b, {d}, [{', '.join(names[:inputs])}], [{', '.join(names[inputs:])}], stream)\n"
    )
    filename = f"<lumen gemm launch {pointers} {inputs} {fused}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"gemm": gemm}
    exec(builtins.compile(source, filename, "exec"), scope)
    return cute.jit(scope["launch"])


def compile(
    a_dtype,
    b_dtype,
    d_dtype,
    a_major,
    b_major,
    d_major,
    batched,
    tile,
    aligned_m,
    aligned_n,
    aligned_k,
    layouts,
    epilogue=None,
    copy_bytes=(16, 16, 16),
):
    if a_dtype != b_dtype or a_dtype not in ("float16", "bfloat16"):
        raise RuntimeError(
            f"dot_general: the CUDA GEMM takes two float16 or bfloat16 operands, got {a_dtype} and {b_dtype}"
        )

    if d_dtype not in DTYPES:
        raise RuntimeError(f"dot_general: the CUDA GEMM writes float16, bfloat16 or float32, got {d_dtype}")

    ab, out = DTYPES[a_dtype], DTYPES[d_dtype]
    generated = None if epilogue is None else _module(*epilogue[:2])
    aligned = epilogue is not None and epilogue[2]
    gemm = AmpereGemm(
        cutlass.Float32,
        ab,
        tile_shape_mnk=tile[:3],
        NUM_WARPS=tile[3],
        ab_stage=tile[4] or None,
        aligned_m=aligned_m,
        aligned_n=aligned_n,
        aligned_k=aligned_k,
        epilogue=generated,
        epilogue_aligned=aligned,
        d_dtype=out,
        copy_bytes=tuple(copy_bytes) + (16,) * (3 - len(copy_bytes)),
    )

    tensors = [
        cute.runtime.make_fake_tensor(dtype, tuple(shape), stride=tuple(strides), assumed_align=width)
        for dtype, (shape, strides), width in zip((ab, ab, out), layouts, copy_bytes)
    ]

    align = VECTOR_BYTES if aligned else None
    pointers = [] if generated is None else generated.TYPES
    pointers = [make_ptr(t, VECTOR_BYTES, cute.AddressSpace.gmem, assumed_align=align) for t in pointers]
    launch = _launcher(gemm, len(pointers), 0 if generated is None else generated.INPUTS, generated is not None)

    compiled, cubin = compiled_cubin(launch, *tensors, *pointers, cute.runtime.make_fake_stream())
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, entry)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, entry)

    # Rust packs each tensor as CuTe lays its struct out: a mismatch must fail here, not launch on garbage.
    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    if sizes != [8] * (len(tensors) + len(pointers)):
        raise RuntimeError(f"dot_general: the CUDA GEMM's parameters are {sizes} bytes, not addresses")

    attribute = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    (status,) = cuda.cuFuncSetAttribute(function, attribute, gemm.shared_bytes)
    check(status, entry)

    if generated is None:
        extra_types = []
    else:
        used_in = set(generated.USED_INS)
        used_out = set(generated.USED_OUTS)
        extra_types = ["*" if i in used_in else "constexpr" for i in range(generated.ALL_INPUTS)] + [
            "*" if i in used_out else "constexpr" for i in range(generated.ALL_OUTPUTS)
        ]

    return int(function), gemm.NUM_WARPS, gemm.shared_bytes, True, ["tensor"] * len(tensors) + extra_types


INT_DTYPES = {"int32": cutlass.Int32, "int64": cutlass.Int64}


def compile_linear_cross_entropy(
    ab_dtype,
    target_dtype,
    target_stride,
    tile,
    aligned_m,
    aligned_n,
    aligned_k,
    layouts,
    copy_bytes=(16, 16),
):
    from lumen.codegen.dot_general.cuda.linear_cross_entropy import AmpereLinearCrossEntropy

    if ab_dtype not in ("float16", "bfloat16"):
        raise RuntimeError(f"linear_cross_entropy: the CUDA kernel takes float16 or bfloat16 operands, got {ab_dtype}")

    if target_dtype not in INT_DTYPES:
        raise RuntimeError(f"linear_cross_entropy: target must be int32 or int64, got {target_dtype}")

    ab, tgt = DTYPES[ab_dtype], INT_DTYPES[target_dtype]
    lce = AmpereLinearCrossEntropy(
        cutlass.Float32,
        ab,
        tgt,
        target_stride,
        tile_shape_mnk=tile[:3],
        NUM_WARPS=tile[3],
        ab_stage=tile[4] or None,
        aligned_m=aligned_m,
        aligned_n=aligned_n,
        aligned_k=aligned_k,
        copy_bytes=tuple(copy_bytes),
    )

    tensors = [
        cute.runtime.make_fake_tensor(ab, tuple(shape), stride=tuple(strides), assumed_align=width)
        for (shape, strides), width in zip(layouts, copy_bytes)
    ]
    target_ptr = make_ptr(tgt, tgt.width // 8, cute.AddressSpace.gmem, assumed_align=tgt.width // 8)
    partials = [make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4) for _ in range(3)]

    compiled, cubin = compiled_cubin(lce, *tensors, target_ptr, *partials, cute.runtime.make_fake_stream())
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, entry)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, entry)

    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    if sizes != [8] * 6:
        raise RuntimeError(f"linear_cross_entropy: the CUDA kernel's parameters are {sizes} bytes, not 6 addresses")

    attribute = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    (status,) = cuda.cuFuncSetAttribute(function, attribute, lce.shared_bytes)
    check(status, entry)

    return int(function), lce.NUM_WARPS, lce.shared_bytes, True, ["tensor", "tensor", "*", "*", "*", "*"]


def compile_linear_cross_entropy_combine(rows, tiles):
    from lumen.codegen.dot_general.cuda.linear_cross_entropy import CrossEntropyCombine

    combine = CrossEntropyCombine(rows, tiles)
    ptrs = [make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4) for _ in range(3)]
    compiled, cubin = compiled_cubin(combine, *ptrs, cute.runtime.make_fake_stream())
    (entry,) = compiled.kernel_info

    status, module = cuda.cuModuleLoadData(cubin)
    check(status, entry)
    modules.append(module)
    status, function = cuda.cuModuleGetFunction(module, entry.encode())
    check(status, entry)

    sizes = []
    while (info := cuda.cuFuncGetParamInfo(function, len(sizes)))[0] == cuda.CUresult.CUDA_SUCCESS:
        sizes.append(info[2])
    if sizes != [8] * 3:
        raise RuntimeError(
            f"linear_cross_entropy: the CUDA combine kernel's parameters are {sizes} bytes, not 3 addresses"
        )

    return int(function), combine.threads // 32, 0, True, ["*", "*", "*"]
