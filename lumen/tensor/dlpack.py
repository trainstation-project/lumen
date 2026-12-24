"""DLPack export (``Tensor.__dlpack__``) and import (``from_dlpack``) for lumen tensors."""

import enum

from lumen._native import LIBRARY_NAME
from lumen.device import device
from lumen.runtime.stream._C import Stream
from lumen.tensor import _C


__all__ = ["DLDeviceType", "from_dlpack"]


class DLDeviceType(enum.IntEnum):
    """The ``DLDeviceType`` values lumen's devices map to (``dlpack.h``)."""

    kDLCPU = 1
    kDLCUDA = 2
    kDLMetal = 8


# lumen device type name to its DLPack device type.
_DEVICE_TYPES = {
    "cpu": DLDeviceType.kDLCPU,
    "cuda": DLDeviceType.kDLCUDA,
    "mps": DLDeviceType.kDLMetal,
}


def __dlpack_device__(self):
    """``(device_type, device_id)`` of this tensor's device."""
    d = device(self.device)
    return (_DEVICE_TYPES[d.type], d.index or 0)


def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
    """This tensor as a DLPack capsule, a view of the same memory.

    ``stream`` is the consumer's CUDA stream. ``None`` (the default) or ``1``
    is the legacy default stream: the export waits for lumen's queued work on
    the tensor's device. ``-1`` asks for no synchronization, for a consumer
    already ordered after that work (one launching on lumen's stream). For any
    other stream, the stream waits for lumen's queued work, without blocking
    the host.

    ``max_version`` is the newest DLPack version the consumer reads: 1.0 or
    newer gets a versioned capsule, older or ``None`` the legacy one.
    ``dl_device`` asks for the tensor on another device, which copies unless
    ``copy`` is ``False``; lumen cannot copy on the same device, so
    ``copy=True`` without a new device raises ``BufferError``.
    """
    if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
        if copy is False:
            raise ValueError(
                f"cannot export a tensor on {self.device} to DLPack device " f"{tuple(dl_device)} without copying"
            )
        return __dlpack__(self.to(_device_of(dl_device)), stream=stream, max_version=max_version)
    if copy:
        raise BufferError(f"{LIBRARY_NAME} cannot copy a tensor on the same device when exporting it")

    if stream is not None and not isinstance(stream, int):
        raise TypeError("stream must be ``int`` or ``None``")
    d = device(self.device)
    if d.type == "cuda":
        if stream == 0:
            raise ValueError("stream 0 is ambiguous on CUDA; use 1 for the legacy default stream")
        if stream == 2:
            raise BufferError("the per-thread default stream is not supported")
        if stream not in (None, -1, 1):
            Stream(d, stream_id=stream).wait_stream(Stream(d))
    elif stream not in (None, -1):
        raise ValueError(f"stream must be None or -1 for a tensor on {self.device}")

    # -1: the consumer is ordered after lumen's queued work already, so the export doesn't wait for it.
    wait = stream != -1
    if max_version is None or max_version[0] < 1:
        return _C._to_dlpack(self, wait)
    return _C._to_dlpack_versioned(self, wait)


def _device_of(dl_device):
    """The lumen device a ``(device_type, device_id)`` pair names."""
    device_type, device_id = dl_device
    names = {v: k for k, v in _DEVICE_TYPES.items()}
    if device_type not in names:
        raise BufferError(f"unsupported DLPack device type {device_type}")
    name = names[device_type]
    return f"{name}:{device_id}"


def from_dlpack(ext_tensor):
    """A lumen tensor sharing the memory of ``ext_tensor``: any object with
    ``__dlpack__`` (a NumPy array, a PyTorch tensor, a lumen tensor), or a
    raw DLPack capsule, which is consumed and cannot be imported again."""
    if hasattr(ext_tensor, "__dlpack__"):
        # Ask for a versioned capsule, and for CUDA sync on the legacy default stream lumen uses.
        kwargs = {"max_version": (1, 0)}
        device_type, _ = ext_tensor.__dlpack_device__()
        if device_type == DLDeviceType.kDLCUDA:
            kwargs["stream"] = 1
        try:
            capsule = ext_tensor.__dlpack__(**kwargs)
        # Producers that predate DLPack 1.0 take no ``max_version``.
        except TypeError:
            del kwargs["max_version"]
            capsule = ext_tensor.__dlpack__(**kwargs)
    else:
        capsule = ext_tensor
    return _C._from_dlpack(capsule)
