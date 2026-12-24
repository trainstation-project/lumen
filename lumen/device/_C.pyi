from typing import Literal, Protocol, final


DeviceLike = str | device


@final
class device:
    """A device type plus an optional index, modeled on ``torch.device``."""

    def __new__(cls, device: str | "device", index: int | None = None) -> "device": ...
    @property
    def type(self) -> Literal["cpu", "mps", "cuda", "tpu", "meta"]: ...
    @property
    def index(self) -> int | None: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...


class _DeviceModule(Protocol):
    """A device type's module (``lumen.cuda``, PyTorch's ``torch.cuda``)."""

    def device_count(self) -> int: ...
    def is_available(self) -> bool: ...
    def synchronize(self, device: DeviceLike | None = None) -> None: ...


class _TpuDeviceProperties:
    """What a TPU is (``lumen.tpu.get_device_properties``, PyTorch's ``torch.cuda.get_device_properties``)."""

    name: str
    total_memory: int
    vmem: int
    sparse_cores: int
    sparse_subcores: int
    lanes: int
    sublanes: int


class _TpuModule(_DeviceModule):
    def get_device_properties(self, device: DeviceLike | int | None = None) -> _TpuDeviceProperties:
        """The properties of TPU ``device``, the first TPU by default."""


cpu: _DeviceModule
cuda: _DeviceModule
meta: _DeviceModule
mps: _DeviceModule
tpu: _TpuModule
