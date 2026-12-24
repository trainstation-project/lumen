from typing import Any, Sequence

from lumen.tensor._C import Tensor


FUSION_SEPARATOR: str
"""What a fusion's label joins its primitives' names with (``mul → tanh → add``)."""


class Graph:
    """A graph of primitive ops, built by tracing (``lumen/graph/``)."""

    def __init__(self) -> None: ...
    def input(self, dtype: str, shape: Sequence[int]) -> int: ...
    def apply(self, name: str, inputs: Sequence[int], params: dict[str, Any] | None = None) -> int: ...
    def type_of(self, var: int) -> tuple[str, list[int]]: ...
    def inputs(self) -> list[int]: ...
    def outputs(self) -> list[int]: ...
    def prune(self) -> list[int | None]:
        """Remove the nodes no output depends on; each value's new number,
        or None if removed."""

    def precision_warnings(self) -> list[tuple[int, int, str]]:
        """A warning for each dot or sum rounded to a narrower dtype than it
        accumulates in, then cast back up: its output, the cast's, the
        message."""

    def nodes(self) -> list[dict[str, Any]]:
        """Each node: ``primitive``, ``text`` (with its parameters),
        ``fusion`` (``kernel``, ``body``, Metal ``source``; or None),
        ``inputs`` and ``output`` values, ``scope`` (its ``record_function``
        ranges) and ``sources`` (the ``(file, line)``s that traced it)."""

    def set_outputs(self, outputs: Sequence[int]) -> None: ...
    def run(self, inputs: Sequence[Tensor]) -> list[Tensor]: ...
