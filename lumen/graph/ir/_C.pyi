from typing import Any, Sequence

from lumen.tensor._C import Tensor


FUSION_SEPARATOR: str
"""What a fusion's label joins its primitives' names with (``mul → tanh → add``)."""


class Graph:
    """A graph of primitive ops, built by tracing (``lumen/graph/``)."""

    def __init__(self) -> None:
        """An empty graph."""

    def input(self, dtype: str, shape: Sequence[int]) -> int:
        """Adds a graph input of ``dtype`` and ``shape`` and returns its value."""

    def apply(self, name: str, inputs: Sequence[int], params: dict[str, Any] | None = None) -> int:
        """Appends primitive ``name`` (with ``params``) applied to ``inputs``,
        type-checking it, and returns its output value; raises ``ValueError``
        if it doesn't type-check."""

    def type_of(self, var: int) -> tuple[str, list[int]]:
        """The ``(dtype, shape)`` of ``var``; raises ``ValueError`` if it is
        not a value of this graph."""

    def inputs(self) -> list[int]:
        """The graph's input values, in order."""

    def outputs(self) -> list[int]:
        """The graph's output values, in order."""

    def prune(self) -> list[int | None]:
        """Remove the nodes no output depends on; each value's new number,
        or None if removed."""

    def _set_source(self, var: int, file: str, line: int) -> None:
        """Records ``file:line`` as the Python source of the node producing
        ``var``."""

    def _set_backward(self, backward: bool) -> None:
        """Sets whether nodes appended from now on compute gradients
        (autograd's backward pass)."""

    def _set_scope(self, ranges: Sequence[tuple[str, int]]) -> None:
        """Sets the profiler scope (``(name, call)`` ranges) of nodes appended
        from now on."""

    def precision_warnings(self) -> list[tuple[int, int, str]]:
        """A warning for each dot or sum rounded to a narrower dtype than it
        accumulates in, then cast back up: its output, the cast's, the
        message."""

    def nodes(self) -> list[dict[str, Any]]:
        """Each node: ``primitive``, ``text`` (with its parameters),
        ``fusion`` (``kernel``, ``body``, Metal ``source``; or None),
        ``inputs`` and ``output`` values, ``scope`` (its ``record_function``
        ranges) and ``sources`` (the ``(file, line)``s that traced it)."""

    def set_outputs(self, outputs: Sequence[int]) -> None:
        """Marks ``outputs`` as the graph's results; raises ``ValueError`` if
        one is not a value of this graph."""

    def run(self, inputs: Sequence[Tensor]) -> list[Tensor]:
        """Runs the graph on ``inputs`` with the reference CPU interpreter and
        returns its outputs."""

    def __str__(self) -> str:
        """The graph as text: its inputs, one line per node, its outputs."""

    def __repr__(self) -> str:
        """The same text as ``str``."""
