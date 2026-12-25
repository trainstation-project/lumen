from typing import Any

from lumen.graph.ir._C import Graph


class Linear:
    """The linear program at the primals (``linearize``'s): its nodes in order and the values that depend on the
    seeds."""

    vars: set[int]
    """The values that depend on the seeds."""

    def __contains__(self, var: int | None) -> bool:
        """Whether ``var`` depends on the seeds."""

    def __len__(self) -> int:
        """The number of linear nodes."""


def jvp(graph: Graph, tape: list[tuple[Any, ...]], tangents: dict[int, int]) -> dict[int, int]:
    """``tangents`` (value -> tangent) extended with the tangent of each node ``tape`` recorded (forward mode)."""


def linearize(graph: Graph, tape: list[tuple[Any, ...]], seeds: dict[int, int]) -> tuple[Linear, dict[int, int]]:
    """The linear program of ``tape`` at the primals whose tangent seeds are ``seeds`` (primal -> placeholder), and
    each value's tangent."""


def backward_pass(graph: Graph, linear: Linear, cts: dict[int, int]) -> dict[int, int]:
    """``cts`` (value -> cotangent) of ``linear``'s outputs extended to its inputs, each node transposed in reverse
    order; the nodes it appends compute gradients."""


def dot_general_transpose(graph: Graph, ct: int, x: int, y: int, lhs: bool, params: dict[str, Any]) -> int:
    """The cotangent of the dot ``x @ y`` (``params`` its dot's) with respect to ``x`` (``lhs``) or ``y``, from
    its output's cotangent ``ct``."""


def narrowed(graph: Graph, ct: int, dtype: str) -> int:
    """``ct`` in ``dtype``: the value a widening cast made it from, else ``ct`` cast to it."""


class Fused:
    """A fused node of a tape (``substitute``): a pattern of the forward differentiated as a whole, its backward in
    Rust."""


def substitute(tape: list, leaves: list) -> list:
    """``tape`` with each pattern the compiler fuses replaced by one node: an attention (a flash-attention backward), an
    RMS norm written out (``F.rms_norm``'s node), a cross entropy of a dot's logits (a chunked backward), and dots
    sharing an operand among ``leaves``' weights (differentiated as the one dot they run as)."""
