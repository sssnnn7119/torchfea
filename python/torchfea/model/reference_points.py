from dataclasses import dataclass
from collections.abc import Sequence


@dataclass(frozen=True)
class ReferencePoint:
    """Specifies the initial position of a six-DOF native reference point."""

    node: Sequence[float]
