from collections.abc import Sequence
from typing import ClassVar

from .base import BaseBoundary, BoundaryDefinition, BoundaryParameters

class BoundaryConditionRpParameters(BoundaryParameters): ...

class BoundaryConditionRpDefinition(BoundaryDefinition):
    rp_name: str
    components: Sequence[int]
    def __init__(
        self, rp_name: str, components: Sequence[int] = (0, 1, 2, 3, 4, 5)
    ) -> None: ...

class BoundaryConditionRp(BaseBoundary[BoundaryConditionRpParameters]):
    Definition: ClassVar[type[BoundaryConditionRpDefinition]]
    Parameters: ClassVar[type[BoundaryConditionRpParameters]]
    @property
    def definition(self) -> BoundaryConditionRpDefinition: ...
    def get_definition(self) -> BoundaryConditionRpDefinition: ...
