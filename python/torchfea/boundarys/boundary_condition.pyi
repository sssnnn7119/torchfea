from collections.abc import Sequence
from typing import ClassVar

from .base import BaseBoundary, BoundaryDefinition, BoundaryParameters

class BoundaryConditionParameters(BoundaryParameters): ...

class BoundaryConditionDefinition(BoundaryDefinition):
    instance_name: str
    node_set_name: str
    components: Sequence[int]
    def __init__(
        self,
        instance_name: str,
        node_set_name: str,
        components: Sequence[int] = (0, 1, 2),
    ) -> None: ...

class BoundaryCondition(BaseBoundary[BoundaryConditionParameters]):
    Definition: ClassVar[type[BoundaryConditionDefinition]]
    Parameters: ClassVar[type[BoundaryConditionParameters]]
    @property
    def definition(self) -> BoundaryConditionDefinition: ...
    def get_definition(self) -> BoundaryConditionDefinition: ...
