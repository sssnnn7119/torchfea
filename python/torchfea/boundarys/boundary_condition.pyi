from collections.abc import Sequence
from typing import ClassVar

from ..component import Device
from .base import BaseBoundary, BoundaryDefinition, BoundaryParameters, BoundaryRuntime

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

class BoundaryConditionRuntime(BoundaryRuntime): ...

class BoundaryCondition(BaseBoundary[BoundaryConditionParameters]):
    Definition: ClassVar[type[BoundaryConditionDefinition]]
    Parameters: ClassVar[type[BoundaryConditionParameters]]
    Runtime: ClassVar[type[BoundaryConditionRuntime]]
    @property
    def definition(self) -> BoundaryConditionDefinition: ...
    def get_definition(self) -> BoundaryConditionDefinition: ...
    def get_parameters(self) -> BoundaryConditionParameters: ...
    @property
    def parameters(self) -> BoundaryConditionParameters: ...
    @parameters.setter
    def parameters(self, value: BoundaryConditionParameters) -> None: ...
    def set_parameters(self, parameters: BoundaryConditionParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> BoundaryConditionRuntime: ...
