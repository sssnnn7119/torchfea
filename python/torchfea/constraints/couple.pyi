from typing import ClassVar

from ..component import Device
from .base import (
    BaseConstraint,
    BaseConstraintRuntime,
    ConstraintDefinition,
    ConstraintParameters,
)

class CoupleParameters(ConstraintParameters): ...

class CoupleDefinition(ConstraintDefinition):
    instance_name: str
    node_set_name: str
    rp_name: str
    def __init__(
        self, instance_name: str, node_set_name: str, rp_name: str
    ) -> None: ...

class CoupleRuntime(BaseConstraintRuntime): ...

class Couple(BaseConstraint[CoupleParameters]):
    Definition: ClassVar[type[CoupleDefinition]]
    Parameters: ClassVar[type[CoupleParameters]]
    Runtime: ClassVar[type[CoupleRuntime]]
    @property
    def definition(self) -> CoupleDefinition: ...
    def get_definition(self) -> CoupleDefinition: ...
    def get_parameters(self) -> CoupleParameters: ...
    @property
    def parameters(self) -> CoupleParameters: ...
    @parameters.setter
    def parameters(self, value: CoupleParameters) -> None: ...
    def set_parameters(self, parameters: CoupleParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> CoupleRuntime: ...
