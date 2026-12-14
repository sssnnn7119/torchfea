from typing import ClassVar

from .base import BaseConstraint, ConstraintDefinition, ConstraintParameters

class CoupleParameters(ConstraintParameters): ...

class CoupleDefinition(ConstraintDefinition):
    instance_name: str
    node_set_name: str
    rp_name: str
    def __init__(
        self, instance_name: str, node_set_name: str, rp_name: str
    ) -> None: ...

class Couple(BaseConstraint[CoupleParameters]):
    Definition: ClassVar[type[CoupleDefinition]]
    Parameters: ClassVar[type[CoupleParameters]]
    @property
    def definition(self) -> CoupleDefinition: ...
    def get_definition(self) -> CoupleDefinition: ...
