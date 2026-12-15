from typing import ClassVar

from ..component import TensorLike
from .penalty_joint import PenaltyJoint, PenaltyJointDefinition, PenaltyJointParameters

class SphericalJointParameters(PenaltyJointParameters):
    def __init__(self, k: TensorLike, connection_point: TensorLike) -> None: ...

class SphericalJointDefinition(PenaltyJointDefinition):
    def __init__(self, rp_name1: str, rp_name2: str) -> None: ...

class SphericalJoint(PenaltyJoint[SphericalJointParameters]):
    Definition: ClassVar[type[SphericalJointDefinition]]
    Parameters: ClassVar[type[SphericalJointParameters]]
    @property
    def definition(self) -> SphericalJointDefinition: ...
    def get_definition(self) -> SphericalJointDefinition: ...
