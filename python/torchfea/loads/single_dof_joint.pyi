from typing import ClassVar

import torch

from ..component import TensorLike
from .penalty_joint import PenaltyJoint, PenaltyJointDefinition, PenaltyJointParameters

class SingleDoFJointParameters(PenaltyJointParameters):
    free_direction: torch.Tensor
    def __init__(
        self, k: TensorLike, connection_point: TensorLike, free_direction: TensorLike
    ) -> None: ...

class SingleDoFJointDefinition(PenaltyJointDefinition):
    def __init__(self, rp_name1: str, rp_name2: str) -> None: ...

class SingleDoFJoint(PenaltyJoint[SingleDoFJointParameters]):
    Definition: ClassVar[type[SingleDoFJointDefinition]]
    Parameters: ClassVar[type[SingleDoFJointParameters]]
    @property
    def definition(self) -> SingleDoFJointDefinition: ...
    def get_definition(self) -> SingleDoFJointDefinition: ...
