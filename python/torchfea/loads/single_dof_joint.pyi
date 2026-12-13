from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .penalty_joint import (
    PenaltyJoint,
    PenaltyJointDefinition,
    PenaltyJointParameters,
    PenaltyJointRuntime,
)

class SingleDoFJointParameters(PenaltyJointParameters):
    free_direction: torch.Tensor
    def __init__(
        self, k: TensorLike, connection_point: TensorLike, free_direction: TensorLike
    ) -> None: ...

class SingleDoFJointDefinition(PenaltyJointDefinition):
    def __init__(self, rp_name1: str, rp_name2: str) -> None: ...

class SingleDoFJointRuntime(PenaltyJointRuntime): ...

class SingleDoFJoint(PenaltyJoint[SingleDoFJointParameters]):
    Definition: ClassVar[type[SingleDoFJointDefinition]]
    Parameters: ClassVar[type[SingleDoFJointParameters]]
    Runtime: ClassVar[type[SingleDoFJointRuntime]]
    @property
    def definition(self) -> SingleDoFJointDefinition: ...
    def get_definition(self) -> SingleDoFJointDefinition: ...
    def get_parameters(self) -> SingleDoFJointParameters | None: ...
    @property
    def parameters(self) -> SingleDoFJointParameters | None: ...
    @parameters.setter
    def parameters(self, value: SingleDoFJointParameters) -> None: ...
    def set_parameters(self, parameters: SingleDoFJointParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> SingleDoFJointRuntime: ...
