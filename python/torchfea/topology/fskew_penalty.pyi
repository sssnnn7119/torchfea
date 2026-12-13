from typing import ClassVar

import torch

from ..component import Device, TensorLike
from ..elements import (
    ElementEnergy,
    ElementEnergyDefinition,
    ElementEnergyParameters,
    ElementEnergyRuntime,
)

class FSkewPenaltyParameters(ElementEnergyParameters):
    """Nonnegative coefficients in full block order, scalar, [E,1] or [E,Q]."""

    penalty_factor: torch.Tensor
    def __init__(self, penalty_factor: TensorLike) -> None: ...

class FSkewPenaltyDefinition(ElementEnergyDefinition):
    parameters: FSkewPenaltyParameters
    def __init__(self, parameters: FSkewPenaltyParameters) -> None: ...

class FSkewPenaltyRuntime(ElementEnergyRuntime):
    def get_penalty_factor(self) -> torch.Tensor: ...
    @property
    def penalty_factor(self) -> torch.Tensor: ...

class FSkewPenalty(ElementEnergy[FSkewPenaltyParameters]):
    Definition: ClassVar[type[FSkewPenaltyDefinition]]
    Parameters: ClassVar[type[FSkewPenaltyParameters]]
    Runtime: ClassVar[type[FSkewPenaltyRuntime]]
    @property
    def definition(self) -> FSkewPenaltyDefinition: ...
    def get_definition(self) -> FSkewPenaltyDefinition: ...
    def get_parameters(self) -> FSkewPenaltyParameters: ...
    @property
    def parameters(self) -> FSkewPenaltyParameters: ...
    @parameters.setter
    def parameters(self, value: FSkewPenaltyParameters) -> None: ...
    def set_parameters(self, parameters: FSkewPenaltyParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> FSkewPenaltyRuntime: ...
