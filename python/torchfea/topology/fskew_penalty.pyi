from typing import ClassVar

import torch

from ..component import TensorLike
from ..elements import ElementEnergy, ElementEnergyDefinition, ElementEnergyParameters

class FSkewPenaltyParameters(ElementEnergyParameters):
    """Nonnegative coefficients in full block order, scalar, [E,1] or [E,Q]."""

    penalty_factor: torch.Tensor
    def __init__(self, penalty_factor: TensorLike) -> None: ...

class FSkewPenaltyDefinition(ElementEnergyDefinition):
    parameters: FSkewPenaltyParameters
    def __init__(self, parameters: FSkewPenaltyParameters) -> None: ...

class FSkewPenalty(ElementEnergy[FSkewPenaltyParameters]):
    Definition: ClassVar[type[FSkewPenaltyDefinition]]
    Parameters: ClassVar[type[FSkewPenaltyParameters]]
    @property
    def definition(self) -> FSkewPenaltyDefinition: ...
    def get_definition(self) -> FSkewPenaltyDefinition: ...
    def get_parameters(self) -> FSkewPenaltyParameters: ...
    @property
    def parameters(self) -> FSkewPenaltyParameters: ...
    def get_penalty_factor(self) -> torch.Tensor: ...
    @property
    def penalty_factor(self) -> torch.Tensor: ...
