from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters

class PenaltyDofParameters(LoadParameters):
    k: torch.Tensor
    target: torch.Tensor
    def __init__(self, k: TensorLike, target: TensorLike) -> None: ...

class PenaltyDofDefinition(LoadDefinition):
    obj_name: str
    local_dof: int
    obj_type: str
    def __init__(
        self, obj_name: str, local_dof: int, obj_type: str = "auto"
    ) -> None: ...

class PenaltyDofRuntime(BaseLoadRuntime): ...

class PenaltyDof(BaseLoad[PenaltyDofParameters]):
    Definition: ClassVar[type[PenaltyDofDefinition]]
    Parameters: ClassVar[type[PenaltyDofParameters]]
    Runtime: ClassVar[type[PenaltyDofRuntime]]
    @property
    def definition(self) -> PenaltyDofDefinition: ...
    def get_definition(self) -> PenaltyDofDefinition: ...
    def get_parameters(self) -> PenaltyDofParameters | None: ...
    @property
    def parameters(self) -> PenaltyDofParameters | None: ...
    @parameters.setter
    def parameters(self, value: PenaltyDofParameters) -> None: ...
    def set_parameters(self, parameters: PenaltyDofParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> PenaltyDofRuntime: ...
