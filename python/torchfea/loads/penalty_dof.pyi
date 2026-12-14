from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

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

class PenaltyDof(BaseLoad[PenaltyDofParameters]):
    Definition: ClassVar[type[PenaltyDofDefinition]]
    Parameters: ClassVar[type[PenaltyDofParameters]]
    @property
    def definition(self) -> PenaltyDofDefinition: ...
    def get_definition(self) -> PenaltyDofDefinition: ...
