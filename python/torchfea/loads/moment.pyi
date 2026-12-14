from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

class MomentParameters(LoadParameters):
    moment: torch.Tensor
    def __init__(self, moment: TensorLike) -> None: ...

class MomentDefinition(LoadDefinition):
    rp_name: str
    def __init__(self, rp_name: str) -> None: ...

class Moment(BaseLoad[MomentParameters]):
    Definition: ClassVar[type[MomentDefinition]]
    Parameters: ClassVar[type[MomentParameters]]
    @property
    def definition(self) -> MomentDefinition: ...
    def get_definition(self) -> MomentDefinition: ...
