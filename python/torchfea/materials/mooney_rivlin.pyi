from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

class MooneyRivlinParameters(MaterialParameters):
    c10: torch.Tensor
    c01: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, c10: TensorLike, c01: TensorLike, kappa: TensorLike) -> None: ...

class MooneyRivlinDefinition(MaterialDefinition):
    parameters: MooneyRivlinParameters
    def __init__(self, parameters: MooneyRivlinParameters) -> None: ...

class MooneyRivlin(MaterialsBase[MooneyRivlinParameters]):
    Definition: ClassVar[type[MooneyRivlinDefinition]]
    Parameters: ClassVar[type[MooneyRivlinParameters]]
    @property
    def definition(self) -> MooneyRivlinDefinition: ...
    def get_definition(self) -> MooneyRivlinDefinition: ...
    @property
    def c10(self) -> torch.Tensor: ...
    @property
    def c01(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
