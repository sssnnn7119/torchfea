from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

class GentParameters(MaterialParameters):
    mu: torch.Tensor
    Jm: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, Jm: TensorLike, kappa: TensorLike) -> None: ...

class GentDefinition(MaterialDefinition):
    parameters: GentParameters
    def __init__(self, parameters: GentParameters) -> None: ...

class Gent(MaterialsBase[GentParameters]):
    Definition: ClassVar[type[GentDefinition]]
    Parameters: ClassVar[type[GentParameters]]
    @property
    def definition(self) -> GentDefinition: ...
    def get_definition(self) -> GentDefinition: ...
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def Jm(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
