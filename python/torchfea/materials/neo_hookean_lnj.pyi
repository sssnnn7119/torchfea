from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

class NeoHookeanLnJParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, kappa: TensorLike) -> None: ...

class NeoHookeanLnJDefinition(MaterialDefinition):
    parameters: NeoHookeanLnJParameters
    def __init__(self, parameters: NeoHookeanLnJParameters) -> None: ...

class NeoHookeanLnJ(MaterialsBase[NeoHookeanLnJParameters]):
    Definition: ClassVar[type[NeoHookeanLnJDefinition]]
    Parameters: ClassVar[type[NeoHookeanLnJParameters]]
    @property
    def definition(self) -> NeoHookeanLnJDefinition: ...
    def get_definition(self) -> NeoHookeanLnJDefinition: ...
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
