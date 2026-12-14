from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

class NeoHookeanParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, kappa: TensorLike) -> None: ...

class NeoHookeanDefinition(MaterialDefinition):
    parameters: NeoHookeanParameters
    def __init__(self, parameters: NeoHookeanParameters) -> None: ...

class NeoHookean(MaterialsBase[NeoHookeanParameters]):
    Definition: ClassVar[type[NeoHookeanDefinition]]
    Parameters: ClassVar[type[NeoHookeanParameters]]
    @property
    def definition(self) -> NeoHookeanDefinition: ...
    def get_definition(self) -> NeoHookeanDefinition: ...
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
