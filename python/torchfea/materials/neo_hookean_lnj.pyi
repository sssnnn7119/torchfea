from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class NeoHookeanLnJParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, kappa: TensorLike) -> None: ...

class NeoHookeanLnJDefinition(MaterialDefinition):
    parameters: NeoHookeanLnJParameters
    def __init__(self, parameters: NeoHookeanLnJParameters) -> None: ...

class NeoHookeanLnJRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class NeoHookeanLnJ(MaterialsBase[NeoHookeanLnJParameters]):
    Definition: ClassVar[type[NeoHookeanLnJDefinition]]
    Parameters: ClassVar[type[NeoHookeanLnJParameters]]
    Runtime: ClassVar[type[NeoHookeanLnJRuntime]]
    @property
    def definition(self) -> NeoHookeanLnJDefinition: ...
    def get_definition(self) -> NeoHookeanLnJDefinition: ...
    def get_parameters(self) -> NeoHookeanLnJParameters: ...
    @property
    def parameters(self) -> NeoHookeanLnJParameters: ...
    @parameters.setter
    def parameters(self, value: NeoHookeanLnJParameters) -> None: ...
    def set_parameters(self, parameters: NeoHookeanLnJParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> NeoHookeanLnJRuntime: ...
