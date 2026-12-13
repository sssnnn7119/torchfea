from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class NeoHookeanParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, kappa: TensorLike) -> None: ...

class NeoHookeanDefinition(MaterialDefinition):
    parameters: NeoHookeanParameters
    def __init__(self, parameters: NeoHookeanParameters) -> None: ...

class NeoHookeanRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class NeoHookean(MaterialsBase[NeoHookeanParameters]):
    Definition: ClassVar[type[NeoHookeanDefinition]]
    Parameters: ClassVar[type[NeoHookeanParameters]]
    Runtime: ClassVar[type[NeoHookeanRuntime]]
    @property
    def definition(self) -> NeoHookeanDefinition: ...
    def get_definition(self) -> NeoHookeanDefinition: ...
    def get_parameters(self) -> NeoHookeanParameters: ...
    @property
    def parameters(self) -> NeoHookeanParameters: ...
    @parameters.setter
    def parameters(self, value: NeoHookeanParameters) -> None: ...
    def set_parameters(self, parameters: NeoHookeanParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> NeoHookeanRuntime: ...
