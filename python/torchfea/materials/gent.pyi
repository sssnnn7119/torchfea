from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class GentParameters(MaterialParameters):
    mu: torch.Tensor
    Jm: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, Jm: TensorLike, kappa: TensorLike) -> None: ...

class GentDefinition(MaterialDefinition):
    parameters: GentParameters
    def __init__(self, parameters: GentParameters) -> None: ...

class GentRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def Jm(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class Gent(MaterialsBase[GentParameters]):
    Definition: ClassVar[type[GentDefinition]]
    Parameters: ClassVar[type[GentParameters]]
    Runtime: ClassVar[type[GentRuntime]]
    @property
    def definition(self) -> GentDefinition: ...
    def get_definition(self) -> GentDefinition: ...
    def get_parameters(self) -> GentParameters: ...
    @property
    def parameters(self) -> GentParameters: ...
    @parameters.setter
    def parameters(self, value: GentParameters) -> None: ...
    def set_parameters(self, parameters: GentParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> GentRuntime: ...
