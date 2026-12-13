from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class MooneyRivlinParameters(MaterialParameters):
    c10: torch.Tensor
    c01: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, c10: TensorLike, c01: TensorLike, kappa: TensorLike) -> None: ...

class MooneyRivlinDefinition(MaterialDefinition):
    parameters: MooneyRivlinParameters
    def __init__(self, parameters: MooneyRivlinParameters) -> None: ...

class MooneyRivlinRuntime(MaterialsBaseRuntime):
    @property
    def c10(self) -> torch.Tensor: ...
    @property
    def c01(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class MooneyRivlin(MaterialsBase[MooneyRivlinParameters]):
    Definition: ClassVar[type[MooneyRivlinDefinition]]
    Parameters: ClassVar[type[MooneyRivlinParameters]]
    Runtime: ClassVar[type[MooneyRivlinRuntime]]
    @property
    def definition(self) -> MooneyRivlinDefinition: ...
    def get_definition(self) -> MooneyRivlinDefinition: ...
    def get_parameters(self) -> MooneyRivlinParameters: ...
    @property
    def parameters(self) -> MooneyRivlinParameters: ...
    @parameters.setter
    def parameters(self, value: MooneyRivlinParameters) -> None: ...
    def set_parameters(self, parameters: MooneyRivlinParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> MooneyRivlinRuntime: ...
