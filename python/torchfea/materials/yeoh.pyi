from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class YeohParameters(MaterialParameters):
    c1: torch.Tensor
    c2: torch.Tensor
    c3: torch.Tensor
    kappa: torch.Tensor
    def __init__(
        self, c1: TensorLike, c2: TensorLike, c3: TensorLike, kappa: TensorLike
    ) -> None: ...

class YeohDefinition(MaterialDefinition):
    parameters: YeohParameters
    def __init__(self, parameters: YeohParameters) -> None: ...

class YeohRuntime(MaterialsBaseRuntime):
    @property
    def c1(self) -> torch.Tensor: ...
    @property
    def c2(self) -> torch.Tensor: ...
    @property
    def c3(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class Yeoh(MaterialsBase[YeohParameters]):
    Definition: ClassVar[type[YeohDefinition]]
    Parameters: ClassVar[type[YeohParameters]]
    Runtime: ClassVar[type[YeohRuntime]]
    @property
    def definition(self) -> YeohDefinition: ...
    def get_definition(self) -> YeohDefinition: ...
    def get_parameters(self) -> YeohParameters: ...
    @property
    def parameters(self) -> YeohParameters: ...
    @parameters.setter
    def parameters(self, value: YeohParameters) -> None: ...
    def set_parameters(self, parameters: YeohParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> YeohRuntime: ...
