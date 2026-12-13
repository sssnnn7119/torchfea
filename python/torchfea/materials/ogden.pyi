from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class OgdenParameters(MaterialParameters):
    mu: torch.Tensor
    alpha: torch.Tensor
    kappa: torch.Tensor
    def __init__(
        self, mu: TensorLike, alpha: TensorLike, kappa: TensorLike
    ) -> None: ...

class OgdenDefinition(MaterialDefinition):
    parameters: OgdenParameters
    def __init__(self, parameters: OgdenParameters) -> None: ...

class OgdenRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def alpha(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class Ogden(MaterialsBase[OgdenParameters]):
    Definition: ClassVar[type[OgdenDefinition]]
    Parameters: ClassVar[type[OgdenParameters]]
    Runtime: ClassVar[type[OgdenRuntime]]
    @property
    def definition(self) -> OgdenDefinition: ...
    def get_definition(self) -> OgdenDefinition: ...
    def get_parameters(self) -> OgdenParameters: ...
    @property
    def parameters(self) -> OgdenParameters: ...
    @parameters.setter
    def parameters(self, value: OgdenParameters) -> None: ...
    def set_parameters(self, parameters: OgdenParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> OgdenRuntime: ...
