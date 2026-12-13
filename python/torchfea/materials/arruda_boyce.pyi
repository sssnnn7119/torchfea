from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class ArrudaBoyceParameters(MaterialParameters):
    mu: torch.Tensor
    N: torch.Tensor
    kappa: torch.Tensor
    def __init__(self, mu: TensorLike, N: TensorLike, kappa: TensorLike) -> None: ...

class ArrudaBoyceDefinition(MaterialDefinition):
    parameters: ArrudaBoyceParameters
    abaqus_volume: bool
    def __init__(
        self, parameters: ArrudaBoyceParameters, abaqus_volume: bool = False
    ) -> None: ...

class ArrudaBoyceRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def N(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...

class ArrudaBoyce(MaterialsBase[ArrudaBoyceParameters]):
    Definition: ClassVar[type[ArrudaBoyceDefinition]]
    Parameters: ClassVar[type[ArrudaBoyceParameters]]
    Runtime: ClassVar[type[ArrudaBoyceRuntime]]
    @property
    def definition(self) -> ArrudaBoyceDefinition: ...
    def get_definition(self) -> ArrudaBoyceDefinition: ...
    def get_parameters(self) -> ArrudaBoyceParameters: ...
    @property
    def parameters(self) -> ArrudaBoyceParameters: ...
    @parameters.setter
    def parameters(self, value: ArrudaBoyceParameters) -> None: ...
    def set_parameters(self, parameters: ArrudaBoyceParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> ArrudaBoyceRuntime: ...
