from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)

class LinearElasticParameters(MaterialParameters):
    E: torch.Tensor
    nu: torch.Tensor
    def __init__(self, E: TensorLike, nu: TensorLike) -> None: ...

class LinearElasticDefinition(MaterialDefinition):
    parameters: LinearElasticParameters
    def __init__(self, parameters: LinearElasticParameters) -> None: ...

class LinearElasticRuntime(MaterialsBaseRuntime):
    @property
    def E(self) -> torch.Tensor: ...
    @property
    def nu(self) -> torch.Tensor: ...

class LinearElastic(MaterialsBase[LinearElasticParameters]):
    Definition: ClassVar[type[LinearElasticDefinition]]
    Parameters: ClassVar[type[LinearElasticParameters]]
    Runtime: ClassVar[type[LinearElasticRuntime]]
    @property
    def definition(self) -> LinearElasticDefinition: ...
    def get_definition(self) -> LinearElasticDefinition: ...
    def get_parameters(self) -> LinearElasticParameters: ...
    @property
    def parameters(self) -> LinearElasticParameters: ...
    @parameters.setter
    def parameters(self, value: LinearElasticParameters) -> None: ...
    def set_parameters(self, parameters: LinearElasticParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> LinearElasticRuntime: ...
