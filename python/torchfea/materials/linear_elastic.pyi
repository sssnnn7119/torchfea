from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

class LinearElasticParameters(MaterialParameters):
    E: torch.Tensor
    nu: torch.Tensor
    def __init__(self, E: TensorLike, nu: TensorLike) -> None: ...

class LinearElasticDefinition(MaterialDefinition):
    parameters: LinearElasticParameters
    def __init__(self, parameters: LinearElasticParameters) -> None: ...

class LinearElastic(MaterialsBase[LinearElasticParameters]):
    Definition: ClassVar[type[LinearElasticDefinition]]
    Parameters: ClassVar[type[LinearElasticParameters]]
    @property
    def definition(self) -> LinearElasticDefinition: ...
    def get_definition(self) -> LinearElasticDefinition: ...
    @property
    def E(self) -> torch.Tensor: ...
    @property
    def nu(self) -> torch.Tensor: ...
