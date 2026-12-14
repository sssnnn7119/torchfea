from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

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

class ArrudaBoyce(MaterialsBase[ArrudaBoyceParameters]):
    Definition: ClassVar[type[ArrudaBoyceDefinition]]
    Parameters: ClassVar[type[ArrudaBoyceParameters]]
    @property
    def definition(self) -> ArrudaBoyceDefinition: ...
    def get_definition(self) -> ArrudaBoyceDefinition: ...
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def N(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
