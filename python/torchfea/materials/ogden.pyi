from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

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

class Ogden(MaterialsBase[OgdenParameters]):
    Definition: ClassVar[type[OgdenDefinition]]
    Parameters: ClassVar[type[OgdenParameters]]
    @property
    def definition(self) -> OgdenDefinition: ...
    def get_definition(self) -> OgdenDefinition: ...
    @property
    def mu(self) -> torch.Tensor: ...
    @property
    def alpha(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
