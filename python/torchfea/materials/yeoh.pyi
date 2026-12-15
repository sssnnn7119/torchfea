from typing import ClassVar

import torch

from ..component import TensorLike
from .base import MaterialDefinition, MaterialParameters, MaterialsBase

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

class Yeoh(MaterialsBase[YeohParameters]):
    Definition: ClassVar[type[YeohDefinition]]
    Parameters: ClassVar[type[YeohParameters]]
    @property
    def definition(self) -> YeohDefinition: ...
    def get_definition(self) -> YeohDefinition: ...
    @property
    def c1(self) -> torch.Tensor: ...
    @property
    def c2(self) -> torch.Tensor: ...
    @property
    def c3(self) -> torch.Tensor: ...
    @property
    def kappa(self) -> torch.Tensor: ...
