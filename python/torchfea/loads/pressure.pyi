from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

class PressureParameters(LoadParameters):
    pressure: torch.Tensor
    def __init__(self, pressure: TensorLike) -> None: ...

class PressureDefinition(LoadDefinition):
    instance_name: str
    surface_name: str
    def __init__(self, instance_name: str, surface_name: str) -> None: ...

class Pressure(BaseLoad[PressureParameters]):
    Definition: ClassVar[type[PressureDefinition]]
    Parameters: ClassVar[type[PressureParameters]]
    @property
    def definition(self) -> PressureDefinition: ...
    def get_definition(self) -> PressureDefinition: ...
