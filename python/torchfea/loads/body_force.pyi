from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

class BodyForceParameters(LoadParameters):
    force_density: torch.Tensor
    def __init__(self, force_density: TensorLike) -> None: ...

class BodyForceDefinition(LoadDefinition):
    instance_name: str
    element_name: str
    def __init__(self, instance_name: str, element_name: str) -> None: ...

class BodyForce(BaseLoad[BodyForceParameters]):
    Definition: ClassVar[type[BodyForceDefinition]]
    Parameters: ClassVar[type[BodyForceParameters]]
    @property
    def definition(self) -> BodyForceDefinition: ...
    def get_definition(self) -> BodyForceDefinition: ...
