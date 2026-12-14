from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

class ConcentrateForceParameters(LoadParameters):
    force: torch.Tensor
    def __init__(self, force: TensorLike) -> None: ...

class ConcentrateForceDefinition(LoadDefinition):
    rp_name: str
    def __init__(self, rp_name: str) -> None: ...

class ConcentrateForce(BaseLoad[ConcentrateForceParameters]):
    Definition: ClassVar[type[ConcentrateForceDefinition]]
    Parameters: ClassVar[type[ConcentrateForceParameters]]
    @property
    def definition(self) -> ConcentrateForceDefinition: ...
    def get_definition(self) -> ConcentrateForceDefinition: ...
