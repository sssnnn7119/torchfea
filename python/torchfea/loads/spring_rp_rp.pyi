from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters

class SpringRpRpParameters(LoadParameters):
    k: torch.Tensor
    rest_length: torch.Tensor | None
    def __init__(
        self, k: TensorLike, rest_length: TensorLike | None = None
    ) -> None: ...

class SpringRpRpDefinition(LoadDefinition):
    rp_name1: str
    rp_name2: str
    def __init__(self, rp_name1: str, rp_name2: str) -> None: ...

class SpringRpRpRuntime(BaseLoadRuntime): ...

class SpringRpRp(BaseLoad[SpringRpRpParameters]):
    Definition: ClassVar[type[SpringRpRpDefinition]]
    Parameters: ClassVar[type[SpringRpRpParameters]]
    Runtime: ClassVar[type[SpringRpRpRuntime]]
    @property
    def definition(self) -> SpringRpRpDefinition: ...
    def get_definition(self) -> SpringRpRpDefinition: ...
    def get_parameters(self) -> SpringRpRpParameters | None: ...
    @property
    def parameters(self) -> SpringRpRpParameters | None: ...
    @parameters.setter
    def parameters(self, value: SpringRpRpParameters) -> None: ...
    def set_parameters(self, parameters: SpringRpRpParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> SpringRpRpRuntime: ...
