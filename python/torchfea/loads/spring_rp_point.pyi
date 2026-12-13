from typing import ClassVar

import torch

from ..component import Device, TensorLike
from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters

class SpringRpPointParameters(LoadParameters):
    k: torch.Tensor
    point: torch.Tensor
    rest_length: torch.Tensor | None
    def __init__(
        self, k: TensorLike, point: TensorLike, rest_length: TensorLike | None = None
    ) -> None: ...

class SpringRpPointDefinition(LoadDefinition):
    rp_name: str
    def __init__(self, rp_name: str) -> None: ...

class SpringRpPointRuntime(BaseLoadRuntime): ...

class SpringRpPoint(BaseLoad[SpringRpPointParameters]):
    Definition: ClassVar[type[SpringRpPointDefinition]]
    Parameters: ClassVar[type[SpringRpPointParameters]]
    Runtime: ClassVar[type[SpringRpPointRuntime]]
    @property
    def definition(self) -> SpringRpPointDefinition: ...
    def get_definition(self) -> SpringRpPointDefinition: ...
    def get_parameters(self) -> SpringRpPointParameters | None: ...
    @property
    def parameters(self) -> SpringRpPointParameters | None: ...
    @parameters.setter
    def parameters(self, value: SpringRpPointParameters) -> None: ...
    def set_parameters(self, parameters: SpringRpPointParameters) -> None: ...
    def get_runtime(self, device: Device = "cpu") -> SpringRpPointRuntime: ...
