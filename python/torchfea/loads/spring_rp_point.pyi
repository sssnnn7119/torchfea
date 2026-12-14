from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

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

class SpringRpPoint(BaseLoad[SpringRpPointParameters]):
    Definition: ClassVar[type[SpringRpPointDefinition]]
    Parameters: ClassVar[type[SpringRpPointParameters]]
    @property
    def definition(self) -> SpringRpPointDefinition: ...
    def get_definition(self) -> SpringRpPointDefinition: ...
