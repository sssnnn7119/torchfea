from typing import ClassVar

import torch

from ..component import TensorLike
from .base import BaseLoad, LoadDefinition, LoadParameters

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

class SpringRpRp(BaseLoad[SpringRpRpParameters]):
    Definition: ClassVar[type[SpringRpRpDefinition]]
    Parameters: ClassVar[type[SpringRpRpParameters]]
    @property
    def definition(self) -> SpringRpRpDefinition: ...
    def get_definition(self) -> SpringRpRpDefinition: ...
