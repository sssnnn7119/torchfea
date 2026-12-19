from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, LoadDefinition, LoadParameters


@dataclass
class SpringRpPointParameters(LoadParameters):
    k: torch.Tensor
    rest_length: torch.Tensor | None
    point: torch.Tensor


@dataclass
class SpringRpPointDefinition(LoadDefinition):
    rp_name: str


class SpringRpPoint(BaseLoad):
    __slots__ = ()
    Definition = SpringRpPointDefinition
    Parameters = SpringRpPointParameters
