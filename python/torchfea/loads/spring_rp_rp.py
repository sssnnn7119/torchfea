from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class SpringRpRpParameters(LoadParameters):
    k: torch.Tensor
    rest_length: torch.Tensor | None = None


@dataclass
class SpringRpRpDefinition(LoadDefinition):
    rp_name1: str
    rp_name2: str


class SpringRpRpRuntime(BaseLoadRuntime):
    pass


class SpringRpRp(BaseLoad):
    Definition = SpringRpRpDefinition
    Parameters = SpringRpRpParameters
    Runtime = SpringRpRpRuntime
