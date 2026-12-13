from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class MomentParameters(LoadParameters):
    moment: torch.Tensor


@dataclass
class MomentDefinition(LoadDefinition):
    rp_name: str


class MomentRuntime(BaseLoadRuntime):
    pass


class Moment(BaseLoad):
    Definition = MomentDefinition
    Parameters = MomentParameters
    Runtime = MomentRuntime
