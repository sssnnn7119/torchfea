from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, LoadDefinition, LoadParameters


@dataclass
class MomentParameters(LoadParameters):
    moment: torch.Tensor


@dataclass
class MomentDefinition(LoadDefinition):
    rp_name: str


class Moment(BaseLoad):
    __slots__ = ()
    Definition = MomentDefinition
    Parameters = MomentParameters
