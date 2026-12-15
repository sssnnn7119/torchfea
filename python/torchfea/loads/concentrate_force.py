from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, LoadDefinition, LoadParameters


@dataclass
class ConcentrateForceParameters(LoadParameters):
    force: torch.Tensor


@dataclass
class ConcentrateForceDefinition(LoadDefinition):
    rp_name: str


class ConcentrateForce(BaseLoad):
    __slots__ = ()
    Definition = ConcentrateForceDefinition
    Parameters = ConcentrateForceParameters
