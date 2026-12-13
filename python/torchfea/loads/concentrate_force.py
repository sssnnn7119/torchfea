from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class ConcentrateForceParameters(LoadParameters):
    force: torch.Tensor


@dataclass
class ConcentrateForceDefinition(LoadDefinition):
    rp_name: str


class ConcentrateForceRuntime(BaseLoadRuntime):
    pass


class ConcentrateForce(BaseLoad):
    Definition = ConcentrateForceDefinition
    Parameters = ConcentrateForceParameters
    Runtime = ConcentrateForceRuntime
