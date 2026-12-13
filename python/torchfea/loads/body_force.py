from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class BodyForceParameters(LoadParameters):
    force_density: torch.Tensor


@dataclass
class BodyForceDefinition(LoadDefinition):
    instance_name: str
    element_name: str


class BodyForceRuntime(BaseLoadRuntime):
    pass


class BodyForce(BaseLoad):
    Definition = BodyForceDefinition
    Parameters = BodyForceParameters
    Runtime = BodyForceRuntime
