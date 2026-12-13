from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, BaseLoadRuntime, LoadDefinition, LoadParameters


@dataclass
class PressureParameters(LoadParameters):
    pressure: torch.Tensor


@dataclass
class PressureDefinition(LoadDefinition):
    instance_name: str
    surface_name: str


class PressureRuntime(BaseLoadRuntime):
    pass


class Pressure(BaseLoad):
    Definition = PressureDefinition
    Parameters = PressureParameters
    Runtime = PressureRuntime
