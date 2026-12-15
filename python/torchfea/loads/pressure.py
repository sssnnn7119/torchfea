from __future__ import annotations

from dataclasses import dataclass

import torch

from .base import BaseLoad, LoadDefinition, LoadParameters


@dataclass
class PressureParameters(LoadParameters):
    pressure: torch.Tensor


@dataclass
class PressureDefinition(LoadDefinition):
    instance_name: str
    surface_name: str


class Pressure(BaseLoad):
    __slots__ = ()
    Definition = PressureDefinition
    Parameters = PressureParameters
