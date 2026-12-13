from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from .base import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
)


@dataclass
class MooneyRivlinParameters(MaterialParameters):
    c10: torch.Tensor
    c01: torch.Tensor
    kappa: torch.Tensor


@dataclass
class MooneyRivlinDefinition(MaterialDefinition):
    parameters: MooneyRivlinParameters


class MooneyRivlinRuntime(MaterialsBaseRuntime):
    @property
    def c10(self) -> torch.Tensor:
        return call("MooneyRivlinRuntime_get_c10", self._handle)

    @property
    def c01(self) -> torch.Tensor:
        return call("MooneyRivlinRuntime_get_c01", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("MooneyRivlinRuntime_get_kappa", self._handle)


class MooneyRivlin(MaterialsBase):
    Definition = MooneyRivlinDefinition
    Parameters = MooneyRivlinParameters
    Runtime = MooneyRivlinRuntime
    _fields = ("c10", "c01", "kappa")
