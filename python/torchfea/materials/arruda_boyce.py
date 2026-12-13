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
class ArrudaBoyceParameters(MaterialParameters):
    mu: torch.Tensor
    N: torch.Tensor
    kappa: torch.Tensor


@dataclass
class ArrudaBoyceDefinition(MaterialDefinition):
    parameters: ArrudaBoyceParameters
    abaqus_volume: bool = False


class ArrudaBoyceRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("ArrudaBoyceRuntime_get_mu", self._handle)

    @property
    def N(self) -> torch.Tensor:
        return call("ArrudaBoyceRuntime_get_n", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("ArrudaBoyceRuntime_get_kappa", self._handle)


class ArrudaBoyce(MaterialsBase):
    Definition = ArrudaBoyceDefinition
    Parameters = ArrudaBoyceParameters
    Runtime = ArrudaBoyceRuntime
    _fields = ("mu", "n", "kappa")
