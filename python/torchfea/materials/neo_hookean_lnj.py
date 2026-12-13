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
class NeoHookeanLnJParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class NeoHookeanLnJDefinition(MaterialDefinition):
    parameters: NeoHookeanLnJParameters


class NeoHookeanLnJRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("NeoHookeanLnJRuntime_get_mu", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("NeoHookeanLnJRuntime_get_kappa", self._handle)


class NeoHookeanLnJ(MaterialsBase):
    Definition = NeoHookeanLnJDefinition
    Parameters = NeoHookeanLnJParameters
    Runtime = NeoHookeanLnJRuntime
    _fields = ("mu", "kappa")
