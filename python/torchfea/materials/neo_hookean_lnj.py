from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from .base import MaterialDefinition, MaterialParameters, MaterialsBase


@dataclass
class NeoHookeanLnJParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class NeoHookeanLnJDefinition(MaterialDefinition):
    parameters: NeoHookeanLnJParameters


class NeoHookeanLnJ(MaterialsBase):
    Definition = NeoHookeanLnJDefinition
    Parameters = NeoHookeanLnJParameters
    _fields = ("mu", "kappa")

    @property
    def mu(self) -> torch.Tensor:
        return call("NeoHookeanLnJ_get_mu", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("NeoHookeanLnJ_get_kappa", self._handle)
