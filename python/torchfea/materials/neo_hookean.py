from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from .base import MaterialDefinition, MaterialParameters, MaterialsBase


@dataclass
class NeoHookeanParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class NeoHookeanDefinition(MaterialDefinition):
    parameters: NeoHookeanParameters


class NeoHookean(MaterialsBase):
    Definition = NeoHookeanDefinition
    Parameters = NeoHookeanParameters
    _fields = ("mu", "kappa")

    @property
    def mu(self) -> torch.Tensor:
        return call("NeoHookean_get_mu", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("NeoHookean_get_kappa", self._handle)
