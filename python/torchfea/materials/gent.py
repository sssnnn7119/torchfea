from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from .base import MaterialDefinition, MaterialParameters, MaterialsBase


@dataclass
class GentParameters(MaterialParameters):
    mu: torch.Tensor
    Jm: torch.Tensor
    kappa: torch.Tensor


@dataclass
class GentDefinition(MaterialDefinition):
    parameters: GentParameters


class Gent(MaterialsBase):
    Definition = GentDefinition
    Parameters = GentParameters
    _fields = ("mu", "jm", "kappa")

    @property
    def mu(self) -> torch.Tensor:
        return call("Gent_get_mu", self._handle)

    @property
    def Jm(self) -> torch.Tensor:
        return call("Gent_get_jm", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("Gent_get_kappa", self._handle)
