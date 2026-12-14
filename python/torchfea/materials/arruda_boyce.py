from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from .base import MaterialDefinition, MaterialParameters, MaterialsBase


@dataclass
class ArrudaBoyceParameters(MaterialParameters):
    mu: torch.Tensor
    N: torch.Tensor
    kappa: torch.Tensor


@dataclass
class ArrudaBoyceDefinition(MaterialDefinition):
    parameters: ArrudaBoyceParameters
    abaqus_volume: bool = False


class ArrudaBoyce(MaterialsBase):
    Definition = ArrudaBoyceDefinition
    Parameters = ArrudaBoyceParameters
    _fields = ("mu", "n", "kappa")

    @property
    def mu(self) -> torch.Tensor:
        return call("ArrudaBoyce_get_mu", self._handle)

    @property
    def N(self) -> torch.Tensor:
        return call("ArrudaBoyce_get_n", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("ArrudaBoyce_get_kappa", self._handle)
