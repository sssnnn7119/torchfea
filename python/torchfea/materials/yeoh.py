from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from .base import MaterialDefinition, MaterialParameters, MaterialsBase


@dataclass
class YeohParameters(MaterialParameters):
    c1: torch.Tensor
    c2: torch.Tensor
    c3: torch.Tensor
    kappa: torch.Tensor


@dataclass
class YeohDefinition(MaterialDefinition):
    parameters: YeohParameters


class Yeoh(MaterialsBase):
    Definition = YeohDefinition
    Parameters = YeohParameters
    _fields = ("c1", "c2", "c3", "kappa")

    @property
    def c1(self) -> torch.Tensor:
        return call("Yeoh_get_c1", self._handle)

    @property
    def c2(self) -> torch.Tensor:
        return call("Yeoh_get_c2", self._handle)

    @property
    def c3(self) -> torch.Tensor:
        return call("Yeoh_get_c3", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("Yeoh_get_kappa", self._handle)
