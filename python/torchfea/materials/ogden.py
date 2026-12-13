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
class OgdenParameters(MaterialParameters):
    mu: torch.Tensor
    alpha: torch.Tensor
    kappa: torch.Tensor


@dataclass
class OgdenDefinition(MaterialDefinition):
    parameters: OgdenParameters


class OgdenRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("OgdenRuntime_get_mu", self._handle)

    @property
    def alpha(self) -> torch.Tensor:
        return call("OgdenRuntime_get_alpha", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("OgdenRuntime_get_kappa", self._handle)


class Ogden(MaterialsBase):
    Definition = OgdenDefinition
    Parameters = OgdenParameters
    Runtime = OgdenRuntime
    _fields = ("mu", "alpha", "kappa")
