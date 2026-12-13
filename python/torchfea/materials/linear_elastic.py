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
class LinearElasticParameters(MaterialParameters):
    E: torch.Tensor
    nu: torch.Tensor


@dataclass
class LinearElasticDefinition(MaterialDefinition):
    parameters: LinearElasticParameters


class LinearElasticRuntime(MaterialsBaseRuntime):
    @property
    def E(self) -> torch.Tensor:
        return call("LinearElasticRuntime_get_young", self._handle)

    @property
    def nu(self) -> torch.Tensor:
        return call("LinearElasticRuntime_get_poisson", self._handle)


class LinearElastic(MaterialsBase):
    Definition = LinearElasticDefinition
    Parameters = LinearElasticParameters
    Runtime = LinearElasticRuntime
    _fields = ("young", "poisson")
