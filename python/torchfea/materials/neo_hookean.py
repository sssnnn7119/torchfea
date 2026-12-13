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
class NeoHookeanParameters(MaterialParameters):
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class NeoHookeanDefinition(MaterialDefinition):
    parameters: NeoHookeanParameters


class NeoHookeanRuntime(MaterialsBaseRuntime):
    @property
    def mu(self) -> torch.Tensor:
        return call("NeoHookeanRuntime_get_mu", self._handle)

    @property
    def kappa(self) -> torch.Tensor:
        return call("NeoHookeanRuntime_get_kappa", self._handle)


class NeoHookean(MaterialsBase):
    Definition = NeoHookeanDefinition
    Parameters = NeoHookeanParameters
    Runtime = NeoHookeanRuntime
    _fields = ("mu", "kappa")
