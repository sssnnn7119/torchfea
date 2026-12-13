from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from ..elements import (
    ElementEnergy,
    ElementEnergyDefinition,
    ElementEnergyParameters,
    ElementEnergyRuntime,
)
from ..elements.dimension3.element_energy import _energies


@dataclass
class FSkewPenaltyParameters(ElementEnergyParameters):
    """Nonnegative coefficients in full block order, scalar, [E,1] or [E,Q]."""

    penalty_factor: torch.Tensor


@dataclass
class FSkewPenaltyDefinition(ElementEnergyDefinition):
    parameters: FSkewPenaltyParameters

    def _native(self):
        if not isinstance(self.parameters, FSkewPenaltyParameters):
            raise TypeError("Expected FSkewPenaltyParameters")
        return call("create_FSkewPenaltyDefinition", self.parameters.penalty_factor)

    @staticmethod
    def _read(handle):
        factor = call("FSkewPenaltyDefinition_get_penalty_factor", handle)
        return FSkewPenaltyDefinition(FSkewPenaltyParameters(factor))


class FSkewPenaltyRuntime(ElementEnergyRuntime):
    def get_penalty_factor(self) -> torch.Tensor:
        """Coefficients [element, integration point] before quadrature weighting."""
        return call("FSkewPenaltyRuntime_get_penalty_factor", self._handle)

    @property
    def penalty_factor(self) -> torch.Tensor:
        return self.get_penalty_factor()


class FSkewPenalty(ElementEnergy):
    Definition = FSkewPenaltyDefinition
    Parameters = FSkewPenaltyParameters
    Runtime = FSkewPenaltyRuntime

    def get_parameters(self) -> FSkewPenaltyParameters:
        return self.Parameters(call("FSkewPenalty_get_penalty_factor", self._handle))

    def set_parameters(self, parameters: FSkewPenaltyParameters) -> None:
        self._validate(parameters)
        call("FSkewPenalty_set_parameters", self._handle, parameters.penalty_factor)


_energies["FSkewPenalty"] = FSkewPenalty
