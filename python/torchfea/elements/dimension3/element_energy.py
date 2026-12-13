from __future__ import annotations

import torch

from ..._ffi import call
from ...component import Component, ComponentDefinition, ComponentParameters, Runtime


class ElementEnergyParameters(ComponentParameters):
    pass


class ElementEnergyDefinition(ComponentDefinition):
    pass


class ElementEnergyRuntime(Runtime):
    def get_potential_energy(self, u: torch.Tensor) -> torch.Tensor:
        """Integrated contribution for local displacements [E,A,3]."""
        return call("ElementEnergyRuntime_get_potential_energy", self._handle, u)

    def get_force_and_tangent(
        self, u: torch.Tensor, tangent: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Local force [E,A,3] and optional tangent [E,A,A,3,3]."""
        return call(
            "ElementEnergyRuntime_get_force_and_tangent", self._handle, u, tangent
        )


class ElementEnergy(Component):
    _lookup = "get_energy"


_energies: dict[str, type[ElementEnergy]] = {}
