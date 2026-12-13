from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .._ffi import call, indices
from .base import BaseBoundary, BoundaryDefinition, BoundaryParameters, BoundaryRuntime


class BoundaryConditionRpParameters(BoundaryParameters):
    pass


@dataclass
class BoundaryConditionRpDefinition(BoundaryDefinition):
    rp_name: str
    components: Sequence[int] = (0, 1, 2, 3, 4, 5)

    def _native(self):
        data = indices(self.components)
        return call(
            "create_BoundaryConditionRpDefinition", self.rp_name, data, data.numel()
        )


class BoundaryConditionRpRuntime(BoundaryRuntime):
    pass


class BoundaryConditionRp(BaseBoundary):
    Definition = BoundaryConditionRpDefinition
    Parameters = BoundaryConditionRpParameters
    Runtime = BoundaryConditionRpRuntime
