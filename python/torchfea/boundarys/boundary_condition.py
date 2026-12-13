from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .._ffi import call, indices
from .base import BaseBoundary, BoundaryDefinition, BoundaryParameters, BoundaryRuntime


class BoundaryConditionParameters(BoundaryParameters):
    pass


@dataclass
class BoundaryConditionDefinition(BoundaryDefinition):
    instance_name: str
    node_set_name: str
    components: Sequence[int] = (0, 1, 2)

    def _native(self):
        data = indices(self.components)
        return call(
            "create_BoundaryConditionDefinition",
            self.instance_name,
            self.node_set_name,
            data,
            data.numel(),
        )


class BoundaryConditionRuntime(BoundaryRuntime):
    pass


class BoundaryCondition(BaseBoundary):
    Definition = BoundaryConditionDefinition
    Parameters = BoundaryConditionParameters
    Runtime = BoundaryConditionRuntime
