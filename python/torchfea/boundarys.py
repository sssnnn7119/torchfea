"""Prescribed zero displacements and rotations, using zero-based component indices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ._ffi import call, indices
from .component import (
    Component,
    ComponentDefinition,
    ComponentRuntime,
    EmptyParameters,
    _read_fields,
)


@dataclass
class BoundaryParameters(EmptyParameters):
    pass


class BoundaryDefinition(ComponentDefinition):
    @staticmethod
    def _read(handle):
        cls = _boundaries[call("BoundaryDefinition_get_type", handle)].Definition
        return _read_fields(cls, handle)

    def __post_init__(self):
        self.components = tuple(indices(self.components).tolist())


class BoundaryRuntime(ComponentRuntime):
    _family = "BoundaryRuntime"

    def get_output_dofs(self) -> torch.Tensor:
        return call("BoundaryRuntime_get_output_dofs", self._handle)


class BaseBoundary(Component):
    _lookup = "get_boundary"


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


_boundaries = {cls.__name__: cls for cls in (BoundaryCondition, BoundaryConditionRp)}
