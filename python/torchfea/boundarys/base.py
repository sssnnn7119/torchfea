from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call, indices
from ..component import (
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
        from . import _boundaries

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
