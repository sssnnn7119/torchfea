from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call, indices
from ..component import (
    ComponentDefinition,
    EmptyParameters,
    _AssemblyComponent,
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


class BaseBoundary(_AssemblyComponent):
    _slice_query = "Assembly_get_boundary_rgc_slice"

    def get_output_dofs(self) -> torch.Tensor:
        """Return the prescribed RGC indices from the initialized assembly."""
        return call(
            "Assembly_get_boundary_output_dofs", self._parent._handle, self._name
        )
