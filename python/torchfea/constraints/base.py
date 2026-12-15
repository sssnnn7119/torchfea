from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from ..component import (
    ComponentDefinition,
    EmptyParameters,
    _AssemblyComponent,
    _create,
    _read_fields,
)


@dataclass
class ConstraintParameters(EmptyParameters):
    pass


class ConstraintDefinition(ComponentDefinition):
    def _native(self):
        return _create(self)

    @staticmethod
    def _read(handle):
        from .couple import CoupleDefinition

        return _read_fields(CoupleDefinition, handle)


class BaseConstraint(_AssemblyComponent):
    _slice_query = "Assembly_get_constraint_rgc_slice"

    def get_input_dofs(self) -> torch.Tensor:
        """Return the driving RGC indices from the initialized assembly."""
        return call(
            "Assembly_get_constraint_input_dofs", self._parent._handle, self._name
        )

    def get_output_dofs(self) -> torch.Tensor:
        """Return the dependent RGC indices from the initialized assembly."""
        return call(
            "Assembly_get_constraint_output_dofs", self._parent._handle, self._name
        )
