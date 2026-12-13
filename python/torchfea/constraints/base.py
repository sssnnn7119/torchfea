from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from ..component import (
    Component,
    ComponentDefinition,
    ComponentRuntime,
    EmptyParameters,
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


class BaseConstraintRuntime(ComponentRuntime):
    _family = "BaseConstraintRuntime"

    def get_input_dofs(self) -> torch.Tensor:
        return call("BaseConstraintRuntime_get_input_dofs", self._handle)

    def get_output_dofs(self) -> torch.Tensor:
        return call("BaseConstraintRuntime_get_output_dofs", self._handle)


class BaseConstraint(Component):
    _lookup = "get_constraint"
