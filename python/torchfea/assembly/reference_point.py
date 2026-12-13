from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from ..component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    ComponentRuntime,
)


@dataclass
class ReferencePointParameters(ComponentParameters):
    node: torch.Tensor


@dataclass
class ReferencePointDefinition(ComponentDefinition):
    parameters: ReferencePointParameters

    def _native(self):
        return call("create_ReferencePointDefinition", self.parameters.node)

    @classmethod
    def _read(cls, h):
        return cls(
            ReferencePointParameters(call("ReferencePointDefinition_get_node", h))
        )


class ReferencePointRuntime(ComponentRuntime):
    _family = "ReferencePointRuntime"

    def get_node(self) -> torch.Tensor:
        return call("ReferencePointRuntime_get_node", self._handle)


class ReferencePoint(Component):
    Definition = ReferencePointDefinition
    Parameters = ReferencePointParameters
    Runtime = ReferencePointRuntime
    _lookup = "get_reference_point"

    def get_parameters(self) -> ReferencePointParameters:
        return ReferencePointParameters(call("ReferencePoint_get_node", self._handle))

    def set_parameters(self, parameters: ReferencePointParameters) -> None:
        self._validate(parameters)
        call("ReferencePoint_set_parameters", self._handle, parameters.node)
