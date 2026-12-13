from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .._ffi import call
from ..component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    EnergyProvider,
)
from ..part import Part


@dataclass
class InstanceParameters(ComponentParameters):
    translation: torch.Tensor | None = None
    rotation: torch.Tensor | None = None


@dataclass
class InstanceDefinition(ComponentDefinition):
    part_name: str
    parameters: InstanceParameters = field(default_factory=InstanceParameters)

    def _native(self):
        return call(
            "create_InstanceDefinition",
            self.part_name,
            self.parameters.translation,
            self.parameters.rotation,
        )

    @classmethod
    def _read(cls, h):
        return cls(
            call("InstanceDefinition_get_part_name", h),
            InstanceParameters(
                call("InstanceDefinition_get_translation", h),
                call("InstanceDefinition_get_rotation", h),
            ),
        )


class InstanceRuntime(EnergyProvider):
    _family = "InstanceRuntime"

    def get_nodes(self) -> torch.Tensor:
        return call("InstanceRuntime_get_nodes", self._handle)

    @property
    def nodes(self) -> torch.Tensor:
        return self.get_nodes()

    def get_translation(self) -> torch.Tensor:
        return call("InstanceRuntime_get_translation", self._handle)

    def get_rotation_matrix(self) -> torch.Tensor:
        return call("InstanceRuntime_get_rotation_matrix", self._handle)


class Instance(Component):
    Definition = InstanceDefinition
    Parameters = InstanceParameters
    Runtime = InstanceRuntime
    _lookup = "get_instance"

    def get_parameters(self) -> InstanceParameters:
        return InstanceParameters(
            call("Instance_get_translation", self._handle),
            call("Instance_get_rotation", self._handle),
        )

    def set_parameters(self, parameters: InstanceParameters) -> None:
        self._validate(parameters)
        call(
            "Instance_set_parameters",
            self._handle,
            parameters.translation,
            parameters.rotation,
        )

    def get_part(self) -> Part:
        return self._parent.get_part(self._definition.part_name)
