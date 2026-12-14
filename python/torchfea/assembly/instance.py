from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .._ffi import call
from .._ffi import indices as node_indices
from ..component import (
    ComponentDefinition,
    ComponentParameters,
    EnergyProvider,
    _AssemblyComponent,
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
            InstanceParameters._from_native(
                (
                    call("InstanceDefinition_get_translation", h),
                    call("InstanceDefinition_get_rotation", h),
                )
            ),
        )


class Instance(_AssemblyComponent, EnergyProvider):
    _energy_type = "Instance"

    Definition = InstanceDefinition
    Parameters = InstanceParameters

    def get_parameters(self) -> InstanceParameters:
        return InstanceParameters._from_native(
            (
                call("Instance_get_translation", self._handle),
                call("Instance_get_rotation", self._handle),
            )
        )

    def set_parameters(self, parameters: InstanceParameters) -> None:
        self._validate(parameters)
        call(
            "Instance_set_parameters",
            self._handle,
            parameters.translation,
            parameters.rotation,
        )

    def get_element_rgc_indices(self, name: str) -> torch.Tensor:
        """Return assembly RGC indices in element connectivity order."""
        return call("Instance_get_element_rgc_indices", self._handle, name)

    def get_element_gc_indices(self, name: str) -> torch.Tensor:
        """Return direct GC indices, with -1 for eliminated coordinates."""
        return call("Instance_get_element_gc_indices", self._handle, name)

    def get_nodes(
        self, indices: Sequence[int] | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return placed nodes, optionally selecting part-local rows in the given order."""
        if indices is None:
            return call("Instance_get_nodes", self._handle)
        return call("Instance_get_selected_nodes", self._handle, node_indices(indices))

    def get_node_rgc_indices(
        self, indices: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Expand each part-local node index into three flat assembly RGC indices."""
        return call(
            "Instance_get_node_rgc_indices", self._handle, node_indices(indices)
        )

    def get_local_displacement(self, rgc: torch.Tensor) -> torch.Tensor:
        """Rotate the instance block of the full assembly RGC into flat part-local displacements."""
        return call("Instance_get_local_displacement", self._handle, rgc)

    @property
    def nodes(self) -> torch.Tensor:
        return self.get_nodes()

    def get_part(self) -> Part:
        return self._parent.get_part(self._definition.part_name)

    def get_translation(self) -> torch.Tensor:
        return call("Instance_get_translation", self._handle)

    def get_rotation_matrix(self) -> torch.Tensor:
        return call("Instance_get_rotation_matrix", self._handle)
