from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from ..component import ComponentDefinition, ComponentParameters, _AssemblyComponent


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
            ReferencePointParameters._from_native(
                (call("ReferencePointDefinition_get_node", h),)
            )
        )


class ReferencePoint(_AssemblyComponent):
    Definition = ReferencePointDefinition
    Parameters = ReferencePointParameters

    def get_parameters(self) -> ReferencePointParameters:
        return ReferencePointParameters._from_native((self.get_node(),))

    def set_parameters(self, parameters: ReferencePointParameters) -> None:
        self._validate(parameters)
        call("ReferencePoint_set_parameters", self._handle, parameters.node)

    def get_node(self) -> torch.Tensor:
        return call("ReferencePoint_get_node", self._handle)

    def get_translation_indices(self) -> torch.Tensor:
        """Return the three assembly RGC indices for this point's XYZ translation."""
        return call("ReferencePoint_get_translation_indices", self._handle)
