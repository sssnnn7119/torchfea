from __future__ import annotations

from dataclasses import dataclass

import torch

from .._ffi import call
from ..materials import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    _materials,
)


@dataclass
class WeightedMaterialParameters(MaterialParameters):
    """Final constitutive multiplier in full block order, scalar, [E,1] or [E,Q]."""

    material_ratio: torch.Tensor


@dataclass
class WeightedMaterialDefinition(MaterialDefinition):
    material: MaterialDefinition
    parameters: WeightedMaterialParameters

    def _native(self):
        if not isinstance(self.material, MaterialDefinition):
            raise TypeError("Expected a MaterialDefinition")
        if not isinstance(self.parameters, WeightedMaterialParameters):
            raise TypeError("Expected WeightedMaterialParameters")
        return call(
            "create_WeightedMaterialDefinition",
            self.material._native(),
            self.parameters.material_ratio,
        )

    @staticmethod
    def _read(handle):
        child = call("WeightedMaterialDefinition_get_material", handle)
        ratio = call("WeightedMaterialDefinition_get_material_ratio", handle)
        return WeightedMaterialDefinition(
            MaterialDefinition._read(child),
            WeightedMaterialParameters._from_native((ratio,)),
        )


class WeightedMaterial(MaterialsBase):
    Definition = WeightedMaterialDefinition
    Parameters = WeightedMaterialParameters

    def get_material(self) -> MaterialsBase:
        """Return the editable constitutive law inside this multiplier."""
        child = self._definition.material
        model = _materials[type(child).__name__.removesuffix("Definition")]
        return model(
            call("WeightedMaterial_get_material", self._handle), child, self, None
        )

    def get_volume_fraction(self, density: torch.Tensor) -> torch.Tensor:
        """Integrate physical density over the material's active region."""
        return call("WeightedMaterial_get_volume_fraction", self._handle, density)

    def get_material_ratio(self) -> torch.Tensor:
        """Effective multipliers [selected element, integration point]."""
        return call("WeightedMaterial_get_material_ratio", self._handle)

    @property
    def material_ratio(self) -> torch.Tensor:
        return self.get_material_ratio()


_materials["WeightedMaterial"] = WeightedMaterial
