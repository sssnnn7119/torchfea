"""Integration point material multipliers and independent solid stabilization."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ._ffi import call
from .component import Device
from .elements import (
    ElementEnergy,
    ElementEnergyDefinition,
    ElementEnergyParameters,
    ElementEnergyRuntime,
    _energies,
)
from .materials import (
    MaterialDefinition,
    MaterialParameters,
    MaterialsBase,
    MaterialsBaseRuntime,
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
            MaterialDefinition._read(child), WeightedMaterialParameters(ratio)
        )


class WeightedMaterialRuntime(MaterialsBaseRuntime):
    def get_material_ratio(self) -> torch.Tensor:
        """Effective multipliers [selected element, integration point]."""
        return call("WeightedMaterialRuntime_get_material_ratio", self._handle)

    @property
    def material_ratio(self) -> torch.Tensor:
        return self.get_material_ratio()

    def get_material(self) -> MaterialsBaseRuntime:
        child = self._definition.material
        model = _materials[type(child).__name__.removesuffix("Definition")]
        return model.Runtime(
            call("WeightedMaterialRuntime_get_material", self._handle),
            child,
            self.device,
        )


class WeightedMaterial(MaterialsBase):
    Definition = WeightedMaterialDefinition
    Parameters = WeightedMaterialParameters
    Runtime = WeightedMaterialRuntime
    _fields = ("material_ratio",)

    def get_material(self) -> MaterialsBase:
        """Return the editable constitutive law inside this multiplier."""
        child = self._definition.material
        model = _materials[type(child).__name__.removesuffix("Definition")]
        return model(
            call("WeightedMaterial_get_material", self._handle), child, self, None
        )

    def get_volume_fraction(
        self, density: torch.Tensor, device: Device = "cpu"
    ) -> torch.Tensor:
        """Integrate physical density over the material's active region."""
        return call(
            "WeightedMaterial_get_volume_fraction", self._handle, density, device
        )


@dataclass
class FSkewPenaltyParameters(ElementEnergyParameters):
    """Nonnegative coefficients in full block order, scalar, [E,1] or [E,Q]."""

    penalty_factor: torch.Tensor


@dataclass
class FSkewPenaltyDefinition(ElementEnergyDefinition):
    parameters: FSkewPenaltyParameters

    def _native(self):
        if not isinstance(self.parameters, FSkewPenaltyParameters):
            raise TypeError("Expected FSkewPenaltyParameters")
        return call("create_FSkewPenaltyDefinition", self.parameters.penalty_factor)

    @staticmethod
    def _read(handle):
        factor = call("FSkewPenaltyDefinition_get_penalty_factor", handle)
        return FSkewPenaltyDefinition(FSkewPenaltyParameters(factor))


class FSkewPenaltyRuntime(ElementEnergyRuntime):
    def get_penalty_factor(self) -> torch.Tensor:
        """Coefficients [element, integration point] before quadrature weighting."""
        return call("FSkewPenaltyRuntime_get_penalty_factor", self._handle)

    @property
    def penalty_factor(self) -> torch.Tensor:
        return self.get_penalty_factor()


class FSkewPenalty(ElementEnergy):
    Definition = FSkewPenaltyDefinition
    Parameters = FSkewPenaltyParameters
    Runtime = FSkewPenaltyRuntime

    def get_parameters(self) -> FSkewPenaltyParameters:
        return self.Parameters(call("FSkewPenalty_get_penalty_factor", self._handle))

    def set_parameters(self, parameters: FSkewPenaltyParameters) -> None:
        self._validate(parameters)
        call("FSkewPenalty_set_parameters", self._handle, parameters.penalty_factor)


_materials["WeightedMaterial"] = WeightedMaterial
_energies["FSkewPenalty"] = FSkewPenalty
