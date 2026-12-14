from __future__ import annotations

from dataclasses import fields

import torch

from .._ffi import call
from ..component import (
    ComponentDefinition,
    ComponentParameters,
    _ParameterizedComponent,
)


class MaterialParameters(ComponentParameters):
    pass


class MaterialDefinition(ComponentDefinition):
    @classmethod
    def _read(cls, handle):
        from . import _materials
        from .arruda_boyce import ArrudaBoyce, ArrudaBoyceDefinition

        if cls is MaterialDefinition:
            name = call("MaterialDefinition_get_type", handle)
            return _materials[name].Definition._read(handle)
        name = cls.__name__.removesuffix("Definition")
        model = _materials[name]
        parameters = model.Parameters._from_native(
            call(name + "Definition_get_" + f, handle) for f in model._fields
        )
        if model is ArrudaBoyce:
            volume = call("ArrudaBoyceDefinition_get_abaqus_volume", handle)
            return ArrudaBoyceDefinition(parameters, abaqus_volume=bool(volume))
        return model.Definition(parameters)

    def _native(self):
        from . import _materials
        from .arruda_boyce import ArrudaBoyceDefinition

        model = _materials[type(self).__name__.removesuffix("Definition")]
        if not isinstance(self.parameters, model.Parameters):
            raise TypeError(f"Expected {model.Parameters.__name__}")
        params = self.parameters
        values = [getattr(params, f.name) for f in fields(params)]
        if isinstance(self, ArrudaBoyceDefinition):
            values.append(self.abaqus_volume)
        return call("create_" + type(self).__name__, *values)


class MaterialsBase(_ParameterizedComponent):
    def strain_energy_density_C3(self, F: torch.Tensor) -> torch.Tensor:
        """Return energy density [row,q] for gradients [row,q,3,3] in this material's region."""
        return call("MaterialsBase_strain_energy_density_C3", self._handle, F)

    def material_Constitutive_C3(
        self, F: torch.Tensor, tangent: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return first Piola stress and an optional tangent [row,q,3,3,3,3]."""
        return call("MaterialsBase_material_Constitutive_C3", self._handle, F, tangent)

    def get_parameters(self) -> MaterialParameters:
        values = call(type(self).__name__ + "_get_parameters", self._handle)
        return self.Parameters._from_native(
            (values,) if isinstance(values, torch.Tensor) else values
        )

    def set_parameters(self, parameters: MaterialParameters) -> None:
        self._validate(parameters)
        call(
            type(self).__name__ + "_set_parameters",
            self._handle,
            *(getattr(parameters, f.name) for f in fields(parameters)),
        )
