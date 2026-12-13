from __future__ import annotations

from dataclasses import fields

from .._ffi import call
from ..component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    Device,
    Runtime,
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
        parameters = model.Parameters(
            *(call(name + "Definition_get_" + f, handle) for f in model._fields)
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


class MaterialsBaseRuntime(Runtime):
    pass


class MaterialsBase(Component):
    def get_parameters(self) -> MaterialParameters:
        return self.Parameters(
            *(
                call(type(self).__name__ + "_get_" + f, self._handle)
                for f in self._fields
            )
        )

    def set_parameters(self, parameters: MaterialParameters) -> None:
        self._validate(parameters)
        call(
            type(self).__name__ + "_set_parameters",
            self._handle,
            *(getattr(parameters, f.name) for f in fields(parameters)),
        )

    def get_runtime(self, device: Device = "cpu") -> MaterialsBaseRuntime:
        parent = self._parent.get_runtime(device)
        if self._name is None:
            return parent.get_material()
        return parent.get_material(self._name)
