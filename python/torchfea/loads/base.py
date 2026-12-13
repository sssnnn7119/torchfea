from __future__ import annotations

from dataclasses import fields
from inspect import get_annotations

import torch

from .._ffi import call
from ..component import (
    Component,
    ComponentDefinition,
    ComponentParameters,
    EnergyProvider,
    _create,
    _read_fields,
)


class LoadParameters(ComponentParameters):
    def _native(self):
        return _create(self.clone())

    @staticmethod
    def _read(handle):
        from . import _loads

        name = call("LoadParameters_get_type", handle)
        cls = _loads[name].Parameters
        values = []
        for field in fields(cls):
            owner = next(
                base for base in cls.__mro__ if field.name in get_annotations(base)
            )
            values.append(call(owner.__name__ + "_get_" + field.name, handle))
        return cls(*values)


class LoadDefinition(ComponentDefinition):
    @staticmethod
    def _read(handle):
        from . import _loads

        cls = _loads[call("LoadDefinition_get_type", handle)].Definition
        return _read_fields(cls, handle)

    def _native(self):
        return _create(self)


class BaseLoadRuntime(EnergyProvider):
    _family = "BaseLoadRuntime"

    def get_parameter_values(self) -> torch.Tensor:
        """Flattened active load values in Jacobian column order."""
        return call("BaseLoadRuntime_get_parameter_values", self._handle)


class BaseLoad(Component):
    _lookup = "get_load"

    def get_parameters(self) -> LoadParameters | None:
        """Return explicit working parameters. Active step values live on the runtime."""
        handle = call("BaseLoad_get_parameters", self._handle)
        return LoadParameters._read(handle) if handle is not None else None

    def set_parameters(self, parameters: LoadParameters) -> None:
        self._validate(parameters)
        call("BaseLoad_set_parameters", self._handle, parameters._native())
