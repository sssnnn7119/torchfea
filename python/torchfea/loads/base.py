from __future__ import annotations

from dataclasses import fields
from inspect import get_annotations

import torch

from .._ffi import call
from ..component import (
    ComponentDefinition,
    ComponentParameters,
    EnergyProvider,
    _AssemblyMember,
    _create,
    _read_fields,
)


class LoadParameters(ComponentParameters):
    def _native(self):
        # The native constructor packs tensors into independent storage.
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and not (
                isinstance(value, torch.Tensor) and value.is_floating_point()
            ):
                return _create(self.clone())
        return _create(self)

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
        return cls._from_native(values)


class LoadDefinition(ComponentDefinition):
    @staticmethod
    def _read(handle):
        from . import _loads

        cls = _loads[call("LoadDefinition_get_type", handle)].Definition
        return _read_fields(cls, handle)

    def _native(self):
        return _create(self)


class BaseLoad(_AssemblyMember, EnergyProvider):
    _energy_type = "BaseLoad"

    __slots__ = ()
    _slice_query = "Assembly_get_load_rgc_slice"

    def has_parameters(self) -> bool:
        """Report whether an active work condition supplies this load's parameters."""
        return bool(call("BaseLoad_has_parameters", self._handle))

    def get_parameter_values(self) -> torch.Tensor:
        """Flattened active load values in Jacobian column order."""
        return call("BaseLoad_get_parameter_values", self._handle)
