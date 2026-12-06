from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch

from torchfea import _capi

from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Pressure(ContinuousLoad):
    """
    Integrate pressure over an oriented surface of a placed instance.

    Attributes:
        instance_name: Name of the placed part in the assembly.
        surface_set: Name of the oriented surface set in the instance.
        pressure: Pressure applied in the oriented face-normal direction.
        _parameters: Parameters consumed by the native kernel in declaration order.
        _load_index: Index of the instance field on which the load acts.
        surface_element: Oriented integration cells belonging to the loaded surface.
    """

    @property
    def instance_name(self) -> str:
        """Return the native instance_name value.

        Returns:
            Name of the placed part in the assembly.
        """
        return _capi.pressure_get_instance_name(self._definition_fields)

    @instance_name.setter
    def instance_name(self, value: str) -> None:
        """Update the native instance_name value.

        Args:
            value: Name of the placed part in the assembly.
        """
        _capi.pressure_set_instance_name(self._definition_fields, value)

    @property
    def surface_set(self) -> str:
        """Return the native surface_set value.

        Returns:
            Name of the oriented surface set in the instance.
        """
        return _capi.pressure_get_surface_set(self._definition_fields)

    @surface_set.setter
    def surface_set(self, value: str) -> None:
        """Update the native surface_set value.

        Args:
            value: Name of the oriented surface set in the instance.
        """
        _capi.pressure_set_surface_set(self._definition_fields, value)

    @property
    def _load_index(self) -> int:
        """Return the native load_index value.

        Returns:
            Index of the instance field on which the load acts.
        """
        return _capi.pressure_get_load_index(self._definition_fields)

    @_load_index.setter
    def _load_index(self, value: int) -> None:
        """Update the native load_index value.

        Args:
            value: Index of the instance field on which the load acts.
        """
        _capi.pressure_set_load_index(self._definition_fields, value)

    _uses_native_response: ClassVar[bool] = True

    def __init__(
        self, instance_name: str, surface_set: str, pressure: float | torch.Tensor
    ) -> None:
        """
        initialize the pressure load on Oriented integration cells belonging to the loaded surface.

        Args:
            instance_name: Name of the placed part in the assembly.
            surface_set: Name of the oriented surface set in the instance.
            pressure: Pressure applied in the oriented face-normal direction.
        """
        _capi.pressure_init(
            self._definition_fields, instance_name, surface_set, pressure
        )

    @property
    def pressure(self) -> torch.Tensor:
        """
        Get the pressure value.

        Returns:
            Scalar pressure tensor on the CPU.
        """
        return _capi.pressure_get_pressure(self._definition_fields)

    @pressure.setter
    def pressure(self, value: float | torch.Tensor) -> None:
        """
        Set the pressure value.

        Args:
            value: Pressure applied in the oriented face-normal direction.
        """
        _capi.pressure_set_pressure(self._definition_fields, value)

    def initialize(self, assembly: Assembly) -> None:
        """
        Binds the pressure face tables and their instance coordinate offset.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        _capi.initialize_load_definition(self._definition_fields, assembly._definition)
        self.surface_element = assembly.get_instance(
            self.instance_name
        ).surfaces.get_elements(self.surface_set)
