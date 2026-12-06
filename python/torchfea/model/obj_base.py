from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
import torch

from torchfea import _native
from torchfea.model._registry import _IndexList

from .._binding import NativeBinding

if TYPE_CHECKING:
    from .assembly import Assembly


class BaseObj(NativeBinding):
    """Share the enabled flag and native definition across assembly objects."""

    __slots__ = ()

    @property
    def enabled(self) -> bool | None:
        """Return the native enabled value.

        Returns:
            Enabled.
        """
        return _native.base_obj_get_enabled(self._definition_fields)

    @enabled.setter
    def enabled(self, value: bool | None) -> None:
        """Update the native enabled value.

        Args:
            value: Enabled.
        """
        _native.base_obj_set_enabled(self._definition_fields, value)

    def __init__(self) -> None:
        """Initialize Base Obj with the supplied configuration."""
        _native.base_obj_init(self._definition_fields)


class _CoordinateObject(BaseObj, archive=False):
    """Bind objects with Python coordinate operations to their assembly."""

    @property
    def _index_start(self) -> int | None:
        """Return the native index_start value.

        Returns:
            Index start.
        """
        return _native.base_obj_get_index_start(self._definition_fields)

    @_index_start.setter
    def _index_start(self, value: int | None) -> None:
        """Update the native index_start value.

        Args:
            value: Index start.
        """
        _native.base_obj_set_index_start(self._definition_fields, value)

    @property
    def _RGC_requirements(self) -> int | _IndexList | tuple[int, ...]:
        """Return the native RGC_requirements value.

        Returns:
            RGC requirements.
        """
        value = _native.base_obj_get_rgc_requirements(self._definition_fields)
        if isinstance(value, list):
            return _IndexList(
                self._definition_fields,
                _native.base_obj_get_rgc_requirements,
                _native.base_obj_set_rgc_requirements,
            )
        return value

    @_RGC_requirements.setter
    def _RGC_requirements(
        self, value: int | _IndexList | tuple[int, ...] | list[int]
    ) -> None:
        """Update the native RGC_requirements value.

        Args:
            value: RGC requirements.
        """
        _native.base_obj_set_rgc_requirements(
            self._definition_fields,
            list(value) if isinstance(value, _IndexList) else value,
        )

    @property
    def _RGC_index(self) -> int | None:
        """Return the native RGC_index value.

        Returns:
            RGC index.
        """
        return _native.base_obj_get_rgc_index(self._definition_fields)

    @_RGC_index.setter
    def _RGC_index(self, value: int | None) -> None:
        """Update the native RGC_index value.

        Args:
            value: RGC index.
        """
        _native.base_obj_set_rgc_index(self._definition_fields, value)

    __slots__ = ("_assembly",)
    _assembly: Assembly | None

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        """Allocate the wrapper before binding it to an assembly.

        Args:
            *args: Positional arguments consumed by the concrete constructor.
            **kwargs: Keyword arguments consumed by the concrete constructor.

        Returns:
            Wrapper with an empty assembly backlink.
        """
        obj = super().__new__(cls)
        obj._assembly = None
        return obj

    def __copy__(self) -> Self:
        """Copy the native fields and retain the assembly used by coordinate callbacks."""
        result = super().__copy__()
        result._assembly = self._assembly
        return result

    def _attribute_names(self) -> list[str]:
        """Include the assembly backlink for compatibility with archived coordinate objects."""
        return [*super()._attribute_names(), "_assembly"]

    def set_RGC_index(self, index: int) -> None:
        """
        Set the redundant-coordinate block index.

        Args:
            index: Zero-based position in the requested collection.
        """
        self._RGC_index = index

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Update the reduced-coordinate mask for this object.

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return RGC_remain_index

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply the kinematic conditions to the redundant coordinate fields.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        return RGC

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        self._assembly = assembly
        self._index_start = assembly._RGC_list_indexStart[self._RGC_index]

    def initialize_dynamic(self) -> None:
        """Prepare transient fields for time integration."""

    def reinitialize(self, RGC: list[torch.Tensor]) -> None:
        """
        Refresh cached data for the supplied coordinate fields.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
        """


def _modify_coordinates(
    fields: _native.DefinitionFields, coordinates: list[torch.Tensor], /
) -> list[torch.Tensor]:
    """Apply a native coordinate projection.

    Args:
        fields: Fields owned by the model or archive.
        coordinates: Per-instance coordinate fields.

    Returns:
        The updated per-instance coordinates.
    """
    index, field = _native.condition_coordinate(fields, coordinates)
    coordinates[index] = field
    return coordinates


def _modify_masks(
    fields: _native.DefinitionFields, masks: list[np.ndarray], /
) -> list[np.ndarray]:
    """Apply native DOF masks.

    Args:
        fields: Fields owned by the model or archive.
        masks: Mutable per-instance degree-of-freedom masks.

    Returns:
        The updated per-instance masks.
    """
    _native.condition_masks(
        fields,
        [m if isinstance(m, torch.Tensor) else torch.from_numpy(m) for m in masks],
    )
    return masks
