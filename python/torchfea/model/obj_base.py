from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
import torch

from torchfea import _capi
from torchfea.interfaces import _IndexList

from ..interfaces import Serializable

if TYPE_CHECKING:
    from .assembly import Assembly


class BaseObj(Serializable):
    """
    Share coordinate indexing and serialization across assembly objects.

    """

    @property
    def enabled(self) -> bool | None:
        """Return the native enabled value.

        Returns:
            Enabled.
        """
        return _capi.base_obj_get_enabled(self._definition_fields)

    @enabled.setter
    def enabled(self, value: bool | None) -> None:
        """Update the native enabled value.

        Args:
            value: Enabled.
        """
        _capi.base_obj_set_enabled(self._definition_fields, value)

    @property
    def _index_start(self) -> int | None:
        """Return the native index_start value.

        Returns:
            Index start.
        """
        return _capi.base_obj_get_index_start(self._definition_fields)

    @_index_start.setter
    def _index_start(self, value: int | None) -> None:
        """Update the native index_start value.

        Args:
            value: Index start.
        """
        _capi.base_obj_set_index_start(self._definition_fields, value)

    @property
    def _RGC_requirements(self) -> int | _IndexList | tuple[int, ...]:
        """Return the native RGC_requirements value.

        Returns:
            RGC requirements.
        """
        value = _capi.base_obj_get_rgc_requirements(self._definition_fields)
        if isinstance(value, list):
            return _IndexList(
                self._definition_fields,
                _capi.base_obj_get_rgc_requirements,
                _capi.base_obj_set_rgc_requirements,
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
        _capi.base_obj_set_rgc_requirements(
            self._definition_fields,
            list(value) if isinstance(value, _IndexList) else value,
        )

    @property
    def _RGC_index(self) -> int | None:
        """Return the native RGC_index value.

        Returns:
            RGC index.
        """
        return _capi.base_obj_get_rgc_index(self._definition_fields)

    @_RGC_index.setter
    def _RGC_index(self, value: int | None) -> None:
        """Update the native RGC_index value.

        Args:
            value: RGC index.
        """
        _capi.base_obj_set_rgc_index(self._definition_fields, value)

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

    def __init__(self) -> None:
        """Initialize Base Obj with the supplied configuration."""
        _capi.base_obj_init(self._definition_fields)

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
