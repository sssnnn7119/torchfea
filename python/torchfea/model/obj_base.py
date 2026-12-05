from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ..interfaces import Serializable

if TYPE_CHECKING:
    from .assembly import Assembly


class BaseObj(Serializable):
    """
    Share coordinate indexing and serialization across assembly objects.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
    """

    _serialized_attributes_exclude: list[str] = [
        "_assembly",
        "_RGC_index",
        "_index_start",
    ]

    def __init__(self) -> None:
        """Initialize Base Obj with the supplied configuration."""
        super().__init__()
        self._RGC_requirements: int | list[int] = [0]
        """Number of redundant generalized coordinates required by this object."""
        self._RGC_index: int = None
        """Index of this object's redundant generalized coordinates."""
        self._index_start: int = None
        """Start index of this object's redundant generalized coordinates."""
        self._assembly: Assembly = None
        """Assembly containing this object."""
        self.enabled: bool = True
        """Whether this object participates in analysis."""

    @property
    def serialized_attributes(self) -> list[str]:
        """
        Return persistent object attributes.

        Returns:
            Persistent object attributes.
        """
        serialized_attrs: list[str] = super().serialized_attributes
        serialized_attrs = [attr for attr in serialized_attrs if attr != "_assembly"]
        serialized_attrs.append("_RGC_requirements")
        return serialized_attrs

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
        pass

    def reinitialize(self, RGC: list[torch.Tensor]) -> None:
        """
        Refresh cached data for the supplied coordinate fields.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
        """
        pass
