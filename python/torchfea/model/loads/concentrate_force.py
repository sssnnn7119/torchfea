from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from torchfea import _capi, _records

from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Concentrate_Force(ContinuousLoad):
    """
    Apply a concentrated force to the translational degrees of freedom of a reference point.

    Attributes:
        rp_name: Assembly name of the reference point.
        rp_index: Index of the associated reference point.
        force: Applied force components along the global axes.
        _parameters: Parameters consumed by the native kernel in declaration order.
        _indices_force: Degree-of-freedom indices for scattering local force
            entries.
    """

    @property
    def rp_name(self) -> str:
        """Return the native rp_name value.

        Returns:
            Assembly name of the reference point.
        """
        return _capi.concentrate_force_get_rp_name(self._definition_fields)

    @rp_name.setter
    def rp_name(self, value: str) -> None:
        """Update the native rp_name value.

        Args:
            value: Assembly name of the reference point.
        """
        _capi.concentrate_force_set_rp_name(self._definition_fields, value)

    @property
    def rp_index(self) -> int:
        """Return the native rp_index value.

        Returns:
            Index of the associated reference point.
        """
        return _capi.concentrate_force_get_rp_index(self._definition_fields)

    @rp_index.setter
    def rp_index(self, value: int) -> None:
        """Update the native rp_index value.

        Args:
            value: Index of the associated reference point.
        """
        _capi.concentrate_force_set_rp_index(self._definition_fields, value)

    _uses_native_response: ClassVar[bool] = True

    def __init__(self, rp_name: str, force: list[float]) -> None:
        """
        Initialize Concentrate Force with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            force: Applied force components along the global axes.
        """
        _capi.concentrate_force_init(self._definition_fields, rp_name, force)

    @property
    def force(self) -> torch.Tensor:
        """
        Return applied force components along the global axes.

        Returns:
            Force.
        """
        return _capi.concentrate_force_get_force(self._definition_fields)

    @force.setter
    def force(self, value: list[float] | torch.Tensor) -> None:
        """
        Set applied force components along the global axes.

        Args:
            value: Applied force components along the global axes.
        """
        _capi.concentrate_force_set_force(self._definition_fields, value)

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        _capi.initialize_load_definition(self._definition_fields, assembly._definition)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return _records.modify_masks(self._definition_fields, RGC_remain_index)
