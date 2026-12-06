from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from torchfea import _capi, _records

from .base import ContinuousLoad

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Moment(ContinuousLoad):
    """
    Apply a moment to the rotational degrees of freedom of a reference point.

    Attributes:
        rp_name: Assembly name of the reference point.
        rp_index: Index of the associated reference point.
        moment: Applied moment components about the global axes.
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
        return _capi.moment_get_rp_name(self._definition_fields)

    @rp_name.setter
    def rp_name(self, value: str) -> None:
        """Update the native rp_name value.

        Args:
            value: Assembly name of the reference point.
        """
        _capi.moment_set_rp_name(self._definition_fields, value)

    @property
    def rp_index(self) -> int:
        """Return the native rp_index value.

        Returns:
            Index of the associated reference point.
        """
        return _capi.moment_get_rp_index(self._definition_fields)

    @rp_index.setter
    def rp_index(self, value: int) -> None:
        """Update the native rp_index value.

        Args:
            value: Index of the associated reference point.
        """
        _capi.moment_set_rp_index(self._definition_fields, value)

    _uses_native_response: ClassVar[bool] = True

    def __init__(self, rp_name: str, moment: list[float]) -> None:
        """
        Initialize Moment with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            moment: Applied moment components about the global axes.
        """
        _capi.moment_init(self._definition_fields, rp_name, moment)

    @property
    def moment(self) -> torch.Tensor:
        """
        Return applied moment components about the global axes.

        Returns:
            Moment.
        """
        return _capi.moment_get_moment(self._definition_fields)

    @moment.setter
    def moment(self, value: list[float] | torch.Tensor) -> None:
        """
        Set applied moment components about the global axes.

        Args:
            value: Applied moment components about the global axes.
        """
        _capi.moment_set_moment(self._definition_fields, value)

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
