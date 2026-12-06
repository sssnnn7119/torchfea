from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from torchfea import _native
from torchfea.model._registry import _IndexList
from torchfea.model.obj_base import _modify_coordinates, _modify_masks

from .base import BaseBoundary

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Boundary_Condition_RP(BaseBoundary):
    """
    Boundary condition for reference points (6 DoFs: UX, UY, UZ, RX, RY, RZ).

    Attributes:
        rp_name: Assembly name of the reference point.
        indexDoF: Component indices for the constrained degrees of freedom.
        _constraint_index: Coordinate block to which the constraint applies.
    """

    @property
    def rp_name(self) -> str:
        """Return the native rp_name value.

        Returns:
            Assembly name of the reference point.
        """
        return _native.boundary_condition_rp_get_rp_name(self._definition_fields)

    @rp_name.setter
    def rp_name(self, value: str) -> None:
        """Update the native rp_name value.

        Args:
            value: Assembly name of the reference point.
        """
        _native.boundary_condition_rp_set_rp_name(self._definition_fields, value)

    @property
    def indexDoF(self) -> _IndexList | tuple[int, ...]:
        """Return the native indexDoF value.

        Returns:
            Component indices for the constrained degrees of freedom.
        """
        value = _native.boundary_condition_rp_get_index_do_f(self._definition_fields)
        if isinstance(value, list):
            return _IndexList(
                self._definition_fields,
                _native.boundary_condition_rp_get_index_do_f,
                _native.boundary_condition_rp_set_index_do_f,
            )
        return value

    @indexDoF.setter
    def indexDoF(self, value: _IndexList | tuple[int, ...] | list[int]) -> None:
        """Update the native indexDoF value.

        Args:
            value: Component indices for the constrained degrees of freedom.
        """
        _native.boundary_condition_rp_set_index_do_f(
            self._definition_fields,
            list(value) if isinstance(value, _IndexList) else value,
        )

    @property
    def _constraint_index(self) -> int:
        """Return the native constraint_index value.

        Returns:
            Coordinate block to which the constraint applies.
        """
        return _native.boundary_condition_rp_get_constraint_index(
            self._definition_fields
        )

    @_constraint_index.setter
    def _constraint_index(self, value: int) -> None:
        """Update the native constraint_index value.

        Args:
            value: Coordinate block to which the constraint applies.
        """
        _native.boundary_condition_rp_set_constraint_index(
            self._definition_fields, value
        )

    def __init__(
        self,
        rp_name: str,
        indexDoF: list[int] | None = None,
    ) -> None:
        """
        Initialize Boundary Condition RP with the supplied configuration.

        Args:
            rp_name: Assembly name of the reference point.
            indexDoF: Component indices for the constrained degrees of freedom.
        """
        _native.boundary_condition_rp_init(self._definition_fields, rp_name, indexDoF)

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        _native.initialize_condition(self._definition_fields, assembly._definition)

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply the kinematic conditions to the redundant coordinate fields.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        return _modify_coordinates(self._definition_fields, RGC)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Update the masks identifying independent degrees of freedom.

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return _modify_masks(self._definition_fields, RGC_remain_index)
