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


class Boundary_Condition(BaseBoundary):
    """
    Boundary condition (Dirichlet) for instances: fix selected DoFs on a set of nodes.

    Attributes:
        set_nodes_name: Name of the participating nodal set.
        instance_name: Name of the placed part in the assembly.
        indexDoF: Component indices for the constrained degrees of freedom.
        _constraint_index: Coordinate block to which the constraint applies.
        index_nodes: Local node indices affected by the condition.
    """

    @property
    def instance_name(self) -> str:
        """Return the native instance_name value.

        Returns:
            Name of the placed part in the assembly.
        """
        return _native.boundary_condition_get_instance_name(self._definition_fields)

    @instance_name.setter
    def instance_name(self, value: str) -> None:
        """Update the native instance_name value.

        Args:
            value: Name of the placed part in the assembly.
        """
        _native.boundary_condition_set_instance_name(self._definition_fields, value)

    @property
    def indexDoF(self) -> _IndexList | tuple[int, ...]:
        """Return the native indexDoF value.

        Returns:
            Component indices for the constrained degrees of freedom.
        """
        value = _native.boundary_condition_get_index_do_f(self._definition_fields)
        if isinstance(value, list):
            return _IndexList(
                self._definition_fields,
                _native.boundary_condition_get_index_do_f,
                _native.boundary_condition_set_index_do_f,
            )
        return value

    @indexDoF.setter
    def indexDoF(self, value: _IndexList | tuple[int, ...] | list[int]) -> None:
        """Update the native indexDoF value.

        Args:
            value: Component indices for the constrained degrees of freedom.
        """
        _native.boundary_condition_set_index_do_f(
            self._definition_fields,
            list(value) if isinstance(value, _IndexList) else value,
        )

    @property
    def set_nodes_name(self) -> str:
        """Return the native set_nodes_name value.

        Returns:
            Name of the participating nodal set.
        """
        return _native.boundary_condition_get_set_nodes_name(self._definition_fields)

    @set_nodes_name.setter
    def set_nodes_name(self, value: str) -> None:
        """Update the native set_nodes_name value.

        Args:
            value: Name of the participating nodal set.
        """
        _native.boundary_condition_set_set_nodes_name(self._definition_fields, value)

    @property
    def _constraint_index(self) -> int:
        """Return the native constraint_index value.

        Returns:
            Coordinate block to which the constraint applies.
        """
        return _native.boundary_condition_get_constraint_index(self._definition_fields)

    @_constraint_index.setter
    def _constraint_index(self, value: int) -> None:
        """Update the native constraint_index value.

        Args:
            value: Coordinate block to which the constraint applies.
        """
        _native.boundary_condition_set_constraint_index(self._definition_fields, value)

    @property
    def index_nodes(self) -> np.ndarray | None:
        """Return the native index_nodes value.

        Returns:
            Local node indices affected by the condition.
        """
        value = _native.boundary_condition_get_index_nodes(self._definition_fields)
        return value.numpy() if value is not None else None

    @index_nodes.setter
    def index_nodes(self, value: np.ndarray | None) -> None:
        """Update the native index_nodes value.

        Args:
            value: Local node indices affected by the condition.
        """
        _native.boundary_condition_set_index_nodes(
            self._definition_fields,
            torch.as_tensor(value, device="cpu") if value is not None else None,
        )

    def __init__(
        self,
        instance_name: str,
        set_nodes_name: str,
        indexDoF: list[int] | None = None,
    ) -> None:
        """
        Initialize Boundary Condition with the supplied configuration.

        Args:
            instance_name: Name of the placed part in the assembly.
            set_nodes_name: Name of the participating nodal set.
            indexDoF: Component indices for the constrained degrees of freedom.
        """
        _native.boundary_condition_init(
            self._definition_fields, instance_name, set_nodes_name, indexDoF
        )

    def __eq__(self, other: object) -> bool:
        """
        Compares the persistent boundary definition, including archived copies.

        Args:
            other: Object to compare with this instance.

        Returns:
            Whether the requested condition holds.
        """
        return (
            isinstance(other, type(self))
            and self.instance_name == other.instance_name
            and self.set_nodes_name == other.set_nodes_name
            and tuple(self.indexDoF) == tuple(other.indexDoF)
        )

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
        Apply the boundary condition to the displacement vector

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        return _modify_coordinates(self._definition_fields, RGC)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index by deactivating constrained DoFs

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return _modify_masks(self._definition_fields, RGC_remain_index)
