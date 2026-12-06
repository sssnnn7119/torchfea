from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from torchfea import _native
from torchfea.model.obj_base import _modify_coordinates, _modify_masks

from .base import BaseConstraint

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class Couple(BaseConstraint):
    """
    Constrain a node set to follow the rigid motion of a reference point.

    Attributes:
        instance_name: Name of the placed part in the assembly.
        set_nodes_name: Name of the participating nodal set.
        rp_name: Assembly name of the reference point.
        _node_lookup: Map from source node labels to local rows.
        _ref_location: Reference offset from the coupling point to the selected
            nodes.
        _couple_index: Index of the coordinate block of the coupled instance.
        _rp_index: Coordinate block of the associated reference point.
        _instance_RGC_index: Position of the instance in the redundant coordinate fields.
        _indexNodes: Local node indices participating in the coupling.
    """

    @property
    def rp_name(self) -> str:
        """Return the native rp_name value.

        Returns:
            Assembly name of the reference point.
        """
        return _native.couple_get_rp_name(self._definition_fields)

    @rp_name.setter
    def rp_name(self, value: str) -> None:
        """Update the native rp_name value.

        Args:
            value: Assembly name of the reference point.
        """
        _native.couple_set_rp_name(self._definition_fields, value)

    @property
    def instance_name(self) -> str:
        """Return the native instance_name value.

        Returns:
            Name of the placed part in the assembly.
        """
        return _native.couple_get_instance_name(self._definition_fields)

    @instance_name.setter
    def instance_name(self, value: str) -> None:
        """Update the native instance_name value.

        Args:
            value: Name of the placed part in the assembly.
        """
        _native.couple_set_instance_name(self._definition_fields, value)

    @property
    def set_nodes_name(self) -> str:
        """Return the native set_nodes_name value.

        Returns:
            Name of the participating nodal set.
        """
        return _native.couple_get_set_nodes_name(self._definition_fields)

    @set_nodes_name.setter
    def set_nodes_name(self, value: str) -> None:
        """Update the native set_nodes_name value.

        Args:
            value: Name of the participating nodal set.
        """
        _native.couple_set_set_nodes_name(self._definition_fields, value)

    @property
    def _couple_index(self) -> int:
        """Return the native couple_index value.

        Returns:
            Index of the coordinate block of the coupled instance.
        """
        return _native.couple_get_couple_index(self._definition_fields)

    @_couple_index.setter
    def _couple_index(self, value: int) -> None:
        """Update the native couple_index value.

        Args:
            value: Index of the coordinate block of the coupled instance.
        """
        _native.couple_set_couple_index(self._definition_fields, value)

    @property
    def _rp_index(self) -> int:
        """Return the native rp_index value.

        Returns:
            Coordinate block of the associated reference point.
        """
        return _native.couple_get_rp_index(self._definition_fields)

    @_rp_index.setter
    def _rp_index(self, value: int) -> None:
        """Update the native rp_index value.

        Args:
            value: Coordinate block of the associated reference point.
        """
        _native.couple_set_rp_index(self._definition_fields, value)

    @property
    def _indexNodes(self) -> np.ndarray | None:
        """Return the native indexNodes value.

        Returns:
            Local node indices participating in the coupling.
        """
        value = _native.couple_get_index_nodes(self._definition_fields)
        return value.numpy() if value is not None else None

    @_indexNodes.setter
    def _indexNodes(self, value: np.ndarray | None) -> None:
        """Update the native indexNodes value.

        Args:
            value: Local node indices participating in the coupling.
        """
        _native.couple_set_index_nodes(
            self._definition_fields,
            torch.as_tensor(value, device="cpu") if value is not None else None,
        )

    @property
    def _instance_RGC_index(self) -> int:
        """Return the native instance_RGC_index value.

        Returns:
            Position of the instance in the redundant coordinate fields.
        """
        return _native.couple_get_instance_rgc_index(self._definition_fields)

    @_instance_RGC_index.setter
    def _instance_RGC_index(self, value: int) -> None:
        """Update the native instance_RGC_index value.

        Args:
            value: Position of the instance in the redundant coordinate fields.
        """
        _native.couple_set_instance_rgc_index(self._definition_fields, value)

    @property
    def _node_lookup(self) -> torch.Tensor | None:
        """Return the native node_lookup value.

        Returns:
            Map from source node labels to local rows.
        """
        return _native.couple_get_node_lookup(self._definition_fields)

    @_node_lookup.setter
    def _node_lookup(self, value: torch.Tensor | None) -> None:
        """Update the native node_lookup value.

        Args:
            value: Map from source node labels to local rows.
        """
        _native.couple_set_node_lookup(self._definition_fields, value)

    @property
    def _ref_location(self) -> torch.Tensor:
        """Return the native ref_location value.

        Returns:
            Reference offset from the coupling point to the selected.
        """
        return _native.couple_get_ref_location(self._definition_fields)

    @_ref_location.setter
    def _ref_location(self, value: torch.Tensor) -> None:
        """Update the native ref_location value.

        Args:
            value: Reference offset from the coupling point to the selected.
        """
        _native.couple_set_ref_location(self._definition_fields, value)

    def __init__(self, instance_name: str, set_nodes_name: str, rp_name: str) -> None:
        """
        Initialize Couple with the supplied configuration.

        Args:
            instance_name: Name of the placed part in the assembly.
            set_nodes_name: Name of the participating nodal set.
            rp_name: Assembly name of the reference point.
        """
        _native.couple_init(
            self._definition_fields, instance_name, set_nodes_name, rp_name
        )

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        _native.initialize_condition(self._definition_fields, assembly._definition)

    def get_input_dofs(self) -> NDArray[np.int64]:
        """
        The six reference-point coordinates drive this rigid coupling.

        Returns:
            Get input dofs.
        """
        return _native.couple_dofs(
            self._definition_fields, self._assembly._RGC_list_indexStart, True
        ).numpy()

    def get_output_dofs(self) -> NDArray[np.int64]:
        """
        Identify only the coupled nodes for dependency/ownership checks.

        Returns:
            Get output dofs.
        """
        return _native.couple_dofs(
            self._definition_fields, self._assembly._RGC_list_indexStart, False
        ).numpy()

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply the couple constraint to the displacement vector

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        return _modify_coordinates(self._definition_fields, RGC)

    def modify_mass_matrix(
        self,
        mass_indices: torch.Tensor,
        mass_values: torch.Tensor,
        RGC: list[torch.Tensor],
    ) -> None:
        """
        Return None because coupled mass reduction is unsupported.

        Args:
            mass_indices: Row and column indices of the sparse mass entries.
            mass_values: Mass values corresponding to the sparse indices.
            RGC: Per-object redundant coordinate fields before reduction.
        """
        return

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return _modify_masks(self._definition_fields, RGC_remain_index)

    def modify_R_K(
        self,
        RGC: list[torch.Tensor],
        R0: torch.Tensor,
        K_indices: torch.Tensor | None = None,
        K_values: torch.Tensor | None = None,
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return additive residual and COO tangent contributions for elimination.

        With nodal Jacobian J and nodal Hessian H, the RP block is
        J.T @ K_nodes @ J + sum(R_nodes * H). Only cross terms with DOFs
        outside this node set survive elimination and need to be emitted.
        Index/value tensors remain ordinary dense tensors, preserving the
        graph through RGC, R0 and K_values without sparse tensor operations.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            R0: Residual before applying the constraint correction.
            K_indices: COO row and column indices of the tangent matrix.
            K_values: Tangent entries corresponding to the COO indices.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Additive residual and COO tangent contributions for elimination.
        """
        return _native.couple_response(
            self._definition_fields,
            self._assembly._RGC_list_indexStart,
            RGC,
            R0,
            K_indices,
            K_values,
            if_onlyforce,
        )
