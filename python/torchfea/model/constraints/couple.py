from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
from numpy.typing import NDArray

from ...utils import Rotation
from .base import BaseConstraint

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly
    from torchfea.model.part import Instance


class Couple(BaseConstraint):
    """
    Constrain a node set to follow the rigid motion of a reference point.

    Attributes:
        _serialized_attributes: Attributes included in the serialized definition.
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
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

    _serialized_attributes: ClassVar[list[str]] = [
        "instance_name",
        "set_nodes_name",
        "rp_name",
    ]
    _serialized_attributes_exclude: ClassVar[list[str]] = ["_node_lookup"]

    def __init__(self, instance_name: str, set_nodes_name: str, rp_name: str) -> None:
        """
        Initialize Couple with the supplied configuration.

        Args:
            instance_name: Name of the placed part in the assembly.
            set_nodes_name: Name of the participating nodal set.
            rp_name: Assembly name of the reference point.
        """
        super().__init__()
        self.instance_name: str = instance_name
        self.set_nodes_name: str = set_nodes_name
        self.rp_name: str = rp_name
        self._node_lookup: torch.Tensor | None = None

        self._ref_location: torch.Tensor

        self._couple_index: int
        self._rp_index: int
        self._instance_RGC_index: int
        self._indexNodes: np.ndarray

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        self._node_lookup = None
        self._indexNodes = np.sort(
            self._assembly.get_instance(self.instance_name).set_nodes[
                self.set_nodes_name
            ]
        )
        self._rp_index = self._assembly.get_reference_point(self.rp_name)._RGC_index
        self._couple_index = self._assembly.get_instance(self.instance_name)._RGC_index

        instance: Instance = self._assembly.get_instance(self.instance_name)
        self._instance_RGC_index = instance._RGC_index

        index_global: torch.Tensor = instance.nodes[self._indexNodes]
        self._ref_location = (
            index_global - self._assembly.get_reference_point(self.rp_name).node
        )

    def get_input_dofs(self) -> NDArray[np.int64]:
        """
        The six reference-point coordinates drive this rigid coupling.

        Returns:
            Get input dofs.
        """
        start: int = self._assembly._RGC_list_indexStart[self._rp_index]
        return np.arange(start, start + 6, dtype=np.int64)

    def get_output_dofs(self) -> NDArray[np.int64]:
        """
        Identify only the coupled nodes for dependency/ownership checks.

        Returns:
            Get output dofs.
        """
        start: int = self._assembly._RGC_list_indexStart[self._instance_RGC_index]
        return (
            start + self._indexNodes[:, None] * 3 + np.arange(3, dtype=np.int64)
        ).reshape(-1)

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply the couple constraint to the displacement vector

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        RGC[self._couple_index] = RGC[self._couple_index].clone()
        RGC[self._couple_index][self._indexNodes] = (
            RGC[self._rp_index][:3]
            + Rotation.from_rotvec(RGC[self._rp_index][3:]).apply(self._ref_location)
            - self._ref_location
        )

        return RGC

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
        RGC_remain_index[self._couple_index][self._indexNodes] = False
        RGC_remain_index[self._rp_index][:] = True
        return RGC_remain_index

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
        if not if_onlyforce and (K_indices is None or K_values is None):
            raise ValueError(
                "K_indices and K_values must be provided when if_onlyforce is False"
            )

        starts: list[int] = self._assembly._RGC_list_indexStart
        node_start: int = int(starts[self._instance_RGC_index])
        rp_start: int = int(starts[self._rp_index])
        nodes: torch.Tensor = torch.as_tensor(
            self._indexNodes, device=R0.device, dtype=torch.int64
        )
        first: torch.Tensor
        second: torch.Tensor
        first, second = self._calculate_Ydotz(RGC)
        node_count: int = (int(starts[self._instance_RGC_index + 1]) - node_start) // 3
        result: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
            torch.ops.torchfea.reduce_couple(
                nodes,
                first,
                second,
                R0,
                node_start,
                rp_start,
                node_count,
                None if if_onlyforce else K_indices,
                None if if_onlyforce else K_values,
            )
        )
        return result[0] if if_onlyforce else result

    def _calculate_Ydotz(
        self, RGC: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        First and second derivatives of rotated reference offsets.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Calculate Ydotz.
        """
        z: torch.Tensor = RGC[self._rp_index][3:]
        first: torch.Tensor
        second: torch.Tensor
        _, first, second = Rotation.matrix_derivatives(z)
        offsets: torch.Tensor = self._ref_location.to(z)
        return (
            torch.einsum("abi,nb->nai", first, offsets).contiguous(),
            torch.einsum("abij,nb->naij", second, offsets),
        )
