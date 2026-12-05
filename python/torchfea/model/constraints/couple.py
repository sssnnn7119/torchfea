import numpy as np
import torch
from numpy.typing import NDArray

from ...utils import Rotation
from .base import BaseConstraint


class Couple(BaseConstraint):
    _serialized_attributes = ["instance_name", "set_nodes_name", "rp_name"]
    _serialized_attributes_exclude = ["_node_lookup"]

    def __init__(self, instance_name: str, set_nodes_name: str, rp_name: str) -> None:
        super().__init__()
        self.instance_name = instance_name
        self.set_nodes_name = set_nodes_name
        self.rp_name = rp_name
        self._node_lookup: torch.Tensor | None = None

        self._ref_location: torch.Tensor

        self._couple_index: int
        self._rp_index: int
        self._instance_RGC_index: int
        self._indexNodes: np.ndarray

    def initialize(self, assembly):
        super().initialize(assembly)
        self._node_lookup = None
        self._indexNodes = np.sort(
            self._assembly.get_instance(self.instance_name).set_nodes[
                self.set_nodes_name
            ]
        )
        self._rp_index = self._assembly.get_reference_point(self.rp_name)._RGC_index
        self._couple_index = self._assembly.get_instance(self.instance_name)._RGC_index

        instance = self._assembly.get_instance(self.instance_name)
        self._instance_RGC_index = instance._RGC_index

        index_global = instance.nodes[self._indexNodes]
        self._ref_location = (
            index_global - self._assembly.get_reference_point(self.rp_name).node
        )

    def get_input_dofs(self) -> NDArray[np.int64]:
        """The six reference-point coordinates drive this rigid coupling."""
        start = self._assembly._RGC_list_indexStart[self._rp_index]
        return np.arange(start, start + 6, dtype=np.int64)

    def get_output_dofs(self) -> NDArray[np.int64]:
        """Identify only the coupled nodes for dependency/ownership checks."""
        start = self._assembly._RGC_list_indexStart[self._instance_RGC_index]
        return (
            start + self._indexNodes[:, None] * 3 + np.arange(3, dtype=np.int64)
        ).reshape(-1)

    def modify_RGC(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Apply the couple constraint to the displacement vector
        """
        RGC[self._couple_index] = RGC[self._couple_index].clone()
        RGC[self._couple_index][self._indexNodes] = (
            RGC[self._rp_index][:3]
            + Rotation.from_rotvec(RGC[self._rp_index][3:]).apply(self._ref_location)
            - self._ref_location
        )

        return RGC

    def modify_mass_matrix(self, mass_indices, mass_values, RGC: list[torch.Tensor]):
        v = RGC[self._rp_index][:3]
        z = RGC[self._rp_index][3:]

        y = v + Rotation.from_rotvec(z).apply(self._ref_location) - self._ref_location

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index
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
        *args,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return additive residual and COO tangent contributions for elimination.

        With nodal Jacobian J and nodal Hessian H, the RP block is
        J.T @ K_nodes @ J + sum(R_nodes * H). Only cross terms with DOFs
        outside this node set survive elimination and need to be emitted.
        Index/value tensors remain ordinary dense tensors, preserving the
        graph through RGC, R0 and K_values without sparse tensor operations.
        """
        if not if_onlyforce and (K_indices is None or K_values is None):
            raise ValueError(
                "K_indices and K_values must be provided when if_onlyforce is False"
            )

        starts = self._assembly._RGC_list_indexStart
        node_start = int(starts[self._instance_RGC_index])
        rp_start = int(starts[self._rp_index])
        nodes = torch.as_tensor(self._indexNodes, device=R0.device, dtype=torch.int64)
        first, second = self._calculate_Ydotz(RGC)
        node_count = (int(starts[self._instance_RGC_index + 1]) - node_start) // 3
        result = torch.ops.torchfea.reduce_couple(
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
        return result[0] if if_onlyforce else result

    def _calculate_Ydotz(
        self, RGC: list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """First and second derivatives of rotated reference offsets."""
        z = RGC[self._rp_index][3:]
        _, first, second = Rotation.matrix_derivatives(z)
        offsets = self._ref_location.to(z)
        return (
            torch.einsum("abi,nb->nai", first, offsets).contiguous(),
            torch.einsum("abij,nb->naij", second, offsets),
        )
