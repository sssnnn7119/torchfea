from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from ..obj_base import BaseObj

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class BaseConstraint(BaseObj):
    """Constraints base class"""

    def __init__(self) -> None:
        """Initialize the Constraints_Base class."""
        super().__init__()

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)

    def get_input_dofs(self) -> NDArray[np.int64]:
        """
        Return a flat array of global RGC DoFs read; repeats are allowed.

        Returns:
            Flat array of global RGC DoFs read; repeats are allowed.
        """
        return np.empty(0, dtype=np.int64)

    def get_output_dofs(self) -> NDArray[np.int64]:
        """
        Return a flat array of reconstructed global RGC DoFs; repeats are allowed.

        Returns:
            Flat array of reconstructed global RGC DoFs; repeats are allowed.
        """
        return np.empty(0, dtype=np.int64)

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
        Apply the constraint to the assembled residual and optional tangent.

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
            Modify R K.
        """
        R: torch.Tensor = torch.sparse_coo_tensor(
            indices=[[]],
            values=[],
            size=[self._assembly._RGC_list_indexStart[-1]],
            check_invariants=True,
        )
        if if_onlyforce:
            return R
        return R, torch.zeros([2, 0], dtype=torch.int64), torch.zeros([0])

    def modify_mass_matrix(
        self,
        mass_indices: torch.Tensor,
        mass_values: torch.Tensor,
        RGC: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the mass entries contributed by the constrained motion.

        Args:
            mass_indices: Row and column indices of the sparse mass entries.
            mass_values: Mass values corresponding to the sparse indices.
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Mass entries contributed by the constrained motion.
        """
        return torch.zeros([2, 0], dtype=torch.int64), torch.zeros([0])
