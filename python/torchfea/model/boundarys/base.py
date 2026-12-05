from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from ..obj_base import BaseObj

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class BaseBoundary(BaseObj):
    """Define how boundary conditions restrict the independent coordinates."""

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "index_nodes",
        "_constraint_index",
    ]
    """
	Boundary base class. Provides the same surface API as constraints where relevant,
	but typically only modifies RGC and required DoFs (Dirichlet conditions).
	"""

    def __init__(self) -> None:
        """Initialize Base Boundary with the supplied configuration."""
        super().__init__()

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Modify the RGC_remain_index to deactivate constrained DoFs.

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return RGC_remain_index

    def modify_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Apply boundary conditions directly to the RGC values (Dirichlet), if needed.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Redundant coordinate fields after applying the constraint.
        """
        return RGC

    # Boundary objects provide the same solver hooks as constraints.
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
        if if_onlyforce:
            return torch.zeros(self._assembly._RGC_list_indexStart[-1])
        return (
            torch.zeros(self._assembly._RGC_list_indexStart[-1]),
            torch.zeros([2, 0], dtype=torch.int64),
            torch.zeros([0]),
        )
