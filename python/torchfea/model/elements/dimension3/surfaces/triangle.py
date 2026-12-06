from __future__ import annotations

import torch

from torchfea import _native

from .basesurface import BaseSurface


class T3(BaseSurface):
    """T3 isoparametric surface."""


class T6(BaseSurface):
    """T6 isoparametric surface."""

    @property
    def surf_elems_circ(self) -> torch.Tensor:
        """
        Get the circular elements of the surface.

        This property returns the element connectivity for T6 surface elements.

        Returns:
            Circular elements of the surface.
        """
        return _native.display_faces(self._elems, True)

    @property
    def trimesh(self) -> torch.Tensor:
        """
        Get the triangular mesh representation of the T6 surface.
        This property returns the triangular elements derived from the T6 elements.

        Returns:
            torch.Tensor: The triangular mesh elements. size: [num_tri_elems, 3]
        """
        return _native.display_faces(self._elems, False)
