from __future__ import annotations

import torch

from torchfea import _native

from .basesurface import BaseSurface


class Q4(BaseSurface):
    """Q4 isoparametric surface."""

    @property
    def trimesh(self) -> torch.Tensor:
        """
        Get the triangular mesh representation of the surface.

        This property returns the element connectivity for Q4 surface elements.

        Returns:
            Triangular mesh representation of the surface.
        """
        return _native.display_faces(self._elems, False)


class Q8(BaseSurface):
    """Q8 isoparametric surface."""

    @property
    def surf_elems_circ(self) -> torch.Tensor:
        """
        Get the circular elements of the surface.

        This property returns the element connectivity for Q8 surface elements.

        Returns:
            Circular elements of the surface.
        """
        return _native.display_faces(self._elems, True)

    @property
    def trimesh(self) -> torch.Tensor:
        """
        Get the triangular mesh representation of the surface.

        This property returns the element connectivity for Q8 surface elements.

        Returns:
            Triangular mesh representation of the surface.
        """
        return _native.display_faces(self._elems, False)
