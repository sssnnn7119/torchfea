from __future__ import annotations

import torch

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
        return torch.cat([self._elems[:, [0, 1, 2]], self._elems[:, [0, 2, 3]]], dim=0)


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
        return self._elems[:, [0, 4, 1, 5, 2, 6, 3, 7]]

    @property
    def trimesh(self) -> torch.Tensor:
        """
        Get the triangular mesh representation of the surface.

        This property returns the element connectivity for Q8 surface elements.

        Returns:
            Triangular mesh representation of the surface.
        """
        return torch.cat(
            [
                self._elems[:, [0, 4, 7]],
                self._elems[:, [1, 5, 4]],
                self._elems[:, [2, 6, 5]],
                self._elems[:, [3, 7, 6]],
                self._elems[:, [7, 4, 5]],
                self._elems[:, [7, 5, 6]],
            ],
            dim=0,
        )
