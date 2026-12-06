from __future__ import annotations

import torch

from torchfea import _native

from .basesurface import BaseSurface
from .quadrilateral import Q4, Q8
from .triangle import T3, T6


def initialize_surfaces(surface_elems: torch.Tensor) -> BaseSurface:
    """
    Initialize surface elements based on their type.

    Args:
        surface_elems (torch.Tensor): Tensor containing surface element data.

    Returns:
        BaseSurface: initialized surface elements.
    """
    if not isinstance(surface_elems, torch.Tensor):
        raise TypeError("surface_elems must be a torch.Tensor.")

    elem_type: int = surface_elems.shape[1]
    if elem_type == 3:  # T3
        surfaces: T3 | T6 | Q4 | Q8 = T3(surface_elems)
    elif elem_type == 6:  # T6
        surfaces = T6(surface_elems)
    elif elem_type == 4:  # Q4
        surfaces = Q4(surface_elems)
    elif elem_type == 8:  # Q8
        surfaces = Q8(surface_elems)
    else:
        raise ValueError(f"Unsupported surface element type: {elem_type}.")

    return surfaces


def merge_surfaces(surfaces: list[T3 | T6 | Q4 | Q8]) -> list[T3 | T6 | Q4 | Q8]:
    """
    Merge a list of surface elements into a single list.

    Args:
        surfaces (list[T3 | T6 | Q4 | Q8]): List of surface elements to merge.

    Returns:
        tuple: A tuple containing merged surface elements of types T3, T6, Q4, and Q8.
            - T3: Merged T3 surface elements.
            - T6: Merged T6 surface elements.
            - Q4: Merged Q4 surface elements.
            - Q8: Merged Q8 surface elements.
    """
    if len(surfaces) <= 1:
        return surfaces

    return [
        initialize_surfaces(rows)
        for rows in _native.merge_surface_cells(
            [surface._elems for surface in surfaces]
        )
    ]
