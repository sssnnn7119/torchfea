"""Tensor bindings for native assembly operations."""

from __future__ import annotations

from enum import IntEnum

import torch

from torchfea import _native


class Field(IntEnum):
    """
    Identify a native assembly field to evaluate.

    Attributes:
        DISPLACEMENT: Cartesian nodal displacement field.
        FORCE: Force residual in the reduced coordinate basis.
    """

    DISPLACEMENT = 0
    FORCE = 1


def evaluate_field(
    field: Field,
    model: _native.ModelHandle,
    gc: torch.Tensor,
    nodes: torch.Tensor,
    loads: torch.Tensor,
) -> torch.Tensor:
    """
    Evaluates a LibTorch field on the caller's tensors and returns its graph.

    Args:
        field: Native output field to evaluate.
        model: Handle to the native model definition.
        gc: Independent generalized coordinates in assembly order.
        nodes: Nodal coordinates in connectivity order.
        loads: Applied load parameters in assembly order.

    Returns:
        LibTorch field on the caller's tensors and returns its graph.
    """
    with model.tensor_assembly() as snapshot:
        return _native.assembly_field(snapshot, field == Field.FORCE, gc, nodes, loads)
