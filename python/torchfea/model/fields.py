"""Tensor bindings for native assembly operations."""

from enum import IntEnum

import torch


class Field(IntEnum):
    DISPLACEMENT = 0
    FORCE = 1


def evaluate_field(field, model, gc, nodes, loads):
    """Evaluates a LibTorch field on the caller's tensors and returns its graph."""
    with model.tensor_assembly() as snapshot:
        return torch.ops.torchfea.assembly_field(
            snapshot, field == Field.FORCE, gc, nodes, loads
        )
