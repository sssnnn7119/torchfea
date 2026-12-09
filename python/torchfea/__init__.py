"""Pure ctypes TorchFEA facade over the public C API, retaining live PyTorch Tensor graphs."""

import os
from pathlib import Path

import torch

from ._classes import *
from ._library import (
    ContactOptions,
    Dtype,
    Error,
    Registry,
    Runtime,
    StaticOptions,
    load_library,
)
from ._signatures import HANDLE_META as _HANDLE_META

__all__ = list(_HANDLE_META) + [
    "ContactOptions",
    "Dtype",
    "Error",
    "Registry",
    "Runtime",
    "StaticOptions",
    "from_inp",
    "load_model",
    "load_library",
    "set_default_dtype",
    "set_num_threads",
]


def set_default_dtype(p_dtype=torch.float64):
    """Set the shared default dtype before creating models or tensors.

    Args:
        p_dtype: torch.float64, torch.float32, or the corresponding Dtype enum.
    """
    if p_dtype == torch.float64:
        p_dtype = Dtype.float64
    elif p_dtype == torch.float32:
        p_dtype = Dtype.float32
    Runtime.set_default_dtype(p_dtype)
    torch.set_default_dtype(
        torch.float64 if p_dtype == Dtype.float64 else torch.float32
    )


def set_num_threads(p_thread_count):
    """Set the shared LibTorch CPU intra-operation thread count.

    Args:
        p_thread_count: Positive number of threads.
    """
    Runtime.set_num_threads(p_thread_count)


def from_inp(p_deck, p_create_instances=True):
    """Import a parsed INP deck through the public C API.

    Args:
        p_deck: FeaInp object containing the numeric solid model.
        p_create_instances: Create one identity-transform instance for each part.

    Returns:
        FEAController owning the imported model.
    """
    return p_deck.to_controller(p_create_instances)


def load_model(p_path):
    """Load a model and rebuild its native links and coordinate layout.

    Args:
        p_path: Model NPZ path.

    Returns:
        Initialized FEAController.
    """
    return FEAController.load_model(os.fspath(p_path))
