"""Differentiable finite element analysis with the native TorchFEA kernel."""

import logging as __logging  # noqa: F401 - compatibility with the original pressure example

import torch as _torch

from . import solver
from ._logging import disable_logging, enable_logging
from .controller import FEAController, load_model, retrieve_source_code
from .converters import inp_to_controller as from_inp
from .inp import FEA_INP
from .interfaces import Serializable
from .model import (
    Assembly,
    Instance,
    Part,
    ReferencePoint,
    WorkCondition,
    boundarys,
    constraints,
    elements,
    loads,
    materials,
    surfaces,
)

_torch.set_default_dtype(_torch.float64)

__all__: list[str] = [
    "FEA_INP",
    "Assembly",
    "FEAController",
    "Instance",
    "Part",
    "ReferencePoint",
    "Serializable",
    "WorkCondition",
    "boundarys",
    "constraints",
    "disable_logging",
    "elements",
    "enable_logging",
    "from_inp",
    "load_model",
    "loads",
    "materials",
    "retrieve_source_code",
    "solver",
    "surfaces",
]
