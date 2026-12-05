"""Differentiable finite element analysis with the native TorchFEA kernel."""

from . import solver
from .controller import FEAController, load_model
from .converters import inp_to_controller as from_inp
from .inp import FEA_INP
from .model import (
    Assembly,
    Instance,
    Part,
    ReferencePoint,
    WorkCondition,
    boundarys,
    constraints,
    loads,
)

__all__ = [
    "FEA_INP",
    "Assembly",
    "FEAController",
    "Instance",
    "Part",
    "ReferencePoint",
    "WorkCondition",
    "boundarys",
    "constraints",
    "from_inp",
    "load_model",
    "loads",
    "solver",
]
