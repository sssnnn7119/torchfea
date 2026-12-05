"""Coordinates the native assembly, solver and model archive."""

import ctypes as ct
import os
from typing import Self

from torch import Tensor

from ._native import ModelHandle, check, lib
from .model import Assembly, ReferencePoint, boundarys, constraints, loads
from .solver import StaticImplicitSolver, StaticResult
from .model.assembly import _REFERENCE


class FEAController:
    def __init__(self, model: ModelHandle):
        """Owns the imported model and restores its native solver settings."""
        self.assembly = Assembly(model)
        tolerance, iterations = ct.c_double(), ct.c_int32()
        check(
            lib.torchfea_get_solver_options(
                model.ptr, ct.byref(tolerance), ct.byref(iterations)
            )
        )
        self.solver = StaticImplicitSolver(iterations.value, tolerance.value)

    @property
    def solver(self) -> StaticImplicitSolver:
        """Returns this model's static solver."""
        return self._solver

    @solver.setter
    def solver(self, value: StaticImplicitSolver) -> None:
        """Binds a static solver to this controller's assembly."""
        if value.assembly is not None and value.assembly is not self.assembly:
            raise ValueError("Solver is already bound to another model")
        value.assembly = self.assembly
        self._solver = value

    @classmethod
    def from_inp(cls, path: str | os.PathLike[str]) -> Self:
        """Reads a C3D4 input deck directly into a controller."""
        return cls(ModelHandle(lib.torchfea_read_inp, os.fsencode(path)))

    @classmethod
    def load_model(cls, path: str | os.PathLike[str]) -> Self:
        """Restores the native assembly and solver from a model archive."""
        return cls(ModelHandle(lib.torchfea_load_model, os.fsencode(path)))

    def save_model(self, path, if_save_source_code=True):
        """Archives the native model, current pressure values and optional source snapshot."""
        self.solver._configure()
        model = self.assembly._snapshot()
        check(
            lib.torchfea_save_model_options(
                model.ptr, os.fsencode(path), if_save_source_code
            )
        )

    def solve(
        self, pressures: Tensor | None = None, tolerance: float | None = None
    ) -> StaticResult:
        """Returns the StaticResult produced by the assigned solver."""
        return self.solver.solve(pressures=pressures, tolerance=tolerance)

    def fix_nodes(self, instance, node_set):
        """Registers a fixed node set via the assembly."""
        return self.assembly.add_boundary(
            boundarys.Boundary_Condition(instance, node_set)
        )

    def add_reference_point(self, location):
        """Registers a reference point and returns its native index."""
        name = self.assembly.add_reference_point(ReferencePoint(location))
        return self.assembly._index(_REFERENCE, name)

    def couple(self, instance, node_set, reference_point):
        """Registers a coupling to an existing native reference index."""
        name = self.assembly._name(_REFERENCE, reference_point)
        return self.assembly.add_constraint(
            constraints.Couple(instance, node_set, name)
        )

    def add_pressure(self, instance, surface, value, name=None):
        """Registers a pressure via the assembly."""
        return self.assembly.add_load(loads.Pressure(instance, surface, value), name)


load_model = FEAController.load_model
