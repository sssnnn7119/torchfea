"""Persistent model ownership and analysis entry points."""

from __future__ import annotations

import os
from collections.abc import Sequence
from copy import deepcopy

import torch

from ._ffi import call
from .assembly import Assembly, AssemblyDefinition
from .component import Device
from .solver import (
    StaticImplicitSolver,
    StaticOptions,
    StaticResult,
    StaticSensitivityAnalyzer,
)
from .solver.static.solver import _devices


class FEAController:
    """Edit definition and solver, then solve to create a new working tree."""

    def __init__(
        self,
        definition: AssemblyDefinition | None = None,
        options: StaticOptions | None = None,
    ):
        self.definition = definition if definition is not None else AssemblyDefinition()
        self.solver = StaticImplicitSolver(options)
        self._assembly = None

    @property
    def assembly(self) -> Assembly:
        return self.get_assembly()

    @property
    def sensitivity_analyzer(self) -> StaticSensitivityAnalyzer:
        return StaticSensitivityAnalyzer(self)

    def get_assembly(self) -> Assembly:
        if self._assembly is None:
            raise RuntimeError("Build or solve the assembly first")
        return self._assembly

    def has_assembly(self) -> bool:
        return self._assembly is not None

    def get_definition(self) -> AssemblyDefinition:
        return self.definition

    def get_solver(self) -> StaticImplicitSolver:
        return self.solver

    def set_solver(self, solver: StaticImplicitSolver) -> None:
        self.solver = solver

    def get_sensitivity_analyzer(self) -> StaticSensitivityAnalyzer:
        return self.sensitivity_analyzer

    def _native(self):
        handle = call(
            "create_FEAController",
            self.definition._native(),
            self.solver.options._native(),
        )
        self.solver._register(handle)
        return handle

    @classmethod
    def _read(cls, handle):
        definition = AssemblyDefinition._read(
            call("FEAController_get_definition", handle)
        )
        result = cls(definition)
        result.solver = StaticImplicitSolver._read(handle)
        return result

    def _build(self, method, *args):
        handle = self._native()
        call("FEAController_" + method, handle, *args)
        assembly = Assembly._view(
            call("FEAController_get_assembly", handle), deepcopy(self.definition)
        )
        if self._assembly is not None:
            self._assembly._handle.expire()
        self._assembly = assembly
        self.solver._results.clear()
        return assembly

    def build_assembly(self) -> Assembly:
        """Construct working components and bind parent links."""
        return self._build("build_assembly")

    def initialize(self) -> Assembly:
        """Build components, number coordinates and prepare solver devices."""
        return self._build("initialize")

    def solve(
        self, gc0: torch.Tensor | dict[str, torch.Tensor] | None = None
    ) -> list[StaticResult]:
        """Solve the tree and return results in registration order.

        gc0 may map root names to float64 vectors or provide one vector for all
        roots. Missing roots start at zero. Children inherit their parent solution.
        """
        if isinstance(gc0, dict):
            assembly = self._build(
                "solve_with_initial_gc", list(gc0), list(gc0.values()), len(gc0)
            )
        else:
            assembly = self._build("solve", gc0)
        return self.solver._collect(
            call("FEAController_get_solver", assembly._handle.owner)
        )

    def save_model(self, path: str | os.PathLike[str]) -> None:
        call("FEAController_save_model", self._native(), path)

    @classmethod
    def load_model(
        cls, path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
    ) -> FEAController:
        requested = _devices(devices)
        return cls._read(
            call("FEAController_load_model", path, requested, len(requested))
        )


def load_model(
    path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
) -> FEAController:
    return FEAController.load_model(path, devices)
