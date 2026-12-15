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
)
from .solver.static.solver import _devices


class FEAController:
    """Initialize the working model once and reuse it across solves."""

    def __init__(
        self,
        definition: AssemblyDefinition | None = None,
        options: StaticOptions | None = None,
    ):
        self.definition = definition if definition is not None else AssemblyDefinition()
        self._solver = StaticImplicitSolver(options)
        self._assembly = None

    @property
    def assembly(self) -> Assembly:
        return self.get_assembly()

    def get_assembly(self) -> Assembly:
        if self._assembly is None:
            raise RuntimeError("Initialize or solve the assembly first")
        return self._assembly

    def has_assembly(self) -> bool:
        return self._assembly is not None

    def get_definition(self) -> AssemblyDefinition:
        return self.definition

    def get_solver(self) -> StaticImplicitSolver:
        return self._solver

    def set_solver(self, solver: StaticImplicitSolver) -> None:
        """Adopt a private copy of the options and load tree, starting with empty results."""
        owned = StaticImplicitSolver(solver.options)
        owned._steps = deepcopy(solver._steps)
        self._solver = owned

    solver = property(get_solver, set_solver)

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
        result._solver = StaticImplicitSolver._read(handle)
        return result

    def initialize(self) -> Assembly:
        """Rebuild CPU components and number coordinates before numerical preparation."""
        handle = call("create_FEAController", self.definition._native(), None)
        call("FEAController_initialize", handle)
        assembly = Assembly._view(
            call("FEAController_get_assembly", handle), deepcopy(self.definition)
        )
        if self._assembly is not None:
            self._assembly._handle.expire()
        self._assembly = assembly
        self.solver._results.clear()
        return assembly

    def solve(
        self, gc0: torch.Tensor | dict[str, torch.Tensor] | None = None
    ) -> list[StaticResult]:
        """Solve the tree and return results in registration order.

        Call initialize() after editing the definition. Supply a common initial
        GC or a mapping by root name. Other roots start at zero. Each child
        starts from its parent's equilibrium.
        """
        assembly = self._assembly if self._assembly is not None else self.initialize()
        plan = self.solver
        controller = assembly._handle.owner
        with assembly._analysis():
            plan._results.clear()
            call("FEAController_set_solver", controller, plan.options._native())
            solver = plan._register(controller)
            if isinstance(gc0, dict):
                call(
                    "FEAController_solve_with_initial_gc",
                    controller,
                    list(gc0),
                    list(gc0.values()),
                    len(gc0),
                )
            else:
                call("FEAController_solve", controller, gc0)
            plan._results = {
                name: StaticResult(
                    call("StaticImplicitSolver_get_result", solver, name)
                )
                for name in plan._steps
            }
            return plan.get_results()

    def save_model(self, path: str | os.PathLike[str]) -> None:
        """Save the model, solver settings and complete work-condition tree."""
        call("FEAController_save_model", self._native(), path)

    @classmethod
    def load_model(
        cls, path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
    ) -> FEAController:
        """Restore the model, solver settings and complete work-condition tree."""
        requested = _devices(devices)
        return cls._read(
            call("FEAController_load_model", path, requested, len(requested))
        )


def load_model(
    path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
) -> FEAController:
    return FEAController.load_model(path, devices)
