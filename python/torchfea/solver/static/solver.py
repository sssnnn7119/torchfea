from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import torch

from ..._ffi import Options, call, names, strings
from ...assembly import Assembly, WorkCondition
from ...component import Device
from .result import StaticResult


def _devices(devices):
    if isinstance(devices, (str, torch.device)):
        return [devices]
    return list(devices)


_defaults = call("StaticOptions_get_defaults")


@dataclass
class StaticOptions:
    """Newton, continuation and worker settings. One CPU worker is the default."""

    maximum_iteration: int = _defaults.maximum_iteration
    tolerance: float = _defaults.tolerance
    initial_increment: float = _defaults.initial_increment
    minimum_increment: float = _defaults.minimum_increment
    maximum_increment: float = _defaults.maximum_increment
    cutback_factor: float = _defaults.cutback_factor
    growth_factor: float = _defaults.growth_factor
    maximum_cutbacks: int = _defaults.maximum_cutbacks
    maximum_step_length: float = _defaults.maximum_step_length
    worker_devices: Sequence[Device] = ("cpu",)

    def _native(self):
        devices = _devices(self.worker_devices)
        return Options(
            *(
                getattr(self, f.name)
                for f in fields(self)
                if f.name != "worker_devices"
            ),
            strings(devices),
            len(devices),
        )

    @classmethod
    def _read(cls, solver):
        options = call("StaticImplicitSolver_get_options", solver)
        devices = tuple(
            options.worker_devices[i].decode() for i in range(options.worker_count)
        )
        return cls(
            **{
                f.name: getattr(options, f.name)
                for f in fields(cls)
                if f.name != "worker_devices"
            },
            worker_devices=devices,
        )


class StaticImplicitSolver:
    """Register absolute targets in order. A named parent creates a branch."""

    def __init__(
        self,
        options: StaticOptions | None = None,
        *,
        tolerance: float | None = None,
        worker_devices: Sequence[Device] | Device | None = None,
        tol_error: float | None = None,
    ):
        self.options = options if options is not None else StaticOptions()
        if tolerance is not None and tol_error is not None:
            raise TypeError("Specify tolerance only once")
        if tolerance is not None or tol_error is not None:
            self.options.tolerance = tolerance if tolerance is not None else tol_error
        if worker_devices is not None:
            self.options.worker_devices = _devices(worker_devices)
        self._steps: dict[str, tuple[WorkCondition, str | None]] = {}
        self._results = {}

    def add_step(self, step: WorkCondition, parent: str | None = None) -> None:
        """Start an independent root unless an earlier step is named as parent."""
        if not isinstance(step, WorkCondition):
            raise TypeError("Expected WorkCondition")
        if not step.name or step.name in self._steps:
            raise ValueError(f"Missing or duplicate step name {step.name!r}")
        if parent is not None and parent not in self._steps:
            raise KeyError(parent)
        self._steps[step.name] = (step, parent)

    def get_step_names(self) -> list[str]:
        return list(self._steps)

    def get_step(self, name: str) -> WorkCondition:
        return self._steps[name][0]

    def get_parent(self, name: str) -> str | None:
        return self._steps[name][1]

    def get_linear_solver_backend(self) -> str:
        """Return the last attempted step's backend in registration order."""
        for result in reversed(self._results.values()):
            if result._has_gc:
                return result.backend
        return "not_run"

    def get_results(self) -> list[StaticResult]:
        return list(self._results.values())

    def get_result(self, name: str) -> StaticResult:
        return self._results[name]

    def get_options(self) -> StaticOptions:
        return self.options

    def _register(self, controller):
        solver = call("FEAController_get_solver", controller)
        for name, (step, parent) in self._steps.items():
            if step.name != name:
                raise ValueError("A registered step cannot be renamed")
            call("StaticImplicitSolver_add_step", solver, step._native(), parent)
        return solver

    @classmethod
    def _read(cls, controller):
        solver = call("FEAController_get_solver", controller)
        obj = cls(StaticOptions._read(solver))
        for name in names(solver, "StaticImplicitSolver_get_step"):
            obj.add_step(
                WorkCondition._read(
                    call("StaticImplicitSolver_get_step", solver, name)
                ),
                call("StaticImplicitSolver_get_parent", solver, name),
            )
        return obj

    def solve(
        self,
        assembly: Assembly,
        gc0: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> list[StaticResult]:
        """Solve on the working assembly, preserving edited parameters.

        The worker assemblies are released when the solve exits.
        gc0 accepts one float64 vector or a dictionary keyed only by root name.
        Missing roots start at zero. Children inherit their parent solution.
        """
        controller = assembly._handle.owner
        if controller is None:
            raise ValueError("A design callback cannot run a solver")
        with assembly._analysis():
            self._results.clear()
            call("FEAController_set_solver", controller, self.options._native())
            solver = self._register(controller)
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
            self._results = {
                name: StaticResult(
                    call("StaticImplicitSolver_get_result", solver, name)
                )
                for name in self._steps
            }
            return self.get_results()
