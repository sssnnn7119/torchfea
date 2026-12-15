from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, fields

import torch

from ..._ffi import Options, call, names, strings
from ...assembly import WorkCondition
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
        self.options = deepcopy(options) if options is not None else StaticOptions()
        if tolerance is not None and tol_error is not None:
            raise TypeError("Specify tolerance only once")
        if tolerance is not None or tol_error is not None:
            self.options.tolerance = tolerance if tolerance is not None else tol_error
        if worker_devices is not None:
            self.options.worker_devices = _devices(worker_devices)
        self._steps: dict[str, tuple[WorkCondition, str | None]] = {}
        self._initial_guess: dict[str, torch.Tensor] = {}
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

    def set_initial_guess(self, gc0: dict[str, torch.Tensor]) -> None:
        """Replace the root guesses for subsequent solves with independent CPU values.

        Each entry maps a root name to its float64 GC vector. Omitted roots
        start at zero. Pass an empty dictionary to reset every root.
        """
        if not isinstance(gc0, dict):
            raise TypeError(
                "Expected a dictionary of initial GC vectors keyed by root name"
            )
        self._initial_guess = {
            name: gc.detach().to(device="cpu", copy=True) for name, gc in gc0.items()
        }

    def get_step_names(self) -> list[str]:
        return list(self._steps)

    def get_step(self, name: str) -> WorkCondition:
        return self._steps[name][0]

    def get_parent(self, name: str) -> str | None:
        return self._steps[name][1]

    def get_linear_solver_backend(self) -> str:
        """Return the last attempted step's backend in registration order."""
        for result in reversed(self._results.values()):
            if result.backend != "not_run":
                return result.backend
        return "not_run"

    def get_results(self) -> list[StaticResult]:
        return list(self._results.values())

    def get_result(self, name: str) -> StaticResult:
        return self._results[name]

    def get_options(self) -> StaticOptions:
        return self.options

    def _register(self, controller, *, for_solve=False):
        solver = call("FEAController_get_solver", controller)
        for name, (step, parent) in self._steps.items():
            if step.name != name:
                raise ValueError("A registered step cannot be renamed")
            call("StaticImplicitSolver_add_step", solver, step._native(), parent)
        if for_solve and self._initial_guess:
            call(
                "StaticImplicitSolver_set_initial_guess",
                solver,
                list(self._initial_guess),
                list(self._initial_guess.values()),
                len(self._initial_guess),
            )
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
