"""Static step trees, independent results and native adjoint analysis."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch

from ._ffi import (
    Apply,
    Error,
    Handle,
    Objective,
    Options,
    call,
    names,
    strings,
    tensor_handle,
    tensor_value,
)
from .assembly import Assembly, AssemblyRuntime, WorkCondition
from .component import Device

if TYPE_CHECKING:
    from .controller import FEAController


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


class StaticResult:
    """Owned snapshot of the last accepted state. Skipped steps have no GC."""

    def __init__(self, handle: Handle):
        self._handle = handle
        info = call("StaticResult_get_info", handle)
        self.name = info.name.decode()
        self.factor = info.factor
        self.converged = bool(info.converged)
        self.backend = info.backend.decode()
        self.execution_device = torch.device(info.execution_device.decode())
        self._has_gc = bool(info.has_gc)

    @property
    def gc(self) -> torch.Tensor | None:
        return (
            call("StaticResult_get_gc", self._handle).clone() if self._has_gc else None
        )

    @property
    def GC(self) -> torch.Tensor | None:
        return self.gc

    @property
    def work_condition(self) -> WorkCondition:
        return WorkCondition._read(
            call("StaticResult_get_work_condition", self._handle)
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        call("StaticResult_save", self._handle, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StaticResult:
        return cls(call("StaticResult_load", path))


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
        self._steps = {}
        self._parents = {}
        self._results = {}

    def add_step(self, step: WorkCondition, parent: str | None = None) -> None:
        """Start an independent root unless an earlier step is named as parent."""
        if not isinstance(step, WorkCondition):
            raise TypeError("Expected WorkCondition")
        if not step.name or step.name in self._steps:
            raise ValueError(f"Missing or duplicate step name {step.name!r}")
        if parent is not None and parent not in self._steps:
            raise KeyError(parent)
        self._steps[step.name] = step
        self._parents[step.name] = parent

    def get_step_names(self) -> list[str]:
        return list(self._steps)

    def get_step(self, name: str) -> WorkCondition:
        return self._steps[name]

    def get_parent(self, name: str) -> str | None:
        return self._parents[name]

    def get_results(self) -> list[StaticResult]:
        return list(self._results.values())

    def get_result(self, name: str) -> StaticResult:
        return self._results[name]

    def get_options(self) -> StaticOptions:
        return self.options

    def _register(self, controller):
        solver = call("FEAController_get_solver", controller)
        for name, step in self._steps.items():
            if step.name != name:
                raise ValueError("A registered step cannot be renamed")
            call(
                "StaticImplicitSolver_add_step",
                solver,
                step._native(),
                self._parents[name],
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

    def _collect(self, solver):
        self._results = {
            name: StaticResult(call("StaticImplicitSolver_get_result", solver, name))
            for name in self._steps
        }
        return self.get_results()

    def solve(
        self,
        assembly: Assembly,
        gc0: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> list[StaticResult]:
        """Solve on the working assembly, preserving edited parameters.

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
            assembly._invalidate_runtimes()
            if isinstance(gc0, dict):
                call(
                    "StaticImplicitSolver_solve_with_initial_gc",
                    solver,
                    assembly._handle,
                    list(gc0),
                    list(gc0.values()),
                    len(gc0),
                )
            else:
                call("StaticImplicitSolver_solve", solver, assembly._handle, gc0)
            return self._collect(solver)


@dataclass(frozen=True)
class StaticSensitivityState:
    """One equilibrium, valid only during the objective callback."""

    runtime: AssemblyRuntime
    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]


ApplyDesign = Callable[[Assembly, torch.Tensor], None]
ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]


def _selection(values):
    result = [values] if isinstance(values, str) else list(values)
    if len(result) != len(set(result)):
        raise ValueError("Duplicate names in selection")
    return result


class StaticSensitivityAnalyzer:
    """Adjoint analysis on the controller's latest converged steps."""

    def __init__(self, controller: FEAController):
        self._controller = controller

    def get_jacobian(
        self, steps: Sequence[str] | str, loads: Sequence[str] | str = ()
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Return displacement Jacobians keyed by step, then load."""
        steps = _selection(steps)
        if not steps:
            raise ValueError("Select at least one step")
        model = self._controller.assembly
        loads = _selection(loads) or list(model.definition.loads)
        with model._analysis():
            handle = call(
                "FEAController_get_sensitivity_analyzer",
                model._handle.owner,
            )
            return {
                s: {
                    k: call("StaticSensitivityAnalyzer_get_jacobian", handle, s, k)
                    for k in loads
                }
                for s in steps
            }

    def get_sensitivity(
        self,
        steps: Sequence[str] | str,
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor:
        """Differentiate a scalar objective with respect to the supplied design."""
        return self._gradient(_selection(steps), None, design, apply_design, objective)

    def get_jacobian_sensitivity(
        self,
        steps: Sequence[str] | str,
        loads: Sequence[str] | str,
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor:
        """Differentiate through both equilibrium and the selected load Jacobians."""
        return self._gradient(
            _selection(steps), _selection(loads), design, apply_design, objective
        )

    def _gradient(self, steps, loads, design, apply_design, objective):
        if not steps:
            raise ValueError("Select at least one step")
        model = self._controller.assembly
        errors = []

        # Exceptions must be re-raised on the Python side of the ABI.
        @Apply
        def apply(pointer, leaf, context):
            scope = Handle("assembly", pointer, borrowed=True)
            try:
                with torch.enable_grad():
                    apply_design(
                        Assembly._view(scope, model.definition),
                        tensor_value(leaf, borrowed=True),
                    )
                return 0
            except BaseException as error:  # noqa: BLE001 - re-raised after the C callback
                errors.append(error)
                return 5
            finally:
                scope.expire()

        @Objective
        def evaluate(pointers, count, context, out):
            scopes = []
            try:
                states = {}
                with torch.enable_grad():
                    for i in range(count):
                        state = Handle(
                            "static_sensitivity_state", pointers[i], borrowed=True
                        )
                        scopes.append(state)
                        runtime = call("StaticSensitivityState_get_runtime", state)
                        states[steps[i]] = StaticSensitivityState(
                            AssemblyRuntime._view(
                                runtime, model.definition, readonly=True
                            ),
                            call("StaticSensitivityState_get_gc", state),
                            {
                                name: call(
                                    "StaticSensitivityState_get_jacobian", state, name
                                )
                                for name in loads or ()
                            },
                        )
                    value = objective(states)
                    if not isinstance(value, torch.Tensor) or value.numel() != 1:
                        raise TypeError(
                            "The objective must return one scalar torch.Tensor"
                        )
                    out[0] = tensor_handle(value)
                return 0
            except BaseException as error:  # noqa: BLE001 - re-raised after the C callback
                errors.append(error)
                return 5
            finally:
                for scope in scopes:
                    scope.expire()

        with model._analysis():
            analyzer = call(
                "FEAController_get_sensitivity_analyzer", model._handle.owner
            )
            args = (design, apply, evaluate, None)
            try:
                if loads is None:
                    return call(
                        "StaticSensitivityAnalyzer_get_sensitivity",
                        analyzer,
                        steps,
                        len(steps),
                        *args,
                    )
                return call(
                    "StaticSensitivityAnalyzer_get_jacobian_sensitivity",
                    analyzer,
                    steps,
                    len(steps),
                    loads,
                    len(loads),
                    *args,
                )
            except Error as error:
                if errors:
                    raise errors[0] from error
                raise


class SparseSolver:
    """Native sparse factorization or iterative solver."""

    def __init__(self, matrix: torch.Tensor, backend: str = "auto"):
        self._handle = call("create_SparseSolver", matrix, backend)

    @classmethod
    def from_coo(
        cls,
        indices: torch.Tensor,
        values: torch.Tensor,
        size: int,
        backend: str = "auto",
    ) -> SparseSolver:
        obj = cls.__new__(cls)
        obj._handle = call("SparseSolver_from_coo", indices, values, size, backend)
        return obj

    @staticmethod
    def pardiso_diagnostic() -> str:
        return call("SparseSolver_pardiso_diagnostic")

    def get_backend(self) -> str:
        return call("SparseSolver_get_backend", self._handle)

    def factorize(self) -> None:
        call("SparseSolver_factorize", self._handle)

    def solve(
        self,
        rhs: torch.Tensor,
        x0: torch.Tensor | None = None,
        tol: float = 1e-3,
        max_iter: int = 1500,
    ) -> torch.Tensor:
        return call("SparseSolver_solve", self._handle, rhs, x0, tol, max_iter)
