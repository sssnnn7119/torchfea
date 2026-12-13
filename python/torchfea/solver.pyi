import os
from collections.abc import Callable, Sequence
from typing import Never

import torch

from .assembly import Assembly, AssemblyRuntime, WorkCondition
from .component import Device
from .controller import FEAController

class StaticOptions:
    """Newton, continuation and worker settings. One CPU worker is the default."""

    maximum_iteration: int
    tolerance: float
    initial_increment: float
    minimum_increment: float
    maximum_increment: float
    cutback_factor: float
    growth_factor: float
    maximum_cutbacks: int
    maximum_step_length: float
    worker_devices: Sequence[Device]
    def __init__(
        self,
        maximum_iteration: int = 10000,
        tolerance: float = 1e-05,
        initial_increment: float = 1.0,
        minimum_increment: float = 0.0001,
        maximum_increment: float = 1.0,
        cutback_factor: float = 0.5,
        growth_factor: float = 1.5,
        maximum_cutbacks: int = 12,
        maximum_step_length: float = 10000000000.0,
        worker_devices: Sequence[Device] = ("cpu",),
    ) -> None: ...

class StaticResult:
    """Owned snapshot of the last accepted state. Skipped steps have no GC."""

    name: str
    factor: float
    converged: bool
    backend: str
    execution_device: torch.device
    def __init__(self, handle: Never) -> None: ...
    @property
    def gc(self) -> torch.Tensor | None: ...
    @property
    def GC(self) -> torch.Tensor | None: ...
    @property
    def work_condition(self) -> WorkCondition: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StaticResult: ...

class StaticImplicitSolver:
    """Register absolute targets in order. A named parent creates a branch."""

    options: StaticOptions
    def __init__(
        self,
        options: StaticOptions | None = None,
        *,
        tolerance: float | None = None,
        worker_devices: Sequence[Device] | Device | None = None,
        tol_error: float | None = None,
    ) -> None: ...
    def add_step(self, step: WorkCondition, parent: str | None = None) -> None:
        """Start an independent root unless an earlier step is named as parent."""
    def get_step_names(self) -> list[str]: ...
    def get_step(self, name: str) -> WorkCondition: ...
    def get_parent(self, name: str) -> str | None: ...
    def get_results(self) -> list[StaticResult]: ...
    def get_result(self, name: str) -> StaticResult: ...
    def get_options(self) -> StaticOptions: ...
    def solve(
        self,
        assembly: Assembly,
        gc0: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> list[StaticResult]: ...

class StaticSensitivityState:
    """One equilibrium, valid only during the objective callback."""

    runtime: AssemblyRuntime
    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]
    def __init__(
        self,
        runtime: AssemblyRuntime,
        gc: torch.Tensor,
        jacobian: dict[str, torch.Tensor],
    ) -> None: ...

type ApplyDesign = Callable[[Assembly, torch.Tensor], None]

type ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]

class StaticSensitivityAnalyzer:
    """Adjoint analysis on the controller's latest converged steps."""
    def __init__(self, controller: FEAController) -> None: ...
    def get_jacobian(
        self, steps: Sequence[str] | str, loads: Sequence[str] | str = ()
    ) -> dict[str, dict[str, torch.Tensor]]: ...
    def get_sensitivity(
        self,
        steps: Sequence[str] | str,
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor: ...
    def get_jacobian_sensitivity(
        self,
        steps: Sequence[str] | str,
        loads: Sequence[str] | str,
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor: ...

class SparseSolver:
    """Native sparse factorization or iterative solver."""
    def __init__(self, matrix: torch.Tensor, backend: str = "auto") -> None: ...
    @classmethod
    def from_coo(
        cls,
        indices: torch.Tensor,
        values: torch.Tensor,
        size: int,
        backend: str = "auto",
    ) -> SparseSolver: ...
    @staticmethod
    def pardiso_diagnostic() -> str: ...
    def get_backend(self) -> str: ...
    def factorize(self) -> None: ...
    def solve(
        self,
        rhs: torch.Tensor,
        x0: torch.Tensor | None = None,
        tol: float = 0.001,
        max_iter: int = 1500,
    ) -> torch.Tensor: ...
