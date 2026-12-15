from collections.abc import Sequence

import torch

from ...assembly import WorkCondition
from ...component import Device
from .result import StaticResult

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
    def set_initial_guess(self, gc0: dict[str, torch.Tensor]) -> None:
        """Replace root displacements for subsequent solves. An empty dictionary resets every root."""
    def get_step_names(self) -> list[str]: ...
    def get_step(self, name: str) -> WorkCondition: ...
    def get_parent(self, name: str) -> str | None: ...
    def get_linear_solver_backend(self) -> str: ...
    def get_results(self) -> list[StaticResult]: ...
    def get_result(self, name: str) -> StaticResult: ...
    def get_options(self) -> StaticOptions: ...
