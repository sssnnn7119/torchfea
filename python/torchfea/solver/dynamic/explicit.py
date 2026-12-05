"""Explicit time integration of the assembled system."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from ..basesolver import BaseSolver
from .result import DynamicResult

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class DynamicExplicitSolver(BaseSolver):
    """
    Advance second-order motion by explicit time integration.

    Attributes:
        _time_end: Final simulation time.
        _time_per_storage: Time interval between recorded states.
        _next_storage_time: Next simulation time at which a state is saved.
        _deltaT: Current integration time step.
        _GC_list: Reduced coordinates at the saved time steps.
        _GV_list: Reduced velocities at the saved time steps.
        _GA_list: Reduced accelerations at the saved time steps.
        _time_list: Times corresponding to the saved state history.
        GC: Independent generalized coordinates in assembly order.
    """

    _GC_list: list[torch.Tensor]
    _GV_list: list[torch.Tensor]
    _GA_list: list[torch.Tensor]
    _time_list: list[float]

    def __init__(self, time_end: float = 1.0, time_per_storage: float = 1e-4) -> None:
        """
        Initialize the Explicit Dynamic Solver.

        Args:
            time_end: End time of the dynamic analysis.
            time_per_storage: Time interval between saved states.
        """
        super().__init__()
        self._time_end: float = time_end
        self._time_per_storage: float = time_per_storage
        self._next_storage_time: float = 0.0
        self._deltaT: float = 0.0

    def estimate_critical_timestep(self, safety_factor: float = 0.8) -> float:
        """
        Estimates the critical timestep for stability (CFL condition).

        Args:
            safety_factor: Multiplier applied to the estimated critical time step.

        Returns:
            Estimate critical timestep.
        """
        return safety_factor * 5.0e-6

    def initialize(self, assembly: Assembly) -> None:
        """
        Initialize the solver with the assembly and compute critical time step.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        assembly.initialize_dynamic()
        self._deltaT = self.estimate_critical_timestep()
        print(f"Estimated critical timestep: {self._deltaT:.4e} s", flush=True)
        if self._deltaT <= 0:
            raise ValueError("Critical timestep must be positive.")
        print(f"Critical timestep estimated: {self._deltaT:.4e} s", flush=True)
        self._GC_list, self._GV_list, self._GA_list, self._time_list = [], [], [], []

    def get_lumped_mass_inv(self, GC: torch.Tensor) -> torch.Tensor:
        """
        Assembles the lumped mass matrix and returns its inverse.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Lumped mass matrix and returns its inverse.
        """
        indices: torch.Tensor
        values: torch.Tensor
        indices, values = self.assembly.assemble_mass_matrix(GC)
        return torch.ops.torchfea.inverse_lumped_mass(GC, indices, values)

    def solve(
        self,
        GC0: torch.Tensor | None = None,
        GV0: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> DynamicResult:
        """
        Solves the finite element analysis problem using the explicit central difference method.

        Args:
            GC0: Initial generalized coordinates.
            GV0: Initial generalized velocity.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Saved generalized coordinates, velocities and accelerations with their sample times.
        """
        started: float = perf_counter()
        if GC0 is None:
            GC0 = self.assembly._GC
        if GV0 is None:
            GV0 = torch.zeros_like(GC0)
        inverse: torch.Tensor = self.get_lumped_mass_inv(GC0)
        with self.assembly._snapshot().tensor_assembly() as model:
            positions: Any
            velocities: Any
            accelerations: Any
            times: Any
            positions, velocities, accelerations, times = (
                torch.ops.torchfea.explicit_dynamics(
                    model,
                    GC0,
                    GV0,
                    inverse,
                    self._deltaT,
                    self._time_end,
                    self._time_per_storage,
                    self._next_storage_time,
                )
            )
        self._GC_list.extend(positions)
        self._GV_list.extend(velocities)
        self._GA_list.extend(accelerations)
        self._time_list.extend(times)
        self._next_storage_time += (len(times) - 1) * self._time_per_storage
        self.GC: torch.Tensor = positions[-1]
        return DynamicResult(
            self._GC_list,
            self._GV_list,
            self._GA_list,
            self._time_list,
            self.assembly.get_work_conditions().load_info,
            perf_counter() - started,
        )
