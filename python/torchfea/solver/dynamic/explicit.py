"""Explicit time integration of the assembled system."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from torchfea import _native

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

    @property
    def _time_end(self) -> float:
        """Return the native time_end value.

        Returns:
            Final simulation time.
        """
        return _native.dynamic_explicit_solver_get_time_end(self._definition_fields)

    @_time_end.setter
    def _time_end(self, value: float) -> None:
        """Update the native time_end value.

        Args:
            value: Final simulation time.
        """
        _native.dynamic_explicit_solver_set_time_end(self._definition_fields, value)

    @property
    def _time_per_storage(self) -> float:
        """Return the native time_per_storage value.

        Returns:
            Time interval between recorded states.
        """
        return _native.dynamic_explicit_solver_get_time_per_storage(
            self._definition_fields
        )

    @_time_per_storage.setter
    def _time_per_storage(self, value: float) -> None:
        """Update the native time_per_storage value.

        Args:
            value: Time interval between recorded states.
        """
        _native.dynamic_explicit_solver_set_time_per_storage(
            self._definition_fields, value
        )

    @property
    def _next_storage_time(self) -> float:
        """Return the native next_storage_time value.

        Returns:
            Next simulation time at which a state is saved.
        """
        return _native.dynamic_explicit_solver_get_next_storage_time(
            self._definition_fields
        )

    @_next_storage_time.setter
    def _next_storage_time(self, value: float) -> None:
        """Update the native next_storage_time value.

        Args:
            value: Next simulation time at which a state is saved.
        """
        _native.dynamic_explicit_solver_set_next_storage_time(
            self._definition_fields, value
        )

    @property
    def _deltaT(self) -> float:
        """Return the native deltaT value.

        Returns:
            Current integration time step.
        """
        return _native.dynamic_explicit_solver_get_delta_t(self._definition_fields)

    @_deltaT.setter
    def _deltaT(self, value: float) -> None:
        """Update the native deltaT value.

        Args:
            value: Current integration time step.
        """
        _native.dynamic_explicit_solver_set_delta_t(self._definition_fields, value)

    @property
    def GC(self) -> torch.Tensor:
        """Return the native GC value.

        Returns:
            Independent generalized coordinates in assembly order.
        """
        return _native.dynamic_explicit_solver_get_gc(self._definition_fields)

    @GC.setter
    def GC(self, value: torch.Tensor) -> None:
        """Update the native GC value.

        Args:
            value: Independent generalized coordinates in assembly order.
        """
        _native.dynamic_explicit_solver_set_gc(self._definition_fields, value)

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
        _native.dynamic_explicit_solver_init(
            self._definition_fields, time_end, time_per_storage
        )

    def estimate_critical_timestep(self, safety_factor: float = 0.8) -> float:
        """
        Estimates the critical timestep for stability (CFL condition).

        Args:
            safety_factor: Multiplier applied to the estimated critical time step.

        Returns:
            Estimate critical timestep.
        """
        return _native.critical_timestep(safety_factor)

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
        return _native.inverse_lumped_mass(GC, indices, values)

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
            GC0 = self.assembly.get_GC()
        if GV0 is None:
            GV0 = torch.zeros_like(GC0)
        inverse: torch.Tensor = self.get_lumped_mass_inv(GC0)
        with self.assembly._snapshot().tensor_assembly() as model:
            positions: Any
            velocities: Any
            accelerations: Any
            times: Any
            positions, velocities, accelerations, times, self._next_storage_time = (
                _native.explicit_dynamics(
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
        self.GC = positions[-1]
        return DynamicResult(
            self._GC_list,
            self._GV_list,
            self._GA_list,
            self._time_list,
            self.assembly.get_work_conditions().load_info,
            perf_counter() - started,
        )
