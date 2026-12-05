"""Implicit Newmark integration with the native assembled residual and tangent."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from ..basesolver import BaseSolver
from ..sparse_solver import SparseSolver
from .result import DynamicResult

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class DynamicImplicitSolver(BaseSolver):
    """
    Advance motion with implicit Newmark displacement updates.

    Attributes:
        maximum_iteration: Maximum nonlinear iterations allowed per solve increment.
        _deltaT: Current integration time step.
        _time_end: Final simulation time.
        tol_error: Residual tolerance for the legacy convergence criterion.
        _beta: The Newmark beta parameter.
        _gamma: The Newmark gamma parameter.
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

    def __init__(
        self,
        maximum_iteration: int = 10000,
        deltaT: float = 1e-2,
        time_end: float = 1.0,
        tol_error: float = 1e-5,
    ) -> None:
        """
        Initialize the FEA class.

        Args:
            maximum_iteration: Maximum nonlinear iterations allowed per solve
                increment.
            deltaT: Time increment used for integration.
            time_end: End time of the dynamic analysis.
            tol_error: Residual tolerance for the legacy convergence criterion.
        """
        super().__init__()
        self.maximum_iteration: int = maximum_iteration
        self._deltaT: float = deltaT
        self._time_end: float = time_end
        self.tol_error: float = tol_error
        self._beta: float = 0.25
        self._gamma: float = 0.5

    def initialize(self, assembly: Assembly) -> None:
        """
        Initialize the solver with the assembly and initial conditions.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly)
        assembly.initialize_dynamic()
        self._GC_list, self._GV_list, self._GA_list, self._time_list = [], [], [], []

    def set_deltaT(self, deltaT: float) -> None:
        """
        Update the time increment for the next step.

        Args:
            deltaT: Time increment used for integration.
        """
        self._deltaT = deltaT

    def get_next_velocity(
        self,
        GC_now: torch.Tensor,
        GC0: torch.Tensor,
        GV0: torch.Tensor,
        GA0: torch.Tensor,
        deltaT: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate the velocity and acceleration based on the Newmark-beta method.

        Args:
            GC_now: Current independent generalized coordinates.
            GC0: Initial generalized coordinates.
            GV0: Initial generalized velocity.
            GA0: Initial generalized acceleration.
            deltaT: Time increment used for integration.

        Returns:
            Updated velocity and acceleration in generalized coordinates.
        """
        return torch.ops.torchfea.newmark_update(
            GC_now, GC0, GV0, GA0, deltaT, self._beta, self._gamma
        )

    def get_total_energy(
        self,
        GC_now: torch.Tensor,
        GC0: torch.Tensor,
        GV0: torch.Tensor,
        GA0: torch.Tensor,
        deltaT: float | None = None,
    ) -> torch.Tensor:
        """
        Combine kinetic and potential energies for the current state.

        Args:
            GC_now: Current independent generalized coordinates.
            GC0: Initial generalized coordinates.
            GV0: Initial generalized velocity.
            GA0: Initial generalized acceleration.
            deltaT: Time increment used for integration.

        Returns:
            Get total energy.
        """
        dt: float = self._deltaT if deltaT is None else deltaT
        velocity: torch.Tensor
        velocity, _ = self.get_next_velocity(GC_now, GC0, GV0, GA0, dt)
        return self.assembly._total_Potential_Energy(
            GC=GC_now
        ) + torch.ops.torchfea.kinetic_energy(
            velocity, *self.assembly.assemble_mass_matrix(GC_now)
        )

    def get_incremental_energy(
        self, GC_now: torch.Tensor, GC_pre: torch.Tensor, deltaT: float | None = None
    ) -> torch.Tensor:
        """
        Compute the energy minimized by the implicit displacement update.

        Args:
            GC_now: Current independent generalized coordinates.
            GC_pre: Generalized coordinates at the preceding step.
            deltaT: Time increment used for integration.

        Returns:
            Energy minimized by the implicit displacement update.
        """
        dt: float = self._deltaT if deltaT is None else deltaT
        work: torch.Tensor = torch.ops.torchfea.kinetic_energy(
            GC_now - GC_pre, *self.assembly.assemble_mass_matrix(GC_now)
        )
        return self.assembly._total_Potential_Energy(GC=GC_now) + work / (
            self._beta * dt**2
        )

    def get_incremental_stiffness_matrix(
        self, GC_now: torch.Tensor, GC_pre: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculate the stiffness matrix for the current configuration.

        Args:
            GC_now: Current independent generalized coordinates.
            GC_pre: Generalized coordinates at the preceding step.

        Returns:
            Stiffness matrix for the current configuration.
        """
        return torch.ops.torchfea.incremental_stiffness(
            *self.assembly.assemble_Stiffness_Matrix(GC=GC_now),
            GC_now - GC_pre,
            *self.assembly.assemble_mass_matrix(GC_now),
            self._deltaT,
            self._beta,
        )

    def get_current_acceleration(
        self, GC0: torch.Tensor, GV0: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate the current acceleration based on the newton's law.

        Args:
            GC0: Initial generalized coordinates.
            GV0: Initial generalized velocity.

        Returns:
            Current acceleration based on the newton's law.
        """
        residual: torch.Tensor = self.assembly.assemble_Stiffness_Matrix(GC=GC0)[0]
        mass: SparseSolver = SparseSolver.from_coo(
            *self.assembly.assemble_mass_matrix(GC0), GC0.numel()
        )
        return mass.solve(residual)

    def solve(
        self,
        GC0: torch.Tensor | None = None,
        GV0: torch.Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> DynamicResult:
        """
        Solves the finite element analysis problem.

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
        report_gc: torch.Tensor | None = self.assembly._GC if GC0 is not None else None
        if GC0 is None:
            GC0 = self.assembly._GC
        if GV0 is None:
            GV0 = torch.zeros_like(GC0)
        with self.assembly._snapshot().tensor_assembly() as model:
            self._GC_list, self._GV_list, self._GA_list, self._time_list = (
                torch.ops.torchfea.implicit_dynamics(
                    model,
                    GC0,
                    GV0,
                    *self.assembly.assemble_mass_matrix(GC0),
                    self._deltaT,
                    self._time_end,
                    self._beta,
                    self._gamma,
                    self.maximum_iteration,
                    self.tol_error,
                    report_gc,
                )
            )
        self.GC: torch.Tensor = self._GC_list[-1]
        return DynamicResult(
            self._GC_list,
            self._GV_list,
            self._GA_list,
            self._time_list,
            self.assembly.get_work_conditions().load_info,
            perf_counter() - started,
        )
