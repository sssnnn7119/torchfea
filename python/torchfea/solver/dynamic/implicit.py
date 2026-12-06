"""Implicit Newmark integration with the native assembled residual and tangent."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from torchfea import _native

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

    @property
    def _time_end(self) -> float:
        """Return the native time_end value.

        Returns:
            Final simulation time.
        """
        return _native.dynamic_implicit_solver_get_time_end(self._definition_fields)

    @_time_end.setter
    def _time_end(self, value: float) -> None:
        """Update the native time_end value.

        Args:
            value: Final simulation time.
        """
        _native.dynamic_implicit_solver_set_time_end(self._definition_fields, value)

    @property
    def _deltaT(self) -> float:
        """Return the native deltaT value.

        Returns:
            Current integration time step.
        """
        return _native.dynamic_implicit_solver_get_delta_t(self._definition_fields)

    @_deltaT.setter
    def _deltaT(self, value: float) -> None:
        """Update the native deltaT value.

        Args:
            value: Current integration time step.
        """
        _native.dynamic_implicit_solver_set_delta_t(self._definition_fields, value)

    @property
    def _beta(self) -> float:
        """Return the native beta value.

        Returns:
            The Newmark beta parameter.
        """
        return _native.dynamic_implicit_solver_get_beta(self._definition_fields)

    @_beta.setter
    def _beta(self, value: float) -> None:
        """Update the native beta value.

        Args:
            value: The Newmark beta parameter.
        """
        _native.dynamic_implicit_solver_set_beta(self._definition_fields, value)

    @property
    def _gamma(self) -> float:
        """Return the native gamma value.

        Returns:
            The Newmark gamma parameter.
        """
        return _native.dynamic_implicit_solver_get_gamma(self._definition_fields)

    @_gamma.setter
    def _gamma(self, value: float) -> None:
        """Update the native gamma value.

        Args:
            value: The Newmark gamma parameter.
        """
        _native.dynamic_implicit_solver_set_gamma(self._definition_fields, value)

    @property
    def maximum_iteration(self) -> int:
        """Return the native maximum_iteration value.

        Returns:
            Maximum nonlinear iterations allowed per solve increment.
        """
        return _native.dynamic_implicit_solver_get_maximum_iteration(
            self._definition_fields
        )

    @maximum_iteration.setter
    def maximum_iteration(self, value: int) -> None:
        """Update the native maximum_iteration value.

        Args:
            value: Maximum nonlinear iterations allowed per solve increment.
        """
        _native.dynamic_implicit_solver_set_maximum_iteration(
            self._definition_fields, value
        )

    @property
    def tol_error(self) -> float:
        """Return the native tol_error value.

        Returns:
            Residual tolerance for the legacy convergence criterion.
        """
        return _native.dynamic_implicit_solver_get_tol_error(self._definition_fields)

    @tol_error.setter
    def tol_error(self, value: float) -> None:
        """Update the native tol_error value.

        Args:
            value: Residual tolerance for the legacy convergence criterion.
        """
        _native.dynamic_implicit_solver_set_tol_error(self._definition_fields, value)

    @property
    def GC(self) -> torch.Tensor:
        """Return the native GC value.

        Returns:
            Independent generalized coordinates in assembly order.
        """
        return _native.dynamic_implicit_solver_get_gc(self._definition_fields)

    @GC.setter
    def GC(self, value: torch.Tensor) -> None:
        """Update the native GC value.

        Args:
            value: Independent generalized coordinates in assembly order.
        """
        _native.dynamic_implicit_solver_set_gc(self._definition_fields, value)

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
        _native.dynamic_implicit_solver_init(
            self._definition_fields, maximum_iteration, deltaT, time_end, tol_error
        )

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
        return _native.newmark_update(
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
        return self.assembly.get_potential_energy(GC=GC_now) + _native.kinetic_energy(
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
        return _native.incremental_energy(
            self.assembly.get_potential_energy(GC=GC_now),
            GC_now,
            GC_pre,
            *self.assembly.assemble_mass_matrix(GC_now),
            dt,
            self._beta,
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
        return _native.incremental_stiffness(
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
        report_gc: torch.Tensor | None = (
            self.assembly.get_GC() if GC0 is not None else None
        )
        if GC0 is None:
            GC0 = self.assembly.get_GC()
        if GV0 is None:
            GV0 = torch.zeros_like(GC0)
        with self.assembly._snapshot().tensor_assembly() as model:
            self._GC_list, self._GV_list, self._GA_list, self._time_list = (
                _native.implicit_dynamics(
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
        self.GC = self._GC_list[-1]
        return DynamicResult(
            self._GC_list,
            self._GV_list,
            self._GA_list,
            self._time_list,
            self.assembly.get_work_conditions().load_info,
            perf_counter() - started,
        )
