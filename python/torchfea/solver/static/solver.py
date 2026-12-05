"""Static equilibrium and discrete adjoint sensitivity analysis."""

import ctypes as ct
from collections.abc import Callable
from copy import copy

import torch

from ..._native import check, lib
from ...model.assembly import Assembly
from ...model.fields import Field, evaluate_field
from .result import StaticResult, _ResultHandle


class StaticImplicitSolver:
    def __init__(self, maximum_iteration=10000, tol_error=1e-5):
        """Configures the native Newton iteration limit and residual tolerance."""
        self.maximum_iteration = maximum_iteration
        self.tol_error = tol_error
        self.assembly: Assembly | None = None

    def _configure(self) -> Assembly:
        """Transfers the solver settings and returns the bound assembly."""
        if self.assembly is None:
            raise ValueError("Assign this solver to an FEAController before solving")
        check(
            lib.torchfea_set_solver_options(
                self.assembly._model.ptr, self.tol_error, self.maximum_iteration
            )
        )
        return self.assembly

    def solve(
        self, pressures: torch.Tensor | None = None, tolerance: float | None = None
    ) -> StaticResult:
        """Solves the registered loads and returns the native equilibrium as a StaticResult."""
        assembly = self._configure()
        nodes, loads = assembly._variables()
        if pressures is not None:
            if (
                pressures.device.type != "cpu"
                or pressures.dtype != torch.float64
                or not pressures.numel()
            ):
                raise ValueError("Expected a nonempty CPU float64 load tensor")
            loads = pressures.reshape(-1)
        model = assembly._snapshot(loads)
        ptr = ct.c_void_p()
        check(
            lib.torchfea_solve(
                model.ptr,
                None,
                0,
                self.tol_error if tolerance is None else tolerance,
                None,
                ct.byref(ptr),
            )
        )
        result = StaticResult(_ResultHandle(ptr))
        result._model, result._owner = model, assembly._model
        if torch.is_grad_enabled() and (nodes.requires_grad or loads.requires_grad):
            with model.tensor_assembly() as snapshot:
                result.GC = torch.ops.torchfea.equilibrium(
                    snapshot, result.GC, nodes, loads
                )
            result.displacement = evaluate_field(
                Field.DISPLACEMENT, model, result.GC, nodes, loads
            )
        return result

    @torch.enable_grad()
    def get_sensitivity(
        self,
        fe_result: StaticResult,
        design_vars: torch.Tensor,
        apply_func: Callable[[Assembly, torch.Tensor], None],
        compute_objective_func: Callable[[StaticResult, Assembly], torch.Tensor],
    ) -> torch.Tensor:
        """Differentiates J(GC, design) subject to the assembled equilibrium R(GC, design) = 0.

        apply_func(assembly, design) binds differentiable model data at the solved design.
        compute_objective_func(result, assembly) returns a scalar depending on the equilibrium.
        """
        if self.assembly is None or (
            fe_result._owner is not None
            and fe_result._owner is not self.assembly._model
        ):
            raise ValueError("The result belongs to a different model")

        # Restore the solved work conditions before factorizing, including for archive replay.
        if fe_result._model is None:
            assembly = Assembly(self.assembly._snapshot())
            assembly.set_work_conditions(fe_result.work_conditions)
            model = assembly._model
        else:
            model = fe_result._model
            assembly = Assembly(model.clone())
        result = copy(fe_result)
        result.GC = fe_result.GC.detach().clone().requires_grad_(True)
        design = design_vars.detach().clone().requires_grad_(True)

        with model.tensor_assembly() as equilibrium:
            apply_func(assembly, design)
            result.displacement = assembly.displacement(result.GC)
            objective = compute_objective_func(result, assembly)
            with assembly._model.tensor_assembly() as applied:
                return torch.ops.torchfea.get_sensitivity(
                    equilibrium,
                    applied,
                    result.GC,
                    design,
                    objective,
                    *assembly._variables(),
                )
