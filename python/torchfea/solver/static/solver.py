"""Static equilibrium and discrete adjoint sensitivity analysis."""

from __future__ import annotations

import ctypes as ct
import logging
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar, Token
from copy import copy
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch

from ..._native import Continuation, check, cpu_tensors, lib
from ...model.assembly import Assembly
from ...model.fields import Field, evaluate_field
from ...model.loads import BodyForce
from ..basesolver import BaseSolver
from .result import StaticResult, _ResultHandle

if TYPE_CHECKING:
    from torchfea._native import ModelHandle
    from torchfea.model.loads.base import BaseLoad
    from torchfea.solver.sparse_solver import SparseSolver


logger: logging.Logger = logging.getLogger(__name__)


_result_factor: ContextVar[SparseSolver] = ContextVar("torchfea_result_factor")
"""Result factorization borrowed by a synchronous native solver call in this context."""


_StepFields = tuple[
    torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor
]
_step_fields: ContextVar[Iterator[_StepFields]] = ContextVar("torchfea_jacobian_steps")
"""Iterator over the solved states of the current Jacobian objective."""


@torch.library.impl("torchfea::_next_jacobian_step", "CompositeImplicitAutograd")
def _next_jacobian_step() -> _StepFields:
    """Restore the next saved state for the native multi-step adjoint.

    Returns:
        Coordinates, Jacobian blocks, load parameters and the two residual graphs.
    """
    return next(_step_fields.get())


@contextmanager
def _use_result_factor(result: StaticResult) -> Iterator[None]:
    """Make a saved factorization available to the native solver for this call.

    Args:
        result: Equilibrium result with a factorized stiffness matrix.

    Yields:
        Control to the native Jacobian or adjoint calculation.
    """
    if result.K_solver is None:
        raise RuntimeError("The result needs a factorized stiffness matrix")
    token: Token = _result_factor.set(result.K_solver)
    try:
        yield
    finally:
        _result_factor.reset(token)


@torch.library.impl("torchfea::_solve_result_tangent", "CompositeImplicitAutograd")
def _solve_result_tangent(rhs: torch.Tensor) -> torch.Tensor:
    """Apply the result's configured sparse solver to the native right-hand side.

    Args:
        rhs: Vector or matrix of right-hand sides in reduced coordinates.

    Returns:
        Solutions in the same order and shape as the right-hand sides.
    """
    return _result_factor.get().solve(rhs)


class StaticImplicitSolver(BaseSolver):
    """
    Solve static equilibrium by load continuation and Newton iteration.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
        device: Device on which the native kernels execute.
        maximum_iteration: Maximum nonlinear iterations allowed per solve increment.
        tol_error: Residual tolerance for the legacy convergence criterion.
        initial_increment: Load-factor increment attempted at the first continuation
            step.
        maximum_increment: Largest permitted load-factor increment.
        minimum_increment: Smallest permitted load-factor increment after cutback.
        cutback_factor: Multiplier applied to an increment after a failed solve.
        growth_factor: Multiplier for the next increment following convergence.
        maximum_cutbacks: Maximum number of retries with a smaller load increment.
        assembly: Assembly providing the model geometry and registered objects.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = ["device"]

    def __init__(
        self,
        maximum_iteration: int = 10000,
        tol_error: float = 1e-5,
        initial_increment: float = 1.0,
        maximum_increment: float = 1.0,
        minimum_increment: float = 1e-4,
        cutback_factor: float = 0.5,
        growth_factor: float = 1.5,
        maximum_cutbacks: int = 12,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        """
        Selects the native compute device. Model inputs, callbacks and results use CPU tensors.

        Args:
            maximum_iteration: Maximum nonlinear iterations allowed per solve
                increment.
            tol_error: Residual tolerance for the legacy convergence criterion.
            initial_increment: Load-factor increment attempted at the first
                continuation step.
            maximum_increment: Largest permitted load-factor increment.
            minimum_increment: Smallest permitted load-factor increment after
                cutback.
            cutback_factor: Multiplier applied to an increment after a failed solve.
            growth_factor: Multiplier for the next increment following convergence.
            maximum_cutbacks: Maximum number of retries with a smaller load
                increment.
            device: Device on which the native kernels execute.
        """
        self.device: str = str(torch.device(device))
        self.maximum_iteration: int = maximum_iteration
        self.tol_error: float = tol_error
        if (
            not 0 < initial_increment <= 1
            or not 0 < minimum_increment <= maximum_increment <= 1
        ):
            raise ValueError("Invalid load increment limits")
        if not 0 < cutback_factor < 1 or growth_factor < 1 or maximum_cutbacks < 0:
            raise ValueError("Invalid load cutback or growth controls")
        self.initial_increment: float = initial_increment
        self.maximum_increment: float = maximum_increment
        self.minimum_increment: float = minimum_increment
        self.cutback_factor: float = cutback_factor
        self.growth_factor: float = growth_factor
        self.maximum_cutbacks: int = maximum_cutbacks
        self.assembly: Assembly | None = None

    @classmethod
    def _deserialize(cls, data: tuple[Any, Any]) -> Self:
        """
        Deserialize a solver and migrate archives without continuation fields.

        Args:
            data: Data to parse or restore in the current record.

        Returns:
            An instance of this class with the requested state.
        """
        solver: Self = super()._deserialize(data)
        solver.device = "cpu"
        defaults: dict[str, Any] = {
            "initial_increment": 1.0,
            "maximum_increment": 1.0,
            "minimum_increment": 1e-4,
            "cutback_factor": 0.5,
            "growth_factor": 1.5,
            "maximum_cutbacks": 12,
        }
        for name, value in defaults.items():
            if name not in solver.__dict__:
                setattr(solver, name, value)
        return solver

    def _set_device(self, model: ModelHandle) -> None:
        """
        Selects the execution device independently of the model's serialized definition.

        Args:
            model: Handle to the native model definition.
        """
        check(lib.torchfea_set_solver_device(model.ptr, str(self.device).encode()))

    def _configure(self) -> Assembly:
        """
        Transfers the solver settings and returns the bound assembly.

        Returns:
            Configure.
        """
        if self.assembly is None:
            raise ValueError("Assign this solver to an FEAController before solving")
        self.assembly._ensure_model()
        self._set_device(self.assembly._model)
        check(
            lib.torchfea_set_solver_options(
                self.assembly._model.ptr, self.tol_error, self.maximum_iteration
            )
        )
        controls: Continuation = Continuation(
            *(getattr(self, name) for name, _ in Continuation._fields_)
        )
        check(
            lib.torchfea_set_continuation(self.assembly._model.ptr, ct.byref(controls))
        )
        return self.assembly

    def solve(
        self,
        GC0: torch.Tensor | None = None,
        need_jacobian: bool = False,
        *,
        tolerance: float | None = None,
    ) -> StaticResult:
        """
        Solves from GC0. An explicit tolerance requests strict residual convergence.

        Args:
            GC0: Initial generalized coordinates.
            need_jacobian: Whether to compute equilibrium derivatives with respect to the active loads.
            tolerance: Explicit residual tolerance for strict convergence.

        Returns:
            Saved equilibrium and its convergence diagnostics.
        """
        assembly: Assembly = self._configure()
        nodes: torch.Tensor
        loads: torch.Tensor
        nodes, loads = assembly._variables()
        model: ModelHandle = assembly._snapshot()
        ptr: ct.c_void_p = ct.c_void_p()
        initial: torch.Tensor | None = None
        if GC0 is None and assembly._authored:
            GC0 = assembly._GC
        if GC0 is not None:
            if GC0.ndim != 1 or GC0.dtype != torch.float64:
                raise ValueError("Expected a float64 initial coordinate vector")
            initial = GC0.cpu().contiguous()
        check(
            lib.torchfea_solve_equilibrium(
                model.ptr,
                initial.data_ptr() if initial is not None else None,
                initial.numel() if initial is not None else 0,
                None if tolerance is None else ct.byref(ct.c_double(tolerance)),
                ct.byref(ptr),
            )
        )
        result: StaticResult = StaticResult._from_native(_ResultHandle(ptr))
        result._model, result._owner = model, assembly
        if (
            result.converged
            and torch.is_grad_enabled()
            and (nodes.requires_grad or loads.requires_grad)
        ):
            with model.tensor_assembly() as snapshot:
                result.GC = torch.ops.torchfea.equilibrium(
                    snapshot, result.GC, nodes, loads
                )
            result.displacement = evaluate_field(
                Field.DISPLACEMENT, model, result.GC, nodes, loads
            )
        if assembly._authored:
            assembly._initial_coordinates = result.GC.detach().clone()
            assembly._RGC = assembly._GC2RGC(assembly._initial_coordinates)
            result.work_conditions = assembly.get_work_conditions()
        if need_jacobian:
            result.jacobian = self.get_jacobian(result)
        return result

    def get_jacobian(
        self, result: StaticResult, load_names: list[str] | None = None
    ) -> dict[str, torch.Tensor]:
        """
        Computes dGC/dp at the saved work conditions, grouped by load name.

        Args:
            result: Saved equilibrium state.
            load_names: Registered loads in the requested Jacobian column order.

        Returns:
            DGC/dp at the saved work conditions, grouped by load name.
        """
        assembly: Assembly = self._configure()
        if result._owner is not None and result._owner is not assembly:
            raise ValueError("The result belongs to a different model")
        assembly.set_work_conditions(result.work_conditions)
        load_info: dict[str, torch.Tensor] = assembly.get_work_conditions().load_info
        names: list[str] = list(load_info)
        selected: list[str] = names if load_names is None else load_names
        ranges: dict[str, range] = {}
        offset: int = 0
        for name in names:
            count: int = load_info[name].numel()
            ranges[name] = range(offset, offset + count)
            offset += count
        columns: list[int] = [col for name in selected for col in ranges[name]]
        model: ModelHandle = result._model or assembly._snapshot()
        if not result.if_factorized:
            result.factorize_stiffness_matrix(assembly)
        with model.tensor_assembly() as snapshot, _use_result_factor(result):
            jacobian: torch.Tensor = torch.ops.torchfea.get_jacobian.factorized(
                snapshot, result.GC, columns
            )
        widths: list[int] = [len(ranges[name]) for name in selected]
        return dict(zip(selected, jacobian.split(widths, dim=1)))

    def get_total_energy(self, GC_now: torch.Tensor) -> torch.Tensor:
        """
        Evaluates the total potential on the current assembly.

        Args:
            GC_now: Current independent generalized coordinates.

        Returns:
            Total potential on the current assembly.
        """
        return self._configure()._total_Potential_Energy(GC=GC_now)

    def get_stiffness_matrix(
        self, GC_now: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns the assembled residual and sparse tangent in reduced coordinates.

        Args:
            GC_now: Current independent generalized coordinates.

        Returns:
            Reduced residual, sparse tangent indices and tangent values.
        """
        return self._configure().assemble_Stiffness_Matrix(GC=GC_now)

    @torch.enable_grad()
    @cpu_tensors()
    def get_sensitivity(
        self,
        fe_result: StaticResult,
        design_vars: torch.Tensor,
        apply_func: Callable[[Assembly, torch.Tensor], None],
        compute_objective_func: Callable[[StaticResult, Assembly], torch.Tensor],
    ) -> torch.Tensor:
        """
        Differentiates J(GC, design) subject to the assembled equilibrium R(GC, design) = 0.

        apply_func(assembly, design) binds differentiable model data at the solved design.
        compute_objective_func(result, assembly) returns a scalar depending on the equilibrium.

        Args:
            fe_result: Equilibrium state at which to evaluate the derivative.
            design_vars: Design tensor with respect to which the objective is
                differentiated.
            apply_func: Callback that applies the design tensor to the assembly.
            compute_objective_func: Callback that evaluates a scalar objective from
                the result and assembly.

        Returns:
            Total derivative of the scalar objective with respect to the design
            tensor.
        """
        if self.assembly is None or (
            fe_result._owner is not None and fe_result._owner is not self.assembly
        ):
            raise ValueError("The result belongs to a different model")

        # Restore the solved work conditions before factorizing, including for archive replay.
        if self.assembly._authored:
            assembly: Assembly = self.assembly.design_copy()
            assembly.set_work_conditions(fe_result.work_conditions)
            model: ModelHandle | None = fe_result._model or assembly._snapshot()
        elif fe_result._model is None:
            assembly = Assembly(self.assembly._snapshot())
            assembly.set_work_conditions(fe_result.work_conditions)
            model = assembly._model
        else:
            model = fe_result._model
            assembly = Assembly(model.clone())
        if fe_result._model is None:
            self._set_device(model)
        result: StaticResult = copy(fe_result)
        result.GC = fe_result.GC.detach().clone().requires_grad_(True)
        design: torch.Tensor = (
            design_vars.detach().to(device="cpu", copy=True).requires_grad_(True)
        )

        with model.tensor_assembly() as equilibrium:
            apply_func(assembly, design)
            result.displacement = assembly.displacement(result.GC)
            objective: torch.Tensor = compute_objective_func(result, assembly)
            applied_model: ModelHandle = assembly._snapshot()
            self._set_device(applied_model)
            with applied_model.tensor_assembly() as applied:
                return torch.ops.torchfea.get_sensitivity(
                    equilibrium,
                    applied,
                    result.GC,
                    design,
                    objective,
                    *assembly._variables(),
                )

    def get_jacobian_sensitivity(
        self,
        fe_result: StaticResult,
        design_vars: torch.Tensor,
        load_names: list[str],
        apply_func: Callable[[Assembly, torch.Tensor], None],
        compute_objective_func: Callable[[StaticResult, Assembly], torch.Tensor],
    ) -> torch.Tensor:
        """
        Differentiates an objective of one equilibrium and its load Jacobian.

        Args:
            fe_result: Equilibrium state at which to evaluate the derivative.
            design_vars: Design tensor with respect to which the objective is
                differentiated.
            load_names: Registered loads in the requested Jacobian column order.
            apply_func: Callback that applies the design tensor to the assembly.
            compute_objective_func: Callback that evaluates a scalar objective from
                the result and assembly.

        Returns:
            Design derivative including the objective's dependence on the load
            Jacobian.
        """
        return self.get_jacobian_sensitivity_multistep(
            [fe_result],
            design_vars,
            load_names,
            apply_func,
            lambda results, assembly: compute_objective_func(results[0], assembly),
        )

    @torch.enable_grad()
    @cpu_tensors()
    def get_jacobian_sensitivity_multistep(
        self,
        fe_results: list[StaticResult],
        design_vars: torch.Tensor,
        load_names: list[str],
        apply_func: Callable[[Assembly, torch.Tensor], None],
        compute_objective_funcs: Callable[[list[StaticResult], Assembly], torch.Tensor],
    ) -> torch.Tensor:
        """
        Applies the load-Jacobian adjoint at each result's saved working conditions.

        Args:
            fe_results: Equilibria in the order expected by the objective callback.
            design_vars: Design tensor with respect to which the objective is
                differentiated.
            load_names: Registered loads in the requested Jacobian column order.
            apply_func: Callback that applies the design tensor to the assembly.
            compute_objective_funcs: Callback that evaluates the joint objective
                from the ordered results and assembly.

        Returns:
            Design derivative accumulated across all supplied equilibria.
        """
        assembly: Assembly | None = self.assembly
        if assembly is None:
            raise ValueError("Assign an assembly before computing sensitivity")
        native: bool = isinstance(assembly, Assembly)
        if native:
            for result in fe_results:
                if result._owner is not None and result._owner is not assembly:
                    raise ValueError("The result belongs to a different model")
            assembly = assembly.design_copy()
        design: torch.Tensor = (
            design_vars.detach().to(device="cpu", copy=True).requires_grad_(True)
        )
        apply_func(assembly, design)
        if not native:
            assembly.initialize()
        results: list[StaticResult] = [copy(result) for result in fe_results]
        try:
            for result in results:
                assembly.set_work_conditions(result.work_conditions)
                if not result.if_factorized:
                    result.factorize_stiffness_matrix(assembly)
                blocks: dict[str, torch.Tensor] = result.jacobian
                if not blocks.keys() >= set(load_names):
                    blocks = self.get_jacobian(result, load_names)
                result.jacobian = {
                    key: value.detach().clone().requires_grad_(True)
                    for key, value in blocks.items()
                }
                result.GC = result.GC.detach().clone().requires_grad_(True)
                if native:
                    result.displacement = assembly.displacement(result.GC)

            objective: torch.Tensor = compute_objective_funcs(results, assembly)
            logger.info("Computing Jacobian sensitivity for each step:")
            logger.info(" -Step 0/%d sensitivity computed.\r", len(results))
            with closing(self._jacobian_steps(results, load_names, assembly)) as steps:
                token: Token = _step_fields.set(steps)
                try:
                    sensitivity: torch.Tensor = (
                        torch.ops.torchfea.get_jacobian_sensitivity_multistep(
                            objective, design, len(results)
                        )
                    )
                    # Resume the final yield to release its factors and report completion.
                    next(steps, None)
                finally:
                    _step_fields.reset(token)
        finally:
            for result in results:
                result.remove_stored_factorization()
            if not native:
                self._detach_recursive(assembly)
        logger.info("All steps sensitivity computation completed.")
        return sensitivity

    @staticmethod
    def _jacobian_steps(
        results: list[StaticResult], load_names: list[str], assembly: Assembly
    ) -> Iterator[_StepFields]:
        """Restore the assembly and lend each result's factors for one native adjoint.

        Args:
            results: Differentiable copies of the solved equilibrium states.
            load_names: Load names in objective column order.
            assembly: Model with the design callback applied.

        Yields:
            Coordinates, Jacobian blocks, independent loads and residuals before and after load substitution.
        """
        native: bool = isinstance(assembly, Assembly)
        for step, result in enumerate(results, start=1):
            assembly.set_work_conditions(result.work_conditions)
            columns: list[torch.Tensor] = [result.jacobian[name] for name in load_names]
            if native:
                parameters: list[torch.Tensor] = [
                    assembly.get_load(name)._parameters.reshape(-1)
                    for name in load_names
                ]
            else:
                parameters = [
                    assembly._loads[name]._parameters.flatten() for name in load_names
                ]
            loads: torch.Tensor = (
                (torch.cat(parameters) if parameters else result.GC.new_empty(0))
                .detach()
                .requires_grad_(True)
            )
            equilibrium_residual: torch.Tensor = assembly.assemble_force(GC=result.GC)
            offset: int = 0
            for name, parameter in zip(load_names, parameters):
                value: torch.Tensor = loads.narrow(0, offset, parameter.numel())
                if native:
                    load: BaseLoad = assembly.get_load(name)
                    if not isinstance(load, BodyForce):
                        load._parameters = value
                else:
                    assembly._loads[name]._parameters = value.reshape_as(
                        assembly._loads[name]._parameters
                    )
                offset += parameter.numel()
            residual: torch.Tensor = assembly.assemble_force(GC=result.GC)
            with _use_result_factor(result):
                yield result.GC, columns, loads, equilibrium_residual, residual
            logger.info(" -Step %d/%d sensitivity computed.", step, len(results))

    @classmethod
    def _detach_recursive(cls, obj: object, visited: set | None = None) -> None:
        """
        Recursively detach tensors to clean up the computation graph.

        For mutable containers (list, dict, objects), replaces tensors with detached versions.
        This avoids inplace detach_() errors on views.

        Args:
            obj: Object being inspected or serialized.
            visited: Identities already visited while traversing the object graph.
        """
        if visited is None:
            visited = set()

        obj_id: int = id(obj)
        if obj_id in visited:
            return
        visited.add(obj_id)

        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, torch.Tensor):
                    obj[k] = v.detach()
                else:
                    cls._detach_recursive(v, visited)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, torch.Tensor):
                    obj[i] = v.detach()
                else:
                    cls._detach_recursive(v, visited)
        elif isinstance(obj, tuple):
            for v in obj:
                cls._detach_recursive(v, visited)
        elif hasattr(obj, "__dict__"):
            # Iterate over a copy of items to avoid modification issues
            for k, v in list(obj.__dict__.items()):
                if k.startswith("__"):
                    continue
                if isinstance(v, torch.Tensor):
                    setattr(obj, k, v.detach())
                else:
                    cls._detach_recursive(v, visited)

    # endregion

    # region solve iteration
