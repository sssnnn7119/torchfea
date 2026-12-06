"""Static equilibrium and discrete adjoint sensitivity analysis."""

from __future__ import annotations

import ctypes as ct
import logging
from collections.abc import Callable, Iterator, MutableMapping
from contextlib import closing, contextmanager
from contextvars import ContextVar, Token
from copy import copy
from typing import TYPE_CHECKING, Any, Self

import torch

from torchfea import _native

from ...model.assembly import Assembly
from ...model.fields import Field, evaluate_field
from ..basesolver import BaseSolver
from .result import StaticResult, _ResultHandle

if TYPE_CHECKING:
    from torchfea.solver.sparse_solver import SparseSolver


logger: logging.Logger = logging.getLogger(__name__)


_result_factor: ContextVar[SparseSolver] = ContextVar("torchfea_result_factor")
"""Result factorization borrowed by a synchronous native solver call in this context."""


_StepFields = tuple[
    torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor
]
_step_fields: ContextVar[Iterator[_StepFields]] = ContextVar("torchfea_jacobian_steps")
"""Iterator over the solved states of the current Jacobian objective."""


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


def _solve_result_tangent(rhs: torch.Tensor) -> torch.Tensor:
    """Apply the result's configured sparse solver to the native right-hand side.

    Args:
        rhs: Vector or matrix of right-hand sides in reduced coordinates.

    Returns:
        Solutions in the same order and shape as the right-hand sides.
    """
    return _result_factor.get().solve(rhs)


def _adjoint_callback(operation: int, field: Any) -> Any:
    """Serve a tangent solve or a saved Jacobian state for this synchronous C ABI call."""
    return _solve_result_tangent(field) if operation == 0 else _next_jacobian_step()


class StaticImplicitSolver(BaseSolver):
    """
    Solve static equilibrium by load continuation and Newton iteration.

    Attributes:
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

    @property
    def maximum_iteration(self) -> int:
        """Return the native maximum_iteration value.

        Returns:
            Maximum nonlinear iterations allowed per solve increment.
        """
        return _native.static_implicit_solver_get_maximum_iteration(
            self._definition_fields
        )

    @maximum_iteration.setter
    def maximum_iteration(self, value: int) -> None:
        """Update the native maximum_iteration value.

        Args:
            value: Maximum nonlinear iterations allowed per solve increment.
        """
        _native.static_implicit_solver_set_maximum_iteration(
            self._definition_fields, value
        )

    @property
    def tol_error(self) -> float:
        """Return the native tol_error value.

        Returns:
            Residual tolerance for the legacy convergence criterion.
        """
        return _native.static_implicit_solver_get_tol_error(self._definition_fields)

    @tol_error.setter
    def tol_error(self, value: float) -> None:
        """Update the native tol_error value.

        Args:
            value: Residual tolerance for the legacy convergence criterion.
        """
        _native.static_implicit_solver_set_tol_error(self._definition_fields, value)

    @property
    def initial_increment(self) -> float:
        """Return the native initial_increment value.

        Returns:
            Load-factor increment attempted at the first continuation.
        """
        return _native.static_implicit_solver_get_initial_increment(
            self._definition_fields
        )

    @initial_increment.setter
    def initial_increment(self, value: float) -> None:
        """Update the native initial_increment value.

        Args:
            value: Load-factor increment attempted at the first continuation.
        """
        _native.static_implicit_solver_set_initial_increment(
            self._definition_fields, value
        )

    @property
    def maximum_increment(self) -> float:
        """Return the native maximum_increment value.

        Returns:
            Largest permitted load-factor increment.
        """
        return _native.static_implicit_solver_get_maximum_increment(
            self._definition_fields
        )

    @maximum_increment.setter
    def maximum_increment(self, value: float) -> None:
        """Update the native maximum_increment value.

        Args:
            value: Largest permitted load-factor increment.
        """
        _native.static_implicit_solver_set_maximum_increment(
            self._definition_fields, value
        )

    @property
    def minimum_increment(self) -> float:
        """Return the native minimum_increment value.

        Returns:
            Smallest permitted load-factor increment after cutback.
        """
        return _native.static_implicit_solver_get_minimum_increment(
            self._definition_fields
        )

    @minimum_increment.setter
    def minimum_increment(self, value: float) -> None:
        """Update the native minimum_increment value.

        Args:
            value: Smallest permitted load-factor increment after cutback.
        """
        _native.static_implicit_solver_set_minimum_increment(
            self._definition_fields, value
        )

    @property
    def maximum_cutbacks(self) -> int:
        """Return the native maximum_cutbacks value.

        Returns:
            Maximum number of retries with a smaller load increment.
        """
        return _native.static_implicit_solver_get_maximum_cutbacks(
            self._definition_fields
        )

    @maximum_cutbacks.setter
    def maximum_cutbacks(self, value: int) -> None:
        """Update the native maximum_cutbacks value.

        Args:
            value: Maximum number of retries with a smaller load increment.
        """
        _native.static_implicit_solver_set_maximum_cutbacks(
            self._definition_fields, value
        )

    @property
    def cutback_factor(self) -> float:
        """Return the native cutback_factor value.

        Returns:
            Multiplier applied to an increment after a failed solve.
        """
        return _native.static_implicit_solver_get_cutback_factor(
            self._definition_fields
        )

    @cutback_factor.setter
    def cutback_factor(self, value: float) -> None:
        """Update the native cutback_factor value.

        Args:
            value: Multiplier applied to an increment after a failed solve.
        """
        _native.static_implicit_solver_set_cutback_factor(
            self._definition_fields, value
        )

    @property
    def growth_factor(self) -> float:
        """Return the native growth_factor value.

        Returns:
            Multiplier for the next increment following convergence.
        """
        return _native.static_implicit_solver_get_growth_factor(self._definition_fields)

    @growth_factor.setter
    def growth_factor(self, value: float) -> None:
        """Update the native growth_factor value.

        Args:
            value: Multiplier for the next increment following convergence.
        """
        _native.static_implicit_solver_set_growth_factor(self._definition_fields, value)

    @property
    def device(self) -> str:
        """Return the native device value.

        Returns:
            Device on which the native kernels execute.
        """
        return _native.static_implicit_solver_get_device(self._definition_fields)

    @device.setter
    def device(self, value: str) -> None:
        """Update the native device value.

        Args:
            value: Device on which the native kernels execute.
        """
        _native.static_implicit_solver_set_device(self._definition_fields, value)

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
        super().__init__()
        _native.static_implicit_solver_init(
            self._definition_fields,
            maximum_iteration,
            tol_error,
            initial_increment,
            maximum_increment,
            minimum_increment,
            cutback_factor,
            growth_factor,
            maximum_cutbacks,
            device,
        )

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
            if not hasattr(solver, name):
                setattr(solver, name, value)
        return solver

    def _set_device(self, model: _native.ModelHandle) -> None:
        """
        Selects the execution device independently of the model's serialized definition.

        Args:
            model: Handle to the native model definition.
        """
        _native.check(
            _native.lib.torchfea_static_solver_set_device(
                model.ptr, str(self.device).encode()
            )
        )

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
        _native.check(
            _native.lib.torchfea_static_solver_set_options(
                self.assembly._model.ptr, self.tol_error, self.maximum_iteration
            )
        )
        controls: _native.Continuation = _native.Continuation(
            initial_increment=self.initial_increment,
            maximum_increment=self.maximum_increment,
            minimum_increment=self.minimum_increment,
            cutback_factor=self.cutback_factor,
            growth_factor=self.growth_factor,
            maximum_cutbacks=self.maximum_cutbacks,
        )
        _native.check(
            _native.lib.torchfea_static_solver_set_continuation(
                self.assembly._model.ptr, ct.byref(controls)
            )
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
        model: _native.ModelHandle = assembly._snapshot()
        ptr: ct.c_void_p = ct.c_void_p()
        initial: torch.Tensor | None = None
        if GC0 is None:
            GC0 = assembly._GC
        if GC0 is not None:
            if GC0.ndim != 1 or GC0.dtype != torch.float64:
                raise ValueError("Expected a float64 initial coordinate vector")
            initial = GC0.cpu().contiguous()
        _native.check(
            _native.lib.torchfea_static_solver_solve_equilibrium(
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
                result.GC = _native.equilibrium(snapshot, result.GC, nodes, loads)
            result.displacement = evaluate_field(
                Field.DISPLACEMENT, model, result.GC, nodes, loads
            )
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
        model: _native.ModelHandle = result._model or assembly._snapshot()
        if not result.if_factorized:
            result.factorize_stiffness_matrix(assembly)
        with model.tensor_assembly() as snapshot, _use_result_factor(result):
            return _native.named_load_jacobian(
                snapshot, result.GC, load_names, callback=_adjoint_callback
            )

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
    @_native.cpu_tensors()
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
        assembly: Assembly = self.assembly.design_copy()
        assembly.set_work_conditions(fe_result.work_conditions)
        model: _native.ModelHandle = fe_result._model or assembly._snapshot()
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
            applied_model: _native.ModelHandle = assembly._snapshot()
            self._set_device(applied_model)
            with applied_model.tensor_assembly() as applied:
                return _native.get_sensitivity(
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
    @_native.cpu_tensors()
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
            _prepare_jacobian_results(self, assembly, results, load_names, native)
            objective: torch.Tensor = compute_objective_funcs(results, assembly)
            logger.info("Computing Jacobian sensitivity for each step:")
            logger.info(" -Step 0/%d sensitivity computed.\r", len(results))
            with closing(self._jacobian_steps(results, load_names, assembly)) as steps:
                token: Token = _step_fields.set(steps)
                try:
                    sensitivity: torch.Tensor = (
                        _native.get_jacobian_sensitivity_multistep(
                            objective, design, len(results), callback=_adjoint_callback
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
                _detach_graph(assembly, None)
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
            fields = _jacobian_step_fields(assembly, result, load_names, native)
            with _use_result_factor(result):
                yield fields
            logger.info(" -Step %d/%d sensitivity computed.", step, len(results))

    # endregion

    # region solve iteration


def _detach_graph(obj: object, visited: set[int] | None, /) -> None:
    """Detach tensors reachable through live callback objects.

    Args:
        obj: Python object whose fields are being visited.
        visited: Object identities already visited during this traversal.
    """
    from ...interfaces import Serializable
    from ...model.loads import BaseLoad

    seen = set() if visited is None else visited
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, BaseLoad):
        obj.parameters = obj.parameters.detach()
    if isinstance(obj, (MutableMapping, list)):
        for k in list(obj) if isinstance(obj, MutableMapping) else range(len(obj)):
            v = obj[k]
            if isinstance(v, torch.Tensor):
                obj[k] = v.detach()
            else:
                _detach_graph(v, seen)
    elif isinstance(obj, tuple):
        for v in obj:
            _detach_graph(v, seen)
    elif hasattr(obj, "__dict__"):
        for k in (
            obj._attribute_names() if isinstance(obj, Serializable) else list(vars(obj))
        ):
            v = getattr(obj, k, None)
            if isinstance(v, torch.Tensor):
                setattr(obj, k, v.detach())
            else:
                _detach_graph(v, seen)


def _prepare_jacobian_results(
    solver: StaticImplicitSolver,
    assembly: object,
    results: list,
    names: list[str],
    native: bool,
    /,
) -> None:
    """Restore the working conditions, factors and leaves of a multi-step objective.

    Args:
        solver: Sparse or static solver that owns this operation.
        assembly: Assembly supplying the model and working conditions.
        results: Saved equilibria in objective order.
        names: Requested registry keys in evaluation order.
        native: Use the native assembly view for this result.
    """
    for result in results:
        assembly.set_work_conditions(result.work_conditions)
        if not result.if_factorized:
            result.factorize_stiffness_matrix(assembly)
        blocks = result.jacobian
        if not blocks.keys() >= set(names):
            blocks = solver.get_jacobian(result, names)
        result.jacobian = {
            k: v.detach().clone().requires_grad_(True) for k, v in blocks.items()
        }
        result.GC = result.GC.detach().clone().requires_grad_(True)
        if native:
            result.displacement = assembly.displacement(result.GC)


def _jacobian_step_fields(
    assembly: object, result: object, names: list[str], native: bool, /
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect load views and residual graphs for one adjoint step.

    Args:
        assembly: Assembly supplying the model and working conditions.
        result: Saved equilibrium and its factorization.
        names: Requested registry keys in evaluation order.
        native: Use the native assembly view for this result.

    Returns:
        Coordinates, Jacobian blocks, load leaf and both residual graphs.
    """
    assembly.set_work_conditions(result.work_conditions)
    columns = [result.jacobian[n] for n in names]
    bindings = [assembly.get_load(n) if native else assembly._loads[n] for n in names]
    loads, views = _native.adjoint_load_views(
        [b.parameters if native else b._parameters for b in bindings], result.GC
    )
    equilibrium = assembly.assemble_force(GC=result.GC)
    for load, view in zip(bindings, views):
        if native:
            load.parameters = view
        else:
            load._parameters = view
    return result.GC, columns, loads, equilibrium, assembly.assemble_force(GC=result.GC)
