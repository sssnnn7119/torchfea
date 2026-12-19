"""Static sensitivity analysis from model definitions and saved equilibria."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import torch

from ._ffi import Apply, Error, Handle, Objective, call, tensor_handle, tensor_value
from .assembly import Assembly, AssemblyDefinition
from .solver.static import StaticResult


def is_available() -> bool:
    """Return whether the native library includes static sensitivity analysis."""
    return bool(call("StaticSensitivityAnalyzer_is_available"))


@dataclass(frozen=True)
class StaticSensitivityState:
    """One CPU equilibrium, valid only during the objective callback."""

    _apply: Callable[[], Assembly]
    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]

    def apply(self) -> Assembly:
        """Select this state's loads on the assembly shared by all callback states."""
        return self._apply()


ApplyDesign = Callable[[AssemblyDefinition, torch.Tensor], None]
ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]


def _selection(values):
    result = [values] if isinstance(values, str) else list(values)
    if len(result) != len(set(result)):
        raise ValueError("Duplicate names in selection")
    return result


class StaticSensitivityAnalyzer:
    """Rebuild CPU assemblies from a definition and independent equilibrium results.

    The design callback edits a temporary definition at the solved parameter
    values. Calling state.apply() selects that state's loads on one read-only
    assembly view. The view expires when the objective returns.
    """

    def __init__(
        self, definition: AssemblyDefinition, results: Sequence[StaticResult]
    ) -> None:
        self._handle = call("create_StaticSensitivityAnalyzer", definition._native())
        for result in results:
            call("StaticSensitivityAnalyzer_add_result", self._handle, result._handle)
        self._loads = tuple(definition.loads)

    def get_jacobian(
        self, steps: Sequence[str] | str, loads: Sequence[str] | str = ()
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Return displacement Jacobians keyed by step, then load."""
        steps = _selection(steps)
        if not steps:
            raise ValueError("Select at least one step")
        loads = _selection(loads) or self._loads
        blocks = call(
            "StaticSensitivityAnalyzer_get_jacobians",
            self._handle,
            steps,
            len(steps),
            loads,
            len(loads),
        )
        return {
            step: {
                load: call("Jacobian_get_block", blocks, step, load) for load in loads
            }
            for step in steps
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
        definition = None
        errors = []

        # Exceptions must be re-raised on the Python side of the ABI.
        @Apply
        def apply(pointer, leaf, context):
            nonlocal definition
            scope = Handle("assembly_definition", pointer, borrowed=True)
            try:
                with torch.enable_grad():
                    definition = AssemblyDefinition._read(scope)
                    apply_design(definition, tensor_value(leaf))
                    call("AssemblyDefinition_assign", scope, definition._native())
                return 0
            except BaseException as error:  # noqa: BLE001 - re-raised after the C callback
                errors.append(error)
                return 5
            finally:
                scope.expire()

        @Objective
        def evaluate(pointers, count, context, out):
            scopes = []
            assembly = None

            def select_assembly(state):
                """Apply the selected loads only when the objective needs the assembly."""
                nonlocal assembly
                handle = call("StaticSensitivityState_apply", state)
                if assembly is None:
                    assembly = Assembly._view(handle, definition, readonly=True)
                return assembly

            try:
                states = {}
                with torch.enable_grad():
                    for i in range(count):
                        state = Handle(
                            "static_sensitivity_state", pointers[i], borrowed=True
                        )
                        scopes.append(state)
                        states[steps[i]] = StaticSensitivityState(
                            partial(select_assembly, state),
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

        args = (design, apply, evaluate, None)
        try:
            if loads is None:
                return call(
                    "StaticSensitivityAnalyzer_get_sensitivity",
                    self._handle,
                    steps,
                    len(steps),
                    *args,
                )
            return call(
                "StaticSensitivityAnalyzer_get_jacobian_sensitivity",
                self._handle,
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
