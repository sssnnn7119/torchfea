from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from ..._ffi import Apply, Error, Handle, Objective, call, tensor_handle, tensor_value
from ...assembly import Assembly

if TYPE_CHECKING:
    from ...controller import FEAController


@dataclass(frozen=True)
class StaticSensitivityState:
    """One CPU equilibrium, valid only during the objective callback."""

    assembly: Assembly
    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]


ApplyDesign = Callable[[Assembly, torch.Tensor], None]
ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]


def _selection(values):
    result = [values] if isinstance(values, str) else list(values)
    if len(result) != len(set(result)):
        raise ValueError("Duplicate names in selection")
    return result


class StaticSensitivityAnalyzer:
    """Adjoint analysis on the controller's latest converged steps.

    In apply_design, set parameters on the supplied CPU assembly copy using
    the values from the solve. The objective receives read-only assembly views.
    Each view expires when its callback returns. Writes to the copy leave the
    controller's parameters, caches and applied work condition unchanged even
    if a callback or assembly preparation fails.
    """

    def __init__(self, controller: FEAController):
        self._controller = controller

    def get_jacobian(
        self, steps: Sequence[str] | str, loads: Sequence[str] | str = ()
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Return displacement Jacobians keyed by step, then load."""
        steps = _selection(steps)
        if not steps:
            raise ValueError("Select at least one step")
        model = self._controller.assembly
        loads = _selection(loads) or list(model.definition.loads)
        with model._analysis():
            handle = call(
                "FEAController_get_sensitivity_analyzer",
                model._handle.owner,
            )
            blocks = call(
                "StaticSensitivityAnalyzer_get_jacobians",
                handle,
                steps,
                len(steps),
                loads,
                len(loads),
            )
            return {
                step: {
                    load: call("Jacobian_get_block", blocks, step, load)
                    for load in loads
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
        model = self._controller.assembly
        errors = []

        # Exceptions must be re-raised on the Python side of the ABI.
        @Apply
        def apply(pointer, leaf, context):
            scope = Handle("assembly", pointer, borrowed=True)
            try:
                with torch.enable_grad():
                    apply_design(
                        Assembly._view(scope, model.definition, shared_definition=True),
                        tensor_value(leaf),
                    )
                return 0
            except BaseException as error:  # noqa: BLE001 - re-raised after the C callback
                errors.append(error)
                return 5
            finally:
                scope.expire()

        @Objective
        def evaluate(pointers, count, context, out):
            scopes = []
            try:
                states = {}
                with torch.enable_grad():
                    for i in range(count):
                        state = Handle(
                            "static_sensitivity_state", pointers[i], borrowed=True
                        )
                        scopes.append(state)
                        assembly = call("StaticSensitivityState_get_assembly", state)
                        states[steps[i]] = StaticSensitivityState(
                            Assembly._view(
                                assembly,
                                model.definition,
                                readonly=True,
                                shared_definition=True,
                            ),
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

        with model._analysis():
            analyzer = call(
                "FEAController_get_sensitivity_analyzer", model._handle.owner
            )
            args = (design, apply, evaluate, None)
            try:
                if loads is None:
                    return call(
                        "StaticSensitivityAnalyzer_get_sensitivity",
                        analyzer,
                        steps,
                        len(steps),
                        *args,
                    )
                return call(
                    "StaticSensitivityAnalyzer_get_jacobian_sensitivity",
                    analyzer,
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
