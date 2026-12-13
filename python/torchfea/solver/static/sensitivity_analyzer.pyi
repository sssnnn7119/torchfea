from collections.abc import Callable, Sequence

import torch

from ...assembly import Assembly, AssemblyRuntime
from ...controller import FEAController

class StaticSensitivityState:
    """One equilibrium, valid only during the objective callback."""

    runtime: AssemblyRuntime
    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]
    def __init__(
        self,
        runtime: AssemblyRuntime,
        gc: torch.Tensor,
        jacobian: dict[str, torch.Tensor],
    ) -> None: ...

type ApplyDesign = Callable[[Assembly, torch.Tensor], None]

type ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]

class StaticSensitivityAnalyzer:
    """Adjoint analysis on the controller's latest converged steps."""
    def __init__(self, controller: FEAController) -> None: ...
    def get_jacobian(
        self, steps: Sequence[str] | str, loads: Sequence[str] | str = ()
    ) -> dict[str, dict[str, torch.Tensor]]: ...
    def get_sensitivity(
        self,
        steps: Sequence[str] | str,
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor: ...
    def get_jacobian_sensitivity(
        self,
        steps: Sequence[str] | str,
        loads: Sequence[str] | str,
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor: ...
