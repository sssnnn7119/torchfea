from collections.abc import Callable, Sequence

import torch

from ...assembly import Assembly
from ...controller import FEAController

class StaticSensitivityState:
    """One CPU equilibrium, valid only during the objective callback."""

    assembly: Assembly
    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]
    def __init__(
        self,
        assembly: Assembly,
        gc: torch.Tensor,
        jacobian: dict[str, torch.Tensor],
    ) -> None: ...

type ApplyDesign = Callable[[Assembly, torch.Tensor], None]

type ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]

class StaticSensitivityAnalyzer:
    """Adjoint analysis on the controller's latest converged steps.

    In apply_design, set parameters on the supplied CPU assembly copy using
    the values from the solve. The objective receives read-only assembly views.
    Each view expires when its callback returns. Writes to the copy leave the
    controller's parameters, caches and applied work condition unchanged even
    if a callback or assembly preparation fails.
    """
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
