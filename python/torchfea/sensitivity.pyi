from collections.abc import Callable, Mapping, Sequence

import torch

from .assembly import Assembly, AssemblyDefinition
from .solver.static import StaticResult

def is_available() -> bool: ...

class StaticSensitivityState:
    """One CPU equilibrium, valid only during the objective callback."""

    def apply(self) -> Assembly:
        """Select this state's loads on the assembly shared by all callback states."""

    gc: torch.Tensor
    jacobian: dict[str, torch.Tensor]

type ApplyDesign = Callable[[AssemblyDefinition, torch.Tensor], None]

type ObjectiveFunction = Callable[[dict[str, StaticSensitivityState]], torch.Tensor]

class StaticSensitivityAnalyzer:
    """Rebuild CPU assemblies from a definition and independent equilibrium results.

    The design callback edits a temporary definition at the solved parameter
    values. Calling state.apply() selects that state's loads on one read-only
    assembly view. The view expires when the objective returns.
    """

    def __init__(
        self, definition: AssemblyDefinition, results: Sequence[StaticResult]
    ) -> None: ...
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
        loads: Sequence[str] | str | Mapping[str, Mapping[str, Sequence[int]]],
        design: torch.Tensor,
        apply_design: ApplyDesign,
        objective: ObjectiveFunction,
    ) -> torch.Tensor: ...
