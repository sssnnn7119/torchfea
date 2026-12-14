import os
from collections.abc import Sequence

import torch

from .assembly import Assembly, AssemblyDefinition
from .component import Device
from .solver import (
    StaticImplicitSolver,
    StaticOptions,
    StaticResult,
    StaticSensitivityAnalyzer,
)

class FEAController:
    """Edit definition and solver, then solve to create a new working tree."""

    definition: AssemblyDefinition
    solver: StaticImplicitSolver
    def __init__(
        self,
        definition: AssemblyDefinition | None = None,
        options: StaticOptions | None = None,
    ) -> None: ...
    @property
    def assembly(self) -> Assembly: ...
    @property
    def sensitivity_analyzer(self) -> StaticSensitivityAnalyzer: ...
    def get_assembly(self) -> Assembly: ...
    def has_assembly(self) -> bool: ...
    def get_definition(self) -> AssemblyDefinition: ...
    def get_solver(self) -> StaticImplicitSolver: ...
    def set_solver(self, solver: StaticImplicitSolver) -> None: ...
    def get_sensitivity_analyzer(self) -> StaticSensitivityAnalyzer: ...
    def initialize(self) -> Assembly: ...
    def solve(
        self, gc0: torch.Tensor | dict[str, torch.Tensor] | None = None
    ) -> list[StaticResult]: ...
    def save_model(self, path: str | os.PathLike[str]) -> None: ...
    @classmethod
    def load_model(
        cls, path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
    ) -> FEAController: ...

def load_model(
    path: str | os.PathLike[str], devices: Sequence[Device] | Device = ()
) -> FEAController: ...
