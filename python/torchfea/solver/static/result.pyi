import os
from typing import Never

import torch

from ...assembly import WorkCondition

class StaticResult:
    """Owned snapshot of the last accepted state. Skipped steps have no GC."""

    name: str
    model_hash: str
    factor: float
    converged: bool
    backend: str
    execution_device: torch.device
    def __init__(self, handle: Never) -> None: ...
    @property
    def gc(self) -> torch.Tensor | None: ...
    @property
    def GC(self) -> torch.Tensor | None: ...
    @property
    def work_condition(self) -> WorkCondition: ...
    @property
    def accepted_condition(self) -> WorkCondition | None: ...
    def save(self, path: str | os.PathLike[str]) -> None: ...
    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StaticResult: ...
