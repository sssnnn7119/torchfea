from __future__ import annotations

import os

import torch

from ..._ffi import Handle, call
from ...assembly import WorkCondition


class StaticResult:
    """Owned snapshot of the last accepted state. Skipped steps have no GC."""

    def __init__(self, handle: Handle):
        self._handle = handle
        info = call("StaticResult_get_info", handle)
        self.name = info.name.decode()
        self.model_hash = call("StaticResult_get_model_hash", handle)
        self.factor = info.factor
        self.converged = bool(info.converged)
        self.backend = info.backend.decode()
        self.execution_device = torch.device(info.execution_device.decode())
        self._has_gc = bool(info.has_gc)

    @property
    def gc(self) -> torch.Tensor | None:
        return call("StaticResult_get_gc", self._handle) if self._has_gc else None

    @property
    def GC(self) -> torch.Tensor | None:
        return self.gc

    @property
    def work_condition(self) -> WorkCondition:
        return WorkCondition._read(
            call("StaticResult_get_work_condition", self._handle)
        )

    @property
    def accepted_condition(self) -> WorkCondition | None:
        """Return the loads associated with gc, or None for a skipped step."""
        if not self._has_gc:
            return None
        return WorkCondition._read(
            call("StaticResult_get_accepted_condition", self._handle)
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        call("StaticResult_save", self._handle, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StaticResult:
        return cls(call("StaticResult_load", path))
