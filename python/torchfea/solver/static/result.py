"""Owns a static equilibrium result and its equilibrium fields."""

import ctypes as ct
import os
import weakref
from typing import Self

import torch

from ..._native import ModelHandle, ResultInfo, check, lib
from ...model.assembly import WorkCondition


class _ResultHandle:
    def __init__(self, ptr):
        """Releases the native result when its final Python owner is gone."""
        self.ptr = ptr
        weakref.finalize(self, lib.torchfea_free_result, ptr)


class StaticResult:
    def __init__(self, handle):
        """Reads the converged state and work conditions from an owned result."""
        self._handle = handle
        self._model: ModelHandle | None = None
        self._owner: ModelHandle | None = None
        info = ResultInfo()
        check(lib.torchfea_get_result_info(handle.ptr, ct.byref(info)))
        self.displacement: torch.Tensor = torch.empty(
            (info.node_count, 3), dtype=torch.float64, device="cpu"
        )
        check(
            lib.torchfea_displacement(
                handle.ptr, self.displacement.data_ptr(), self.displacement.numel()
            )
        )
        self.GC = self._read_vector(lib.torchfea_coordinates)
        self.work_conditions = WorkCondition()
        values = self._read_vector(lib.torchfea_result_loads)
        for index, value in enumerate(values):
            name = ct.c_char_p()
            check(lib.torchfea_result_load_name(handle.ptr, index, ct.byref(name)))
            if name.value is None:
                self.work_conditions._unnamed_values = values
                break
            self.work_conditions.load_info[name.value.decode()] = value.reshape(1)

    def _read_vector(self, function) -> torch.Tensor:
        """Copies a variable-length vector from the native result."""
        size = ct.c_size_t()
        check(function(self._handle.ptr, None, 0, ct.byref(size)))
        values = torch.empty(size.value, dtype=torch.float64, device="cpu")
        check(
            function(
                self._handle.ptr, values.data_ptr(), values.numel(), ct.byref(size)
            )
        )
        return values

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """Restores fields from a native result archive for postprocessing."""
        ptr = ct.c_void_p()
        check(lib.torchfea_load_result(os.fsencode(path), ct.byref(ptr)))
        return cls(_ResultHandle(ptr))

    @property
    def total_time(self):
        """Returns the elapsed native solve time in seconds."""
        value = ct.c_double()
        check(lib.torchfea_result_time(self._handle.ptr, ct.byref(value)))
        return value.value

    @property
    def converged(self):
        """Reports successful convergence of this native result."""
        return True  # torchfea_solve returns an error for non-convergence.

    def save(self, path):
        """Writes the native result, including GC and displacement, to an NPZ file."""
        check(lib.torchfea_save_result(self._handle.ptr, os.fsencode(path)))
