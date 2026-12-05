"""Owns a static equilibrium result and its equilibrium fields."""

import ctypes as ct
import os
import weakref
import zipfile
from typing import Self

import numpy as np
import torch

from ..._native import ModelHandle, ResultInfo, check, lib
from ...io.archive import staged_archive
from ...io.legacy import read_object
from ...model.assembly import WorkCondition
from ..baseresult import BaseResult
from ..sparse_solver import SparseSolver


class _ResultHandle:
    def __init__(self, ptr):
        """Releases the native result when its final Python owner is gone."""
        self.ptr = ptr
        weakref.finalize(self, lib.torchfea_free_result, ptr)


class StaticResult(BaseResult):
    def __init__(
        self,
        GC,
        work_conditions,
        jacobian=None,
        total_time=0.0,
        time_items=None,
        converged=True,
        model_hash=None,
        compatibility_hash=None,
    ):
        self.GC = GC.detach().to(device="cpu", copy=True)
        self.work_conditions = work_conditions
        self.jacobian = (
            {}
            if jacobian is None
            else {
                name: value.detach().to(device="cpu", copy=True)
                for name, value in jacobian.items()
            }
        )
        self.total_time = total_time
        self.time_items = {} if time_items is None else time_items
        self.converged = converged
        self.model_hash = model_hash
        self.compatibility_hash = compatibility_hash
        self._model = self._owner = self._handle = None
        self.remove_stored_factorization()

    @classmethod
    def _from_native(cls, handle):
        self = cls.__new__(cls)
        self.remove_stored_factorization()
        self.model_hash = self.compatibility_hash = None
        self.jacobian = {}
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
        converged, factor = ct.c_bool(), ct.c_double()
        check(
            lib.torchfea_result_convergence(
                handle.ptr, ct.byref(converged), ct.byref(factor)
            )
        )
        self.converged = converged.value
        self.load_factor = factor.value
        self.time_items = {}
        for stage, name in enumerate(("assemble", "linear", "line_search", "step")):
            count = ct.c_size_t()
            check(
                lib.torchfea_result_timings(handle.ptr, stage, None, 0, ct.byref(count))
            )
            values = (ct.c_double * count.value)()
            check(
                lib.torchfea_result_timings(
                    handle.ptr, stage, values, count.value, ct.byref(count)
                )
            )
            self.time_items[name] = list(values)
        self.work_conditions = WorkCondition()
        values = self._read_vector(lib.torchfea_result_loads)
        for index, value in enumerate(values):
            name = ct.c_char_p()
            check(lib.torchfea_result_load_name(handle.ptr, index, ct.byref(name)))
            if name.value is None:
                self.work_conditions._unnamed_values = values
                break
            self.work_conditions.load_info.setdefault(name.value.decode(), []).append(
                value
            )
        for name, components in self.work_conditions.load_info.items():
            self.work_conditions.load_info[name] = torch.stack(components)

        value = ct.c_double()
        check(lib.torchfea_result_time(handle.ptr, ct.byref(value)))
        self.total_time = value.value
        return self

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_handle", "_model", "_owner", "K_solver", "K_sp"):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._handle = self._model = self._owner = None
        self.remove_stored_factorization()

    def __copy__(self):
        result = type(self).__new__(type(self))
        result.__dict__ = self.__dict__.copy()
        return result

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
        with np.load(path, allow_pickle=False) as archive:
            if "work_conditions" in archive.files:
                fields = read_object(path, "work_conditions")
                conditions = (
                    WorkCondition._deserialize(fields) if fields is not None else None
                )
                return cls(
                    GC=torch.from_numpy(archive["GC"]),
                    work_conditions=conditions,
                    total_time=float(archive["total_time"]),
                    time_items=read_object(path, "time_items"),
                    converged=bool(archive["converged"].item()),
                    model_hash=str(archive["model_hash"].item()),
                    compatibility_hash=str(archive["compatibility_hash"].item())
                    if "compatibility_hash" in archive.files
                    else None,
                )
        ptr = ct.c_void_p()
        check(lib.torchfea_load_result(os.fsencode(path), ct.byref(ptr)))
        result = cls._from_native(_ResultHandle(ptr))
        with np.load(path, allow_pickle=False) as archive:
            for attr in ("model_hash", "compatibility_hash"):
                if attr in archive.files:
                    setattr(result, attr, str(archive[attr].item()))
            if "assembly_work_conditions" in archive.files:
                result.work_conditions = WorkCondition._deserialize(
                    read_object(path, "assembly_work_conditions")
                )
        return result

    def save(self, path):
        """Writes the native result, including GC and displacement, to an NPZ file."""
        if self._handle is None:
            return self._save_fields(path)
        with staged_archive(path) as temporary:
            check(lib.torchfea_save_result(self._handle.ptr, os.fsencode(temporary)))
            with zipfile.ZipFile(
                temporary, "a", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                for attr in ("model_hash", "compatibility_hash"):
                    value = getattr(self, attr, None)
                    if value:
                        with archive.open(attr + ".npy", "w") as stream:
                            np.save(stream, np.array(value))
                if self.work_conditions.ins_enabled:
                    record = np.empty((), dtype=object)
                    record[()] = self.work_conditions._definition_record()
                    with archive.open("assembly_work_conditions.npy", "w") as stream:
                        np.save(stream, record)

    def factorize_stiffness_matrix(self, assembly):
        """Factorize the reduced stiffness matrix for repeated sensitivity solves."""
        assembly.set_work_conditions(self.work_conditions)
        K_indices, K_values = assembly.assemble_Stiffness_Matrix(GC=self.GC)[1:]
        solver = SparseSolver.from_coo(K_indices, K_values, self.GC.numel())
        solver.factorize()
        self.K_solver = solver
        self.K_sp = solver.matrix
        self.if_factorized = True

    def remove_stored_factorization(self):
        """
        Remove the stored factorization of the stiffness matrix to free up memory.
        """
        self.K_solver = None
        self.K_sp = None
        self.if_factorized = False

    def _save_fields(self, path: str):
        """
        Save the static FEA result to a file.

        Args:
            path (str): The path to the file where the result will be saved.
        """
        if not self.model_hash:
            raise ValueError("Cannot save a result without a model hash.")
        serialized_work_conditions = np.empty((), dtype=object)
        serialized_work_conditions[()] = self.work_conditions._serialize()

        archive = dict(
            GC=self.GC.cpu().numpy(),
            work_conditions=serialized_work_conditions,
            total_time=self.total_time,
            time_items=self.time_items,
            converged=self.converged,
            model_hash=self.model_hash,
        )
        if self.compatibility_hash:
            archive["compatibility_hash"] = self.compatibility_hash
        np.savez_compressed(file=path, **archive)
