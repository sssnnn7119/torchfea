"""Owns a static equilibrium result and its equilibrium fields."""

from __future__ import annotations

import ctypes as ct
import os
import weakref
import zipfile
from collections.abc import Callable
from os import PathLike
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import torch
from scipy.sparse import csr_matrix

from ..._native import ModelHandle, ResultInfo, check, lib
from ...io.archive import staged_archive
from ...io.legacy import read_object
from ...model.assembly import WorkCondition
from ..baseresult import BaseResult
from ..sparse_solver import SparseSolver

if TYPE_CHECKING:
    from torchfea.model.assembly import Assembly


class _ResultHandle:
    """
    Own a native result handle and release it when the Python wrapper is collected.

    Attributes:
        ptr: Opaque native handle retained by this wrapper.
    """

    def __init__(self, ptr: ct.c_void_p) -> None:
        """
        Releases the native result when its final Python owner is gone.

        Args:
            ptr: Opaque native handle retained by this wrapper.
        """
        self.ptr: ct.c_void_p = ptr
        weakref.finalize(self, lib.torchfea_free_result, ptr)


class StaticResult(BaseResult):
    """
    Retain an equilibrium state and the data needed for adjoint evaluation.

    Attributes:
        GC: Independent generalized coordinates in assembly order.
        work_conditions: Active objects and load values for this solve.
        jacobian: The Jacobian matrix (dGC/dLoadParams) of the static FEA result.
        total_time: Total elapsed time for the analysis.
        time_items: Elapsed times grouped by solver stage.
        converged: Whether the equilibrium convergence criterion was satisfied.
        model_hash: Fingerprint of the model definition used to produce the result.
        compatibility_hash: Fingerprint used to check result and model
            compatibility.
        _model: Handle retaining the compiled native model.
        _owner: Assembly to which the saved equilibrium belongs.
        _handle: Handle that owns the native result.
        displacement: Nodal displacements in global Cartesian coordinates.
        load_factor: Fraction of the prescribed load reached by the solve.
        K_solver: Reusable solver for the factorized equilibrium tangent.
        K_sp: Sparse equilibrium tangent at the saved solution.
        if_factorized: Flag indicating whether the stiffness matrix has been
            factorized
    """

    displacement: torch.Tensor
    _model: ModelHandle | None
    _owner: Assembly | None
    load_factor: float
    _handle: _ResultHandle | None

    def __init__(
        self,
        GC: torch.Tensor,
        work_conditions: WorkCondition | None,
        jacobian: dict[str, torch.Tensor] | None = None,
        total_time: float = 0.0,
        time_items: dict[str, list[float]] | None = None,
        converged: bool = True,
        model_hash: str | None = None,
        compatibility_hash: str | None = None,
    ) -> None:
        """
        Initialize Static Result with the supplied configuration.

        Args:
            GC: Independent generalized coordinates in assembly order.
            work_conditions: Active objects and load values for this solve.
            jacobian: Equilibrium coordinate derivatives keyed by load name.
            total_time: Total elapsed time for the analysis.
            time_items: Elapsed times grouped by solver stage.
            converged: Whether the equilibrium convergence criterion was satisfied.
            model_hash: Fingerprint of the model definition used to produce the
                result.
            compatibility_hash: Fingerprint used to check result and model
                compatibility.
        """
        self.GC: torch.Tensor = GC.detach().to(device="cpu", copy=True)
        self.work_conditions: WorkCondition = work_conditions
        self.jacobian: dict[str, torch.Tensor] = (
            {}
            if jacobian is None
            else {
                name: value.detach().to(device="cpu", copy=True)
                for name, value in jacobian.items()
            }
        )
        self.total_time: float = total_time
        self.time_items: dict[str, list[float]] = (
            {} if time_items is None else time_items
        )
        self.converged: bool = converged
        self.model_hash: str | None = model_hash
        self.compatibility_hash: str | None = compatibility_hash
        self._model = self._owner = self._handle = None
        self.remove_stored_factorization()

    @classmethod
    def _from_native(cls, handle: _ResultHandle) -> Self:
        """
        From native.

        Args:
            handle: Owner of the native resource being wrapped.

        Returns:
            An instance of this class with the requested state.
        """
        self: Self = cls.__new__(cls)
        self.remove_stored_factorization()
        self.model_hash = self.compatibility_hash = None
        self.jacobian = {}
        self._handle = handle
        self._model = None
        self._owner = None
        info: ResultInfo = ResultInfo()
        check(lib.torchfea_get_result_info(handle.ptr, ct.byref(info)))
        self.displacement = torch.empty(
            (info.node_count, 3), dtype=torch.float64, device="cpu"
        )
        check(
            lib.torchfea_displacement(
                handle.ptr, self.displacement.data_ptr(), self.displacement.numel()
            )
        )
        self.GC = self._read_vector(lib.torchfea_coordinates)
        converged: ct.c_bool
        factor: ct.c_double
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
            count: ct.c_size_t = ct.c_size_t()
            check(
                lib.torchfea_result_timings(handle.ptr, stage, None, 0, ct.byref(count))
            )
            values: ct.Array[ct.c_double] | torch.Tensor = (ct.c_double * count.value)()
            check(
                lib.torchfea_result_timings(
                    handle.ptr, stage, values, count.value, ct.byref(count)
                )
            )
            self.time_items[name] = list(values)
        self.work_conditions = WorkCondition()
        values = self._read_vector(lib.torchfea_result_loads)
        for index, value in enumerate(values):
            name: str | ct.c_char_p = ct.c_char_p()
            check(lib.torchfea_result_load_name(handle.ptr, index, ct.byref(name)))
            if name.value is None:
                self.work_conditions._unnamed_values = values
                break
            self.work_conditions.load_info.setdefault(name.value.decode(), []).append(
                value
            )
        for name, components in self.work_conditions.load_info.items():
            self.work_conditions.load_info[name] = torch.stack(components)

        value: ct.c_double = ct.c_double()
        check(lib.torchfea_result_time(handle.ptr, ct.byref(value)))
        self.total_time = value.value
        return self

    def __getstate__(self) -> dict[str, Any]:
        """
        Exclude non-pickle-able objects (K_solver/K_sp) from serialized state.

        Returns:
            Getstate.
        """
        state: dict[str, Any] = self.__dict__.copy()
        for name in ("_handle", "_model", "_owner", "K_solver", "K_sp"):
            state.pop(name, None)
        return state

    def __setstate__(self, state: Any) -> None:
        """
        Restore state and reset K_solver/K_sp to None after deserialization.

        Args:
            state: State retained for restoration or objective evaluation.
        """
        self.__dict__.update(state)
        self._handle = self._model = self._owner = None
        self.remove_stored_factorization()

    def __copy__(self) -> Self:
        """
        Copy.

        Returns:
            An instance of this class with the requested state.
        """
        result: Self = type(self).__new__(type(self))
        result.__dict__ = self.__dict__.copy()
        return result

    def _read_vector(self, function: Callable[..., Any]) -> torch.Tensor:
        """
        Copies a variable-length vector from the native result.

        Args:
            function: Native entry point to invoke.

        Returns:
            Independent copy of the native double array on the CPU.
        """
        size: ct.c_size_t = ct.c_size_t()
        check(function(self._handle.ptr, None, 0, ct.byref(size)))
        values: torch.Tensor = torch.empty(
            size.value, dtype=torch.float64, device="cpu"
        )
        check(
            function(
                self._handle.ptr, values.data_ptr(), values.numel(), ct.byref(size)
            )
        )
        return values

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """
        Restores fields from a native result archive for postprocessing.

        Args:
            path: Filesystem path to the input or output file.

        Returns:
            An instance of this class with the requested state.
        """
        with np.load(path, allow_pickle=False) as archive:
            if "work_conditions" in archive.files:
                fields: Any = read_object(path, "work_conditions")
                conditions: WorkCondition | None = (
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
        ptr: ct.c_void_p = ct.c_void_p()
        check(lib.torchfea_load_result(os.fsencode(path), ct.byref(ptr)))
        result: Self = cls._from_native(_ResultHandle(ptr))
        with np.load(path, allow_pickle=False) as archive:
            for attr in ("model_hash", "compatibility_hash"):
                if attr in archive.files:
                    setattr(result, attr, str(archive[attr].item()))
            if "assembly_work_conditions" in archive.files:
                result.work_conditions = WorkCondition._deserialize(
                    read_object(path, "assembly_work_conditions")
                )
        return result

    def save(self, path: str | PathLike[str]) -> None:
        """
        Writes the native result, including GC and displacement, to an NPZ file.

        Args:
            path: Filesystem path to the input or output file.
        """
        if self._handle is None:
            return self._save_fields(path)
        with staged_archive(path) as temporary:
            check(lib.torchfea_save_result(self._handle.ptr, os.fsencode(temporary)))
            with zipfile.ZipFile(
                temporary, "a", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                for attr in ("model_hash", "compatibility_hash"):
                    value: Any | None = getattr(self, attr, None)
                    if value:
                        with archive.open(attr + ".npy", "w") as stream:
                            np.save(stream, np.array(value))
                if self.work_conditions.ins_enabled:
                    record: np.ndarray = np.empty((), dtype=object)
                    record[()] = self.work_conditions._definition_record()
                    with archive.open("assembly_work_conditions.npy", "w") as stream:
                        np.save(stream, record)

    def factorize_stiffness_matrix(self, assembly: Assembly) -> None:
        """
        Factorize the reduced stiffness matrix for repeated sensitivity solves.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        assembly.set_work_conditions(self.work_conditions)
        K_indices: torch.Tensor
        K_values: torch.Tensor
        if self._model is not None and self._owner is assembly:
            with self._model.tensor_assembly() as snapshot:
                _, K_indices, K_values = torch.ops.torchfea.get_stiffness_matrix(
                    snapshot, self.GC
                )
        else:
            K_indices, K_values = assembly.assemble_Stiffness_Matrix(GC=self.GC)[1:]
        solver: SparseSolver = SparseSolver.from_coo(
            K_indices, K_values, self.GC.numel()
        )
        solver.factorize()
        self.K_solver: SparseSolver | None = solver
        self.K_sp: csr_matrix | None = solver.matrix
        self.if_factorized: bool = True

    def remove_stored_factorization(self) -> None:
        """Remove the stored factorization of the stiffness matrix to free up memory."""
        self.K_solver = None
        self.K_sp = None
        self.if_factorized = False

    def _save_fields(self, path: str | PathLike[str]) -> None:
        """
        Save the static FEA result to a file.

        Args:
            path (str): The path to the file where the result will be saved.
        """
        if not self.model_hash:
            raise ValueError("Cannot save a result without a model hash.")
        serialized_work_conditions: np.ndarray = np.empty((), dtype=object)
        serialized_work_conditions[()] = self.work_conditions._serialize()

        archive: dict[Any, Any] = {
            "GC": self.GC.cpu().numpy(),
            "work_conditions": serialized_work_conditions,
            "total_time": self.total_time,
            "time_items": self.time_items,
            "converged": self.converged,
            "model_hash": self.model_hash,
        }
        if self.compatibility_hash:
            archive["compatibility_hash"] = self.compatibility_hash
        np.savez_compressed(file=path, **archive)
