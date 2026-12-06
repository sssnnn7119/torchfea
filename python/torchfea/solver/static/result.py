"""Owns a static equilibrium result and its equilibrium fields."""

from __future__ import annotations

import ctypes as ct
import os
import weakref
from collections.abc import Callable
from os import PathLike
from typing import TYPE_CHECKING, Any, Self

import torch
from scipy.sparse import csr_matrix

from torchfea import _native

from ...io import legacy
from ...io.archive import read_record, write_record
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
        weakref.finalize(self, _native.lib.torchfea_result_free, ptr)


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

    _handle: _ResultHandle | None
    _owner: Assembly | None
    _model: _native.ModelHandle | None
    K_solver: SparseSolver | None
    K_sp: csr_matrix | None
    load_factor: float
    total_time: float
    displacement: torch.Tensor
    time_items: dict[str, list[float]]
    if_factorized: bool
    work_conditions: WorkCondition
    jacobian: dict[str, torch.Tensor]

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
        info: _native.ResultInfo = _native.ResultInfo()
        _native.check(_native.lib.torchfea_result_get_info(handle.ptr, ct.byref(info)))
        self.displacement = torch.empty(
            (info.node_count, 3), dtype=torch.float64, device="cpu"
        )
        _native.check(
            _native.lib.torchfea_result_displacement(
                handle.ptr, self.displacement.data_ptr(), self.displacement.numel()
            )
        )
        self.GC = self._read_vector(_native.lib.torchfea_result_coordinates)
        converged: ct.c_bool
        factor: ct.c_double
        converged, factor = ct.c_bool(), ct.c_double()
        _native.check(
            _native.lib.torchfea_result_convergence(
                handle.ptr, ct.byref(converged), ct.byref(factor)
            )
        )
        self.converged = converged.value
        self.load_factor = factor.value
        self.time_items = {}
        for stage, name in enumerate(("assemble", "linear", "line_search", "step")):
            count: ct.c_size_t = ct.c_size_t()
            _native.check(
                _native.lib.torchfea_result_timings(
                    handle.ptr, stage, None, 0, ct.byref(count)
                )
            )
            values: ct.Array[ct.c_double] | torch.Tensor = (ct.c_double * count.value)()
            _native.check(
                _native.lib.torchfea_result_timings(
                    handle.ptr, stage, values, count.value, ct.byref(count)
                )
            )
            self.time_items[name] = list(values)
        self.work_conditions = WorkCondition()
        values = self._read_vector(_native.lib.torchfea_result_loads)
        for index, value in enumerate(values):
            name: str | ct.c_char_p = ct.c_char_p()
            _native.check(
                _native.lib.torchfea_result_load_name(handle.ptr, index, ct.byref(name))
            )
            if name.value is None:
                self.work_conditions._unnamed_values = values
                break
            self.work_conditions.load_info.setdefault(name.value.decode(), []).append(
                value
            )
        for name, components in self.work_conditions.load_info.items():
            self.work_conditions.load_info[name] = torch.stack(components)

        value: ct.c_double = ct.c_double()
        _native.check(_native.lib.torchfea_result_time(handle.ptr, ct.byref(value)))
        self.total_time = value.value
        return self

    def __getstate__(self) -> dict[str, Any]:
        """
        Exclude non-pickle-able objects (K_solver/K_sp) from serialized state.

        Returns:
            Getstate.
        """
        transient = {"_handle", "_model", "_owner", "K_solver", "K_sp"}
        return {key: value for key, value in vars(self).items() if key not in transient}

    def __setstate__(self, state: Any) -> None:
        """
        Restore state and reset K_solver/K_sp to None after deserialization.

        Args:
            state: State retained for restoration or objective evaluation.
        """
        for name, value in state.items():
            setattr(self, name, value)
        self._handle = self._model = self._owner = None
        self.remove_stored_factorization()

    def __copy__(self) -> Self:
        """
        Copy.

        Returns:
            An instance of this class with the requested state.
        """
        result = type(self).__new__(type(self))
        vars(result).update(vars(self))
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
        _native.check(function(self._handle.ptr, None, 0, ct.byref(size)))
        values: torch.Tensor = torch.empty(
            size.value, dtype=torch.float64, device="cpu"
        )
        _native.check(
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
        fields: dict[str, Any] | None = read_record(path, "static")
        if fields is None:
            fields = legacy.result_fields(path, dynamic=False)
        conditions: WorkCondition | None = (
            WorkCondition._deserialize(fields["work_conditions"])
            if fields.get("work_conditions") is not None
            else None
        )
        jacobian: dict[str, torch.Tensor] = {
            k: torch.from_numpy(v) for k, v in fields.get("jacobian", {}).items()
        }
        if "GC" in fields:
            return cls(
                GC=torch.from_numpy(fields["GC"]),
                work_conditions=conditions,
                jacobian=jacobian,
                total_time=fields["total_time"],
                time_items=fields["time_items"],
                converged=fields["converged"],
                model_hash=fields.get("model_hash"),
                compatibility_hash=fields.get("compatibility_hash"),
            )
        ptr: ct.c_void_p = ct.c_void_p()
        _native.check(
            _native.lib.torchfea_result_load(os.fsencode(path), ct.byref(ptr))
        )
        result: Self = cls._from_native(_ResultHandle(ptr))
        if conditions is not None:
            result.work_conditions = conditions
        result.model_hash = fields.get("model_hash")
        result.compatibility_hash = fields.get("compatibility_hash")
        result.jacobian.update(jacobian)
        return result

    def save(self, path: str | PathLike[str]) -> None:
        """Write equilibrium fields, load state and model identities with the native NPZ writer.

        Args:
            path: Destination result archive.
        """
        if self._handle is None and not self.model_hash:
            raise ValueError("Cannot save a result without a model hash.")
        fields: dict[str, Any] = {
            "kind": "static",
            "model_hash": self.model_hash,
            "compatibility_hash": self.compatibility_hash,
            "work_conditions": None
            if self.work_conditions is None
            else self.work_conditions._definition_record(),
            "jacobian": self.jacobian,
        }
        if self._handle is None:
            fields.update(
                GC=self.GC,
                total_time=self.total_time,
                time_items=self.time_items,
                converged=self.converged,
            )
        write_record(
            path, fields, result=self._handle.ptr if self._handle is not None else None
        )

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
                _, K_indices, K_values = _native.get_stiffness_matrix(snapshot, self.GC)
        else:
            K_indices, K_values = assembly.assemble_Stiffness_Matrix(GC=self.GC)[1:]
        solver: SparseSolver = SparseSolver.from_coo(
            K_indices, K_values, self.GC.numel()
        )
        solver.factorize()
        self.K_solver = solver
        self.K_sp = solver.matrix
        self.if_factorized = True

    def remove_stored_factorization(self) -> None:
        """Remove the stored factorization of the stiffness matrix to free up memory."""
        self.K_solver = None
        self.K_sp = None
        self.if_factorized = False
