"""ctypes declarations for the TorchFEA C99 ABI."""

from __future__ import annotations

import ctypes as ct
import os
import sys
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch  # Load the matching LibTorch runtime before the native library.

if TYPE_CHECKING:
    from importlib.metadata import Distribution

    import numpy as np


@contextmanager
def cpu_tensors() -> Iterator[None]:
    """
    Allocates Python model and callback tensors on the host for the duration of an API call.

    Yields:
        Cpu tensors.
    """
    with torch.device("cpu"):
        yield


def _packaged_mkl() -> ct.CDLL | tuple[ct.CDLL, Any] | None:
    """
    Load the oneMKL dispatcher from the active Python environment, including editable installs.

    Returns:
        Packaged mkl.
    """
    try:
        dist: Distribution = metadata.distribution("mkl")
    except metadata.PackageNotFoundError:
        return None
    for file in dist.files or ():
        if file.name.startswith("libmkl_rt.so.") or (
            file.name.startswith("mkl_rt") and file.suffix.lower() == ".dll"
        ):
            path: Path = dist.locate_file(file).resolve()
            if sys.platform == "win32":
                # The dispatcher loads additional DLLs on the first numerical call.
                directory: Any = os.add_dll_directory(str(path.parent))
                try:
                    return ct.CDLL(str(path)), directory
                except OSError:
                    directory.close()
                    raise
            return ct.CDLL(str(path))
    return None


class Continuation(ct.Structure):
    """
    Expose the native continuation structure through ctypes.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        initial_increment: Load-factor increment attempted at the first continuation step.
        maximum_increment: Largest permitted load-factor increment.
        minimum_increment: Smallest permitted load-factor increment after cutback.
        cutback_factor: Multiplier applied to an increment after a failed solve.
        growth_factor: Multiplier for the next increment following convergence.
        maximum_cutbacks: Maximum number of retries with a smaller load increment.
    """

    if TYPE_CHECKING:
        initial_increment: float
        maximum_increment: float
        minimum_increment: float
        cutback_factor: float
        growth_factor: float
        maximum_cutbacks: int

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("initial_increment", ct.c_double),
        ("maximum_increment", ct.c_double),
        ("minimum_increment", ct.c_double),
        ("cutback_factor", ct.c_double),
        ("growth_factor", ct.c_double),
        ("maximum_cutbacks", ct.c_int32),
    ]


class ResultInfo(ct.Structure):
    """
    Expose the native result info structure through ctypes.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        node_count: Number of nodes in the mesh view.
        iterations: Number of nonlinear iterations performed.
        energy: Potential energy at the reported equilibrium.
        max_residual: Maximum absolute residual component at the reported state.
    """

    if TYPE_CHECKING:
        node_count: int
        iterations: int
        energy: float
        max_residual: float

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("node_count", ct.c_size_t),
        ("iterations", ct.c_int32),
        ("energy", ct.c_double),
        ("max_residual", ct.c_double),
    ]


class MeshView(ct.Structure):
    """
    Expose the native mesh view structure through ctypes.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        node_count: Number of nodes in the mesh view.
        nodes: Address of contiguous Cartesian triples.
        element_count: Number of elements in the mesh view.
        elements: Address of the zero-based element connectivity.
        face_count: Number of faces in the requested surface.
        faces: Address of the oriented triangle indices.
    """

    if TYPE_CHECKING:
        node_count: int
        nodes: int | None
        element_count: int
        elements: int | None
        face_count: int
        faces: int | None

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("node_count", ct.c_size_t),
        ("nodes", ct.c_void_p),
        ("element_count", ct.c_size_t),
        ("elements", ct.c_void_p),
        ("face_count", ct.c_size_t),
        ("faces", ct.c_void_p),
    ]


class ItemInfo(ct.Structure):
    """
    Expose the native item info structure through ctypes.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        name: UTF-8 name stored in the native structure.
        instance: Owning instance of this mesh or assembly entry.
        set_name: UTF-8 name of the referenced node or surface set.
        value: Scalar value stored with this assembly entry.
        location: Cartesian coordinates of the reference point.
        reference: Zero-based reference-point index, or −1 when absent.
    """

    if TYPE_CHECKING:
        name: bytes | None
        instance: bytes | None
        set_name: bytes | None
        value: float
        location: ct.Array[ct.c_double]
        reference: int

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("name", ct.c_char_p),
        ("instance", ct.c_char_p),
        ("set_name", ct.c_char_p),
        ("value", ct.c_double),
        ("location", ct.c_double * 3),
        ("reference", ct.c_int32),
    ]


class Array(ct.Structure):
    """
    Borrows contiguous CPU double storage for the duration of a C call.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        data: Address of the contiguous double buffer, or None for a null pointer.
        count: Number of scalar entries in the borrowed buffer.
    """

    if TYPE_CHECKING:
        data: int | None
        count: int
        _owner: torch.Tensor

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("data", ct.c_void_p),
        ("count", ct.c_size_t),
    ]

    @classmethod
    def borrow(cls, tensor: torch.Tensor) -> Self:
        """
        Return a checked view retaining its tensor until the native call returns.

        Args:
            tensor: Tensor whose storage or values are passed to the operation.

        Returns:
            An instance of this class with the requested state.
        """
        if (
            tensor.dtype != torch.float64
            or tensor.device.type != "cpu"
            or not tensor.is_contiguous()
        ):
            raise ValueError("Expected a contiguous CPU float64 tensor")
        view: Self = cls(tensor.data_ptr(), tensor.numel())
        view._owner = tensor
        return view


class Bytes(ct.Structure):
    """Borrow raw bytes of a typed array for native definition hashing.

    Attributes:
        data: Address of contiguous little-endian array storage.
        count: Length of the buffer in bytes.
    """

    if TYPE_CHECKING:
        data: int | None
        count: int

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("data", ct.c_void_p),
        ("count", ct.c_size_t),
    ]

    @classmethod
    def borrow_arrays(cls, arrays: list[np.ndarray]) -> ct.Array[Bytes]:
        """Build byte spans for contiguous arrays and retain their owners.

        Args:
            arrays: Arrays referenced by the native hash or archive descriptor.

        Returns:
            C array whose buffers remain valid for the lifetime of the view.
        """
        views = (cls * len(arrays))(
            *(cls(array.ctypes.data, array.nbytes) for array in arrays)
        )
        views._owners = tuple(arrays)
        return views


class InstanceMesh(ct.Structure):
    """
    Expose the native instance mesh structure through ctypes.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        name: UTF-8 name stored in the native structure.
        coordinates: Cartesian coordinates in node-label order.
    """

    if TYPE_CHECKING:
        name: bytes | None
        coordinates: Array

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("name", ct.c_char_p),
        ("coordinates", Array),
    ]


class MeshTable(ct.Structure):
    """
    Expose the native mesh table structure through ctypes.

    Attributes:
        _fields_: Field names and ctypes storage types in native ABI order.
        instance: Owning instance of this mesh or assembly entry.
        name: UTF-8 name stored in the native structure.
        cell_type: UTF-8 cell type, or None for a node set.
        indices: Address of the packed local index table.
        count: Number of scalar entries in the borrowed buffer.
    """

    if TYPE_CHECKING:
        instance: int
        name: bytes | None
        cell_type: bytes | None
        indices: int | None
        count: int

    _fields_: ClassVar[list[tuple[str, type]]] = [
        ("instance", ct.c_size_t),
        ("name", ct.c_char_p),
        ("cell_type", ct.c_char_p),
        ("indices", ct.c_void_p),
        ("count", ct.c_size_t),
    ]


class ModelHandle:
    """
    Expose the native model handle structure through ctypes.

    Attributes:
        ptr: Opaque native handle retained by this wrapper.
    """

    def __init__(self, function: Callable[..., Any], *arguments: Any) -> None:
        """
        Takes ownership of the model created by a native constructor.

        Args:
            function: Native entry point to invoke.
            *arguments: Arguments.
        """
        self.ptr: ct.c_void_p = ct.c_void_p()
        check(function(*arguments, ct.byref(self.ptr)))
        weakref.finalize(self, lib.torchfea_model_free, self.ptr)

    def clone(self) -> ModelHandle:
        """
        Copies the native configuration while sharing immutable geometry.

        Returns:
            Clone.
        """
        return ModelHandle(lib.torchfea_model_clone, self.ptr)

    @contextmanager
    def tensor_assembly(self) -> Iterator[int]:
        """
        Lends an immutable model snapshot to a LibTorch operator.

        Yields:
            Tensor assembly.
        """
        key: ct.c_int64 = ct.c_int64()
        check(lib.torchfea_assembly_share_snapshot(self.ptr, ct.byref(key)))
        try:
            yield key.value
        finally:
            lib.torchfea_assembly_release_snapshot(key)


def _load_library() -> ct.CDLL:
    """
    Loads the native library and verifies the ABI before creating any handles.

    Returns:
        Load library.
    """
    name: str = {"win32": "torchfea.dll", "darwin": "libtorchfea.dylib"}.get(
        sys.platform, "libtorchfea.so"
    )
    override: str | None = os.getenv("TORCHFEA_LIBRARY")
    runtime: ct.CDLL | tuple[ct.CDLL, Any] | None = (
        None if override else _packaged_mkl()
    )
    library: ct.CDLL = ct.CDLL(str(override or Path(__file__).with_name(name)))
    library._mkl_runtime = runtime
    handle: type[ct.c_void_p]
    string: type[ct.c_char_p]
    size: type[ct.c_size_t]
    handle, string, size = ct.c_void_p, ct.c_char_p, ct.c_size_t
    out_handle: Any
    real: type[ct.c_double]
    index: type[ct.c_int32]
    out_handle, real, index = ct.POINTER(handle), ct.c_double, ct.c_int32
    status: type[ct.c_int] = ct.c_int
    version_query = getattr(library, "torchfea_library_version", None)
    if version_query is not None:
        version_query.argtypes = []
        version_query.restype = ct.c_uint32
    if version_query is None or version_query() != 3:
        raise ImportError(
            "TorchFEA requires native ABI 3; rebuild the library and Python package together"
        )
    if not hasattr(library, "torchfea_archive_native_members"):
        raise ImportError(
            "Rebuild the TorchFEA native library to install the load parameter interface."
        )
    signatures: dict[str, Any] = {
        "library_version": (ct.c_uint32, []),
        "library_error": (string, []),
        "logger_enable": (status, [index, string, index]),
        "logger_disable": (None, []),
        "logger_log": (status, [index, string, string]),
        "assembly_create": (
            status,
            [ct.POINTER(InstanceMesh), size, ct.POINTER(MeshTable), size, out_handle],
        ),
        "assembly_set_instance_enabled": (status, [handle, string, ct.c_bool]),
        "model_input_text": (status, [handle, out_handle, ct.POINTER(size)]),
        "model_clone": (status, [handle, out_handle]),
        "pardiso_lu_available": (ct.c_bool, []),
        "static_solver_solve_equilibrium": (
            status,
            [handle, handle, size, ct.POINTER(real), out_handle],
        ),
        "static_solver_solve_from": (status, [handle, handle, size, real, out_handle]),
        "static_solver_get_continuation": (status, [handle, ct.POINTER(Continuation)]),
        "static_solver_set_continuation": (status, [handle, ct.POINTER(Continuation)]),
        "result_convergence": (
            status,
            [handle, ct.POINTER(ct.c_bool), ct.POINTER(real)],
        ),
        "result_timings": (status, [handle, index, handle, size, ct.POINTER(size)]),
        "static_solver_get_options": (
            status,
            [handle, ct.POINTER(real), ct.POINTER(index)],
        ),
        "static_solver_set_device": (status, [handle, string]),
        "static_solver_set_options": (status, [handle, real, index]),
        "assembly_mesh_cells": (
            status,
            [handle, string, out_handle, ct.POINTER(size), ct.POINTER(size)],
        ),
        "assembly_get_mesh": (status, [handle, string, ct.POINTER(MeshView)]),
        "assembly_instance_name": (status, [handle, ct.POINTER(string)]),
        "assembly_positions": (status, [handle, handle, size, handle, size]),
        "assembly_item_count": (status, [handle, ct.c_int, ct.POINTER(size)]),
        "assembly_get_item_info": (
            status,
            [handle, ct.c_int, size, ct.POINTER(ItemInfo)],
        ),
        "assembly_add_vector_load": (
            status,
            [
                handle,
                ct.c_int32,
                string,
                string,
                ct.c_int32,
                ct.POINTER(ct.c_double),
                string,
            ],
        ),
        "assembly_set_node_set": (
            status,
            [handle, string, ct.POINTER(ct.c_int32), size, index],
        ),
        "assembly_get_load_tensor": (status, [handle, size, out_handle]),
        "assembly_set_load_tensor": (status, [handle, size, handle]),
        "assembly_set_all_load_parameters": (status, [handle, Array]),
        "assembly_set_load_parameters": (status, [handle, size, Array]),
        "assembly_load_kind": (status, [handle, size, ct.POINTER(ct.c_int32)]),
        "assembly_set_pressure": (status, [handle, size, real]),
        "assembly_add_boundary_components": (
            status,
            [handle, string, string, index, index, string],
        ),
        "assembly_add_named_boundary": (status, [handle, string, string, string]),
        "assembly_add_named_reference_point": (
            status,
            [handle, real, real, real, string, ct.POINTER(index)],
        ),
        "assembly_add_named_couple": (status, [handle, string, string, index, string]),
        "model_save_with_options": (status, [handle, string, ct.c_bool]),
        "result_load": (status, [string, out_handle]),
        "result_time": (status, [handle, ct.POINTER(real)]),
        "result_save": (status, [handle, string]),
        "result_coordinates": (status, [handle, handle, size, ct.POINTER(size)]),
        "assembly_with_nodes": (status, [handle, Array, out_handle]),
        "result_load_name": (status, [handle, size, ct.POINTER(string)]),
        "result_loads": (status, [handle, handle, size, ct.POINTER(size)]),
        "model_from_definition": (status, [ct.c_int64, out_handle]),
        "model_apply_definition": (status, [handle, ct.c_int64]),
        "assembly_apply_material_snapshot": (status, [handle, ct.c_int64]),
        "assembly_share_snapshot": (status, [handle, ct.POINTER(ct.c_int64)]),
        "assembly_release_snapshot": (None, [ct.c_int64]),
        "model_read_inp_text": (status, [string, size, out_handle]),
        "archive_write_record": (
            status,
            [string, string, size, ct.POINTER(Bytes), size, handle, handle, ct.c_bool],
        ),
        "archive_read_record": (status, [string, out_handle]),
        "archive_record_view": (status, [handle, size, ct.POINTER(Bytes)]),
        "archive_free_record": (None, [handle]),
        "archive_source": (status, [string, out_handle, ct.POINTER(size)]),
        "definition_hash": (
            status,
            [string, size, ct.POINTER(Bytes), size, ct.c_bool, ct.POINTER(ct.c_uint32)],
        ),
        "inp_classify_line": (status, [string, size, out_handle, ct.POINTER(size)]),
        "inp_parse_document": (status, [string, size, out_handle, ct.POINTER(size)]),
        "inp_format_record": (
            status,
            [string, size, ct.c_int, out_handle, ct.POINTER(size)],
        ),
        "inp_views": (status, [string, size, out_handle, ct.POINTER(size)]),
        "inp_set_labels": (status, [string, size, out_handle, ct.POINTER(size)]),
        "inp_placement": (status, [handle, handle, handle]),
        "inp_editable_parts": (status, [string, size, out_handle, ct.POINTER(size)]),
        "inp_export_part": (status, [string, size, out_handle, ct.POINTER(size)]),
        "library_free_bytes": (None, [handle]),
        "inp_records": (
            status,
            [string, size, ct.POINTER(size), size, ct.POINTER(size)],
        ),
        "model_read_inp": (status, [string, out_handle]),
        "model_load": (status, [string, out_handle]),
        "model_free": (None, [handle]),
        "result_free": (None, [handle]),
        "assembly_add_pressure": (status, [handle, string, string, real, string]),
        "assembly_fix_nodes": (status, [handle, string, string]),
        "assembly_add_reference_point": (
            status,
            [handle, real, real, real, ct.POINTER(index)],
        ),
        "assembly_couple": (status, [handle, string, string, index]),
        "model_save": (status, [handle, string]),
        "static_solver_solve": (
            status,
            [handle, handle, size, real, string, out_handle],
        ),
        "result_get_info": (status, [handle, ct.POINTER(ResultInfo)]),
        "result_displacement": (status, [handle, handle, size]),
    }
    for symbol, (return_type, argument_types) in signatures.items():
        function: Any = getattr(library, "torchfea_" + symbol)
        function.restype = return_type
        function.argtypes = argument_types
    return library


lib: ct.CDLL = _load_library()


def check(status: int) -> None:
    """
    Raises a Python exception with the native thread-local error description.

    Args:
        status: Status code returned by the native C interface.
    """
    if status:
        raise RuntimeError(lib.torchfea_library_error().decode(errors="replace"))
