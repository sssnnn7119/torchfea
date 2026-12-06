"""Loads the TorchFEA C ABI and bridges native handles, tensors and logging."""

from __future__ import annotations

import ctypes as ct
import logging
import os
import sys
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np
import torch  # Load the matching LibTorch runtime before the native library.

if TYPE_CHECKING:
    from importlib.metadata import Distribution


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


class Value(ct.Structure):
    """Borrow a C value with contiguous child storage for compound values."""

    _fields_: ClassVar = [
        ("kind", ct.c_int32),
        ("integer", ct.c_int64),
        ("real", ct.c_double),
        ("data", ct.c_void_p),
        ("count", ct.c_size_t),
    ]


_Callback = ct.CFUNCTYPE(
    ct.c_int, ct.c_void_p, ct.c_int, ct.POINTER(Value), ct.POINTER(ct.c_void_p)
)


class Call(ct.Structure):
    """One synchronous method invocation and its optional caller-owned callback."""

    _fields_: ClassVar = [
        ("arguments", ct.POINTER(Value)),
        ("count", ct.c_size_t),
        ("callback", _Callback),
        ("context", ct.c_void_p),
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
        "value_view": (ct.POINTER(Value), [handle]),
        "value_free": (None, [handle]),
        "value_copy": (status, [ct.POINTER(Value), out_handle]),
        "tensor_retain": (handle, [handle]),
        "tensor_free": (None, [handle]),
        "object_retain": (handle, [handle]),
        "object_free": (None, [handle]),
        "object_type": (string, [handle]),
    }
    for symbol, (return_type, argument_types) in signatures.items():
        function: Any = getattr(library, "torchfea_" + symbol)
        function.restype = return_type
        function.argtypes = argument_types
    return library


lib: ct.CDLL = _load_library()


def check(status: int) -> None:
    """
    Raises RuntimeError with the thread-local error message from a direct C call.

    Args:
        status: Status code returned by the native C interface.
    """
    if status:
        raise RuntimeError(lib.torchfea_library_error().decode(errors="replace"))


class _NativeHandler(logging.Handler):
    """Forward Python log records to the native logger."""

    def emit(self, record: logging.LogRecord) -> None:
        """
        Forwards a formatted Python record to the same sinks as the native solver.

        Args:
            record: Python log record to forward.
        """
        try:
            check(
                lib.torchfea_logger_log(
                    record.levelno, record.name.encode(), self.format(record).encode()
                )
            )
        except Exception as error:
            # Match StreamHandler's recursion handling for user-provided formatters.
            if isinstance(error, RecursionError):
                raise
            self.handleError(record)


_logger: logging.Logger = logging.getLogger("torchfea")
_handler: _NativeHandler = _NativeHandler()


def enable_logging(
    level: int = logging.INFO,
    log_file: str | os.PathLike[str] | None = None,
    file_log_level: int = logging.INFO,
) -> logging.Logger:
    """
    Configures stderr and optional append-only file logging for all TorchFEA models.

    Args:
        level: Minimum severity accepted by the logger.
        log_file: Optional path for file logging.
        file_log_level: Minimum severity written to the log file.

    Returns:
        The configured TorchFEA logger.
    """
    path: bytes | None = os.fsencode(log_file) if log_file else None
    check(lib.torchfea_logger_enable(level, path, file_log_level))
    _logger.setLevel(min(level, file_log_level) if path else level)
    _logger.addHandler(_handler)
    return _logger


def disable_logging() -> None:
    """Closes the native log file and stops TorchFEA output to its configured sinks."""
    lib.torchfea_logger_disable()


# PyTorch's AOTI interop lends an owned heap at::Tensor, including its autograd metadata.
# DLPack remains available in the same C ABI for other language runtimes.
_pointer = ct.pythonapi.PyCapsule_GetPointer
_pointer.argtypes = [ct.py_object, ct.c_char_p]
_pointer.restype = ct.c_void_p
_capsule = ct.pythonapi.PyCapsule_New
_capsule.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
_capsule.restype = ct.py_object


def _pack(value: Any, owners: list, tensors: list) -> Value:
    """Borrow host arguments and retain their storage until the native call returns."""
    if isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray):
        value = torch.as_tensor(value, device="cpu")
    if value is None:
        return Value()
    if isinstance(value, bool):
        return Value(1, value)
    if isinstance(value, int):
        return Value(2, value)
    if isinstance(value, float):
        return Value(3, 0, value)
    if isinstance(value, torch.device):
        value = str(value)
    if isinstance(value, str):
        text = value.encode("utf-8")
        span = ct.c_char_p(text)
        owners.append(span)
        return Value(4, 0, 0, ct.cast(span, ct.c_void_p), len(text))
    if isinstance(value, torch.Tensor):
        cap = torch._C._aoti.unsafe_alloc_void_ptr_from_tensor(value)
        ptr = _pointer(cap, None)
        tensors.append(ptr)
        return Value(5, 0, 0, ptr)
    if isinstance(value, Object):
        return Value(9, 0, 0, value._handle)
    if isinstance(value, Mapping):
        children = [item for pair in value.items() for item in pair]
        kind = 8
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        children = value
        kind = 7 if isinstance(value, tuple) else 6
    else:
        raise TypeError(f"Unsupported C ABI argument {type(value).__name__}")
    span = (Value * len(children))(*(_pack(item, owners, tensors) for item in children))
    owners.append(span)
    return Value(kind, 0, 0, ct.cast(span, ct.c_void_p), len(value))


def take_tensor(ptr: int) -> torch.Tensor:
    """Consume an owned LibTorch tensor handle, preserving its storage and autograd graph."""
    if not ptr:
        raise MemoryError
    try:
        cap = _capsule(ptr, None, None)
    except BaseException:
        lib.torchfea_tensor_free(ptr)
        raise
    return torch._C._aoti.alloc_tensor_by_stealing_from_void_ptr(cap)


def _unpack(value: Value) -> Any:
    """Copy scalars and retain tensors or native objects before releasing a result."""
    kind = value.kind
    if kind == 0:
        return None
    if kind == 1:
        return bool(value.integer)
    if kind == 2:
        return value.integer
    if kind == 3:
        return value.real
    if kind == 4:
        return ct.string_at(value.data, value.count).decode("utf-8")
    if kind == 5:
        ptr = lib.torchfea_tensor_retain(value.data)
        return take_tensor(ptr)
    if kind == 9:
        cls = _classes[lib.torchfea_object_type(value.data).decode()]
        obj = cls.__new__(cls)
        obj._attach(lib.torchfea_object_retain(value.data))
        return obj
    items = ct.cast(value.data, ct.POINTER(Value))
    if kind == 8:
        return {
            _unpack(items[2 * i]): _unpack(items[2 * i + 1]) for i in range(value.count)
        }
    values = [_unpack(items[i]) for i in range(value.count)]
    return tuple(values) if kind == 7 else values


def _check_value_call(status: int) -> None:
    """Raise the Python exception associated with a value-call status."""
    if status:
        error = {1: ValueError, 3: IndexError}.get(status, RuntimeError)
        raise error(lib.torchfea_library_error().decode())


def _invoke(function: Any, args: tuple, callback: Any = None) -> Any:
    """Lend an argument tree and take ownership of the returned tree."""
    owners, tensors, errors = [], [], []
    output = ct.c_void_p()

    def handle(context: int, which: int, incoming: Any, outgoing: Any) -> int:
        """Invoke a user-defined method and transfer its returned tensor references to C++."""
        temporary_owners: list = []
        temporary_tensors: list = []
        try:
            result = callback(which, _unpack(incoming.contents))
            reply = _pack(result, temporary_owners, temporary_tensors)
            _check_value_call(lib.torchfea_value_copy(ct.byref(reply), outgoing))
            return 1
        except BaseException as exc:  # noqa: BLE001 - propagate every Python exception across ctypes safely.
            errors.append(exc)
            return 0
        finally:
            for tensor in temporary_tensors:
                lib.torchfea_tensor_free(tensor)

    try:
        span = (Value * len(args))(*(_pack(x, owners, tensors) for x in args))
        call = Call(
            span, len(args), _Callback(handle) if callback else _Callback(), None
        )
        status = function(ct.byref(call), ct.byref(output))
        if errors:
            raise errors[0]
        _check_value_call(status)
        return _unpack(lib.torchfea_value_view(output).contents)
    finally:
        lib.torchfea_value_free(output)
        for tensor in tensors:
            lib.torchfea_tensor_free(tensor)


def _method(name: str) -> Any:
    """Bind one explicitly exported class method of the native library."""
    function = getattr(lib, "torchfea_" + name)
    function.restype = ct.c_int
    function.argtypes = [ct.POINTER(Call), ct.POINTER(ct.c_void_p)]

    def invoke(*args: Any, callback: Any = None) -> Any:
        """Invoke the bound method with a temporary argument and callback scope."""
        return _invoke(function, args, callback)

    return invoke


def _getter(name: str) -> Any:
    """Bind a member getter and implement the missing-attribute protocol."""
    native = _method(name)

    def read(receiver: Object) -> Any:
        """Read the member, exposing an uninitialized value as a missing attribute."""
        try:
            return native(receiver)
        except IndexError as error:
            raise AttributeError(name) from error

    return read


class Object:
    """Own an opaque editable model or sparse factorization handle."""

    __slots__ = ("__weakref__", "_handle", "_release")

    _create: ClassVar[Any]
    _handle: int
    _release: weakref.finalize

    def __init__(self, *args: Any) -> None:
        """Create and take ownership of a native instance of this class.

        Args:
            args: Positional arguments of the corresponding C ABI constructor.
        """
        source = self._create(*args)
        self._attach(source._handle)
        source._release.detach()

    def _attach(self, handle: int) -> None:
        """Take ownership of one C ABI object reference."""
        if not handle:
            raise MemoryError
        self._handle = handle
        self._release = weakref.finalize(self, lib.torchfea_object_free, handle)


class DefinitionFields(Object):
    """Native DefinitionFields handle and its C ABI methods."""

    __slots__ = ()
    _create = staticmethod(_method("definition_fields_create"))

    named_surface = _method("definition_fields_named_surface")
    set_connectivity = _method("definition_fields_set_connectivity")
    append_connectivity = _method("definition_fields_append_connectivity")
    set_faces = _method("definition_fields_set_faces")
    faces = _method("definition_fields_faces")
    set_face = _method("definition_fields_set_face")
    set_midpoints = _method("definition_fields_set_midpoints")
    midpoint_keys = _method("definition_fields_midpoint_keys")
    midpoint = _method("definition_fields_midpoint")
    set_midpoint = _method("definition_fields_set_midpoint")
    class_name = _method("definition_fields_class_name")
    set_indices = _method("definition_fields_set_indices")
    names = _method("definition_fields_names")
    get = _method("definition_fields_get")
    set = _method("definition_fields_set")
    set_tables = _method("definition_fields_set_tables")
    material_contributions = _method("definition_fields_material_contributions")
    merge_blocks = _method("definition_fields_merge_blocks")
    elevate_blocks = _method("definition_fields_elevate_blocks")
    surface_cells = _method("definition_fields_surface_cells")
    table_names = _method("definition_fields_table_names")
    table = _method("definition_fields_table")
    set_table = _method("definition_fields_set_table")
    erase_table = _method("definition_fields_erase_table")
    children = _method("definition_fields_children")
    set_children = _method("definition_fields_set_children")
    copy_fields = _method("definition_fields_copy_fields")
    identity = _method("definition_fields_identity")


class DefinitionRegistry(Object):
    """Native DefinitionRegistry handle and its C ABI methods."""

    __slots__ = ()
    _create = staticmethod(_method("definition_registry_create"))

    names = _method("definition_registry_names")
    name_at = _method("definition_registry_name_at")
    index_of = _method("definition_registry_index_of")
    size = _method("definition_registry_size")
    contains = _method("definition_registry_contains")
    get = _method("definition_registry_get")
    add = _method("definition_registry_add")
    replace = _method("definition_registry_replace")
    erase = _method("definition_registry_erase")


class AssemblyDefinition(Object):
    """Native AssemblyDefinition handle and its C ABI methods."""

    __slots__ = ()
    _create = staticmethod(_method("assembly_definition_create"))

    registry = _method("assembly_definition_registry")
    resolve = _method("assembly_definition_resolve")
    compile = _method("assembly_definition_compile")
    material_snapshot = _method("assembly_definition_material_snapshot")
    initialize_layout = _method("assembly_definition_initialize_layout")
    nodes = _method("assembly_definition_nodes")
    expand = _method("assembly_definition_expand")
    reduce = _method("assembly_definition_reduce")
    plan_constraints = _method("assembly_definition_plan_constraints")
    constraint_names = _method("assembly_definition_constraint_names")
    work_conditions = _method("assembly_definition_work_conditions")
    set_work_conditions = _method("assembly_definition_set_work_conditions")
    offsets = _method("assembly_definition_offsets")
    coordinates = _method("assembly_definition_coordinates")
    set_coordinates = _method("assembly_definition_set_coordinates")
    parameters = _method("assembly_definition_parameters")


class PardisoLU(Object):
    """Native PardisoLU handle and its C ABI methods."""

    __slots__ = ()
    _create = staticmethod(_method("pardiso_lu_create"))

    solve = _method("pardiso_lu_solve")


_classes = {
    "DefinitionFields": DefinitionFields,
    "DefinitionRegistry": DefinitionRegistry,
    "AssemblyDefinition": AssemblyDefinition,
    "PardisoLU": PardisoLU,
}
# Named C entry points for editable model properties and tensor operations.
arruda_boyce_get_mu = _getter("arruda_boyce_get_mu")
arruda_boyce_set_mu = _method("arruda_boyce_set_mu")
arruda_boyce_get_n = _getter("arruda_boyce_get_n")
arruda_boyce_set_n = _method("arruda_boyce_set_n")
arruda_boyce_get_kappa = _getter("arruda_boyce_get_kappa")
arruda_boyce_set_kappa = _method("arruda_boyce_set_kappa")
assembly_get_initial_coordinates = _getter("assembly_get_initial_coordinates")
assembly_set_initial_coordinates = _method("assembly_set_initial_coordinates")
assembly_get_mass_matrix_indices = _getter("assembly_get_mass_matrix_indices")
assembly_set_mass_matrix_indices = _method("assembly_set_mass_matrix_indices")
assembly_get_mass_matrix_values = _getter("assembly_get_mass_matrix_values")
assembly_set_mass_matrix_values = _method("assembly_set_mass_matrix_values")
base_element_get_elems = _getter("base_element_get_elems")
base_element_set_elems = _method("base_element_set_elems")
base_element_get_elems_index = _getter("base_element_get_elems_index")
base_element_set_elems_index = _method("base_element_set_elems_index")
base_element_get_density = _getter("base_element_get_density")
base_element_set_density = _method("base_element_set_density")
base_element_get_gaussian_weight = _getter("base_element_get_gaussian_weight")
base_element_set_gaussian_weight = _method("base_element_set_gaussian_weight")
base_element_get_indices_force = _getter("base_element_get_indices_force")
base_element_set_indices_force = _method("base_element_set_indices_force")
base_element_get_indices_matrix = _getter("base_element_get_indices_matrix")
base_element_set_indices_matrix = _method("base_element_set_indices_matrix")
base_element_get_index_matrix_coalesce = _getter(
    "base_element_get_index_matrix_coalesce"
)
base_element_set_index_matrix_coalesce = _method(
    "base_element_set_index_matrix_coalesce"
)
base_element_get_materials = _getter("base_element_get_materials")
base_element_set_materials = _method("base_element_set_materials")
base_obj_get_enabled = _getter("base_obj_get_enabled")
base_obj_set_enabled = _method("base_obj_set_enabled")
base_obj_get_index_start = _getter("base_obj_get_index_start")
base_obj_set_index_start = _method("base_obj_set_index_start")
base_obj_get_rgc_requirements = _getter("base_obj_get_rgc_requirements")
base_obj_set_rgc_requirements = _method("base_obj_set_rgc_requirements")
base_obj_get_rgc_index = _getter("base_obj_get_rgc_index")
base_obj_set_rgc_index = _method("base_obj_set_rgc_index")
boundary_condition_get_instance_name = _getter("boundary_condition_get_instance_name")
boundary_condition_set_instance_name = _method("boundary_condition_set_instance_name")
boundary_condition_get_index_do_f = _getter("boundary_condition_get_index_do_f")
boundary_condition_set_index_do_f = _method("boundary_condition_set_index_do_f")
boundary_condition_get_set_nodes_name = _getter("boundary_condition_get_set_nodes_name")
boundary_condition_set_set_nodes_name = _method("boundary_condition_set_set_nodes_name")
boundary_condition_get_constraint_index = _getter(
    "boundary_condition_get_constraint_index"
)
boundary_condition_set_constraint_index = _method(
    "boundary_condition_set_constraint_index"
)
boundary_condition_get_index_nodes = _getter("boundary_condition_get_index_nodes")
boundary_condition_set_index_nodes = _method("boundary_condition_set_index_nodes")
boundary_condition_rp_get_rp_name = _getter("boundary_condition_rp_get_rp_name")
boundary_condition_rp_set_rp_name = _method("boundary_condition_rp_set_rp_name")
boundary_condition_rp_get_index_do_f = _getter("boundary_condition_rp_get_index_do_f")
boundary_condition_rp_set_index_do_f = _method("boundary_condition_rp_set_index_do_f")
boundary_condition_rp_get_constraint_index = _getter(
    "boundary_condition_rp_get_constraint_index"
)
boundary_condition_rp_set_constraint_index = _method(
    "boundary_condition_rp_set_constraint_index"
)
couple_get_rp_name = _getter("couple_get_rp_name")
couple_set_rp_name = _method("couple_set_rp_name")
couple_get_instance_name = _getter("couple_get_instance_name")
couple_set_instance_name = _method("couple_set_instance_name")
couple_get_set_nodes_name = _getter("couple_get_set_nodes_name")
couple_set_set_nodes_name = _method("couple_set_set_nodes_name")
couple_get_couple_index = _getter("couple_get_couple_index")
couple_set_couple_index = _method("couple_set_couple_index")
couple_get_rp_index = _getter("couple_get_rp_index")
couple_set_rp_index = _method("couple_set_rp_index")
couple_get_index_nodes = _getter("couple_get_index_nodes")
couple_set_index_nodes = _method("couple_set_index_nodes")
couple_get_instance_rgc_index = _getter("couple_get_instance_rgc_index")
couple_set_instance_rgc_index = _method("couple_set_instance_rgc_index")
couple_get_node_lookup = _getter("couple_get_node_lookup")
couple_set_node_lookup = _method("couple_set_node_lookup")
couple_get_ref_location = _getter("couple_get_ref_location")
couple_set_ref_location = _method("couple_set_ref_location")
dynamic_explicit_solver_get_time_end = _getter("dynamic_explicit_solver_get_time_end")
dynamic_explicit_solver_set_time_end = _method("dynamic_explicit_solver_set_time_end")
dynamic_explicit_solver_get_time_per_storage = _getter(
    "dynamic_explicit_solver_get_time_per_storage"
)
dynamic_explicit_solver_set_time_per_storage = _method(
    "dynamic_explicit_solver_set_time_per_storage"
)
dynamic_explicit_solver_get_next_storage_time = _getter(
    "dynamic_explicit_solver_get_next_storage_time"
)
dynamic_explicit_solver_set_next_storage_time = _method(
    "dynamic_explicit_solver_set_next_storage_time"
)
dynamic_explicit_solver_get_delta_t = _getter("dynamic_explicit_solver_get_delta_t")
dynamic_explicit_solver_set_delta_t = _method("dynamic_explicit_solver_set_delta_t")
dynamic_explicit_solver_get_gc = _getter("dynamic_explicit_solver_get_gc")
dynamic_explicit_solver_set_gc = _method("dynamic_explicit_solver_set_gc")
dynamic_implicit_solver_get_time_end = _getter("dynamic_implicit_solver_get_time_end")
dynamic_implicit_solver_set_time_end = _method("dynamic_implicit_solver_set_time_end")
dynamic_implicit_solver_get_delta_t = _getter("dynamic_implicit_solver_get_delta_t")
dynamic_implicit_solver_set_delta_t = _method("dynamic_implicit_solver_set_delta_t")
dynamic_implicit_solver_get_beta = _getter("dynamic_implicit_solver_get_beta")
dynamic_implicit_solver_set_beta = _method("dynamic_implicit_solver_set_beta")
dynamic_implicit_solver_get_gamma = _getter("dynamic_implicit_solver_get_gamma")
dynamic_implicit_solver_set_gamma = _method("dynamic_implicit_solver_set_gamma")
dynamic_implicit_solver_get_maximum_iteration = _getter(
    "dynamic_implicit_solver_get_maximum_iteration"
)
dynamic_implicit_solver_set_maximum_iteration = _method(
    "dynamic_implicit_solver_set_maximum_iteration"
)
dynamic_implicit_solver_get_tol_error = _getter("dynamic_implicit_solver_get_tol_error")
dynamic_implicit_solver_set_tol_error = _method("dynamic_implicit_solver_set_tol_error")
dynamic_implicit_solver_get_gc = _getter("dynamic_implicit_solver_get_gc")
dynamic_implicit_solver_set_gc = _method("dynamic_implicit_solver_set_gc")
element_3_d_get_d_nw = _getter("element_3_d_get_d_nw")
element_3_d_set_d_nw = _method("element_3_d_set_d_nw")
element_3_d_get_shape_function_d0_gaussian = _getter(
    "element_3_d_get_shape_function_d0_gaussian"
)
element_3_d_set_shape_function_d0_gaussian = _method(
    "element_3_d_set_shape_function_d0_gaussian"
)
element_3_d_get_shape_function_d1_gaussian = _getter(
    "element_3_d_get_shape_function_d1_gaussian"
)
element_3_d_set_shape_function_d1_gaussian = _method(
    "element_3_d_set_shape_function_d1_gaussian"
)
element_3_d_get_shape_function_d2_gaussian = _getter(
    "element_3_d_get_shape_function_d2_gaussian"
)
element_3_d_set_shape_function_d2_gaussian = _method(
    "element_3_d_set_shape_function_d2_gaussian"
)
gent_get_mu = _getter("gent_get_mu")
gent_set_mu = _method("gent_set_mu")
gent_get_jm = _getter("gent_get_jm")
gent_set_jm = _method("gent_set_jm")
gent_get_kappa = _getter("gent_get_kappa")
gent_set_kappa = _method("gent_set_kappa")
instance_get_part_name = _getter("instance_get_part_name")
instance_set_part_name = _method("instance_set_part_name")
instance_get_translation = _getter("instance_get_translation")
instance_set_translation = _method("instance_set_translation")
instance_get_rotation = _getter("instance_get_rotation")
instance_set_rotation = _method("instance_set_rotation")
instance_get_rotation_matrix = _getter("instance_get_rotation_matrix")
instance_set_rotation_matrix = _method("instance_set_rotation_matrix")
instance_get_part = _getter("instance_get_part")
instance_set_part = _method("instance_set_part")
linear_elastic_get_e = _getter("linear_elastic_get_e")
linear_elastic_set_e = _method("linear_elastic_set_e")
linear_elastic_get_nu = _getter("linear_elastic_get_nu")
linear_elastic_set_nu = _method("linear_elastic_set_nu")
linear_elastic_get_lambda = _getter("linear_elastic_get_lambda")
linear_elastic_set_lambda = _method("linear_elastic_set_lambda")
linear_elastic_get_mu = _getter("linear_elastic_get_mu")
linear_elastic_set_mu = _method("linear_elastic_set_mu")
materials_base_get_type = _getter("materials_base_get_type")
materials_base_set_type = _method("materials_base_set_type")
mooney_rivlin_get_c10 = _getter("mooney_rivlin_get_c10")
mooney_rivlin_set_c10 = _method("mooney_rivlin_set_c10")
mooney_rivlin_get_c01 = _getter("mooney_rivlin_get_c01")
mooney_rivlin_set_c01 = _method("mooney_rivlin_set_c01")
mooney_rivlin_get_kappa = _getter("mooney_rivlin_get_kappa")
mooney_rivlin_set_kappa = _method("mooney_rivlin_set_kappa")
neo_hookean_get_mu = _getter("neo_hookean_get_mu")
neo_hookean_set_mu = _method("neo_hookean_set_mu")
neo_hookean_get_kappa = _getter("neo_hookean_get_kappa")
neo_hookean_set_kappa = _method("neo_hookean_set_kappa")
ogden_get_mu = _getter("ogden_get_mu")
ogden_set_mu = _method("ogden_set_mu")
ogden_get_alpha = _getter("ogden_get_alpha")
ogden_set_alpha = _method("ogden_set_alpha")
ogden_get_kappa = _getter("ogden_get_kappa")
ogden_set_kappa = _method("ogden_set_kappa")
part_get_nodes = _getter("part_get_nodes")
part_set_nodes = _method("part_set_nodes")
part_get_exterior_surface = _getter("part_get_exterior_surface")
part_set_exterior_surface = _method("part_set_exterior_surface")
part_get_mass_matrix_indices = _getter("part_get_mass_matrix_indices")
part_set_mass_matrix_indices = _method("part_set_mass_matrix_indices")
part_get_mass_matrix_values = _getter("part_get_mass_matrix_values")
part_set_mass_matrix_values = _method("part_set_mass_matrix_values")
part_get_mid_pt_idxmap_torch = _getter("part_get_mid_pt_idxmap_torch")
part_set_mid_pt_idxmap_torch = _method("part_set_mid_pt_idxmap_torch")
part_get_surfaces = _getter("part_get_surfaces")
part_set_surfaces = _method("part_set_surfaces")
part_get_elems = _getter("part_get_elems")
part_set_elems = _method("part_set_elems")
static_implicit_solver_get_maximum_iteration = _getter(
    "static_implicit_solver_get_maximum_iteration"
)
static_implicit_solver_set_maximum_iteration = _method(
    "static_implicit_solver_set_maximum_iteration"
)
static_implicit_solver_get_tol_error = _getter("static_implicit_solver_get_tol_error")
static_implicit_solver_set_tol_error = _method("static_implicit_solver_set_tol_error")
static_implicit_solver_get_initial_increment = _getter(
    "static_implicit_solver_get_initial_increment"
)
static_implicit_solver_set_initial_increment = _method(
    "static_implicit_solver_set_initial_increment"
)
static_implicit_solver_get_maximum_increment = _getter(
    "static_implicit_solver_get_maximum_increment"
)
static_implicit_solver_set_maximum_increment = _method(
    "static_implicit_solver_set_maximum_increment"
)
static_implicit_solver_get_minimum_increment = _getter(
    "static_implicit_solver_get_minimum_increment"
)
static_implicit_solver_set_minimum_increment = _method(
    "static_implicit_solver_set_minimum_increment"
)
static_implicit_solver_get_maximum_cutbacks = _getter(
    "static_implicit_solver_get_maximum_cutbacks"
)
static_implicit_solver_set_maximum_cutbacks = _method(
    "static_implicit_solver_set_maximum_cutbacks"
)
static_implicit_solver_get_cutback_factor = _getter(
    "static_implicit_solver_get_cutback_factor"
)
static_implicit_solver_set_cutback_factor = _method(
    "static_implicit_solver_set_cutback_factor"
)
static_implicit_solver_get_growth_factor = _getter(
    "static_implicit_solver_get_growth_factor"
)
static_implicit_solver_set_growth_factor = _method(
    "static_implicit_solver_set_growth_factor"
)
static_implicit_solver_get_device = _getter("static_implicit_solver_get_device")
static_implicit_solver_set_device = _method("static_implicit_solver_set_device")
yeoh_get_c1 = _getter("yeoh_get_c1")
yeoh_set_c1 = _method("yeoh_set_c1")
yeoh_get_c2 = _getter("yeoh_get_c2")
yeoh_set_c2 = _method("yeoh_set_c2")
yeoh_get_c3 = _getter("yeoh_get_c3")
yeoh_set_c3 = _method("yeoh_set_c3")
yeoh_get_kappa = _getter("yeoh_get_kappa")
yeoh_set_kappa = _method("yeoh_set_kappa")
surfaces_get_initialized = _getter("surfaces_get_initialized")
surfaces_set_initialized = _method("surfaces_set_initialized")
reference_point_get_node = _getter("reference_point_get_node")
reference_point_set_node = _method("reference_point_set_node")
assembly_get_parts = _getter("assembly_get_parts")
assembly_get_instances = _getter("assembly_get_instances")
assembly_get_loads = _getter("assembly_get_loads")
assembly_get_boundaries = _getter("assembly_get_boundaries")
assembly_get_constraints = _getter("assembly_get_constraints")
assembly_get_reference_points = _getter("assembly_get_reference_points")


part_get_node_set = _method("part_get_node_set")
part_set_node_set = _method("part_set_node_set")
part_list_node_set_names = _method("part_list_node_set_names")
part_erase_node_set = _method("part_erase_node_set")
part_replace_set_nodes = _method("part_replace_set_nodes")
part_get_element_set = _method("part_get_element_set")
part_set_element_set = _method("part_set_element_set")
part_list_element_set_names = _method("part_list_element_set_names")
part_erase_element_set = _method("part_erase_element_set")
part_replace_set_elements = _method("part_replace_set_elements")
base_element_get_material_rows = _method("base_element_get_material_rows")
base_element_set_material_rows = _method("base_element_set_material_rows")
base_element_list_material_rows_names = _method("base_element_list_material_rows_names")
base_element_erase_material_rows = _method("base_element_erase_material_rows")
base_element_replace_material_element_indices = _method(
    "base_element_replace_material_element_indices"
)
surfaces_list_names = _method("surfaces_list_names")
surfaces_erase = _method("surfaces_erase")
surfaces_get_connectivity = _method("surfaces_get_connectivity")


assembly_set_parts = _method("assembly_set_parts")
assembly_set_instances = _method("assembly_set_instances")
assembly_set_loads = _method("assembly_set_loads")
assembly_set_boundaries = _method("assembly_set_boundaries")
assembly_set_constraints = _method("assembly_set_constraints")
assembly_set_reference_points = _method("assembly_set_reference_points")
surfaces_set_connectivity = _method("surfaces_set_connectivity")
surfaces_append_connectivity = _method("surfaces_append_connectivity")
surfaces_replace_faces = _method("surfaces_replace_faces")
surfaces_get_face = _method("surfaces_get_face")
surfaces_set_face = _method("surfaces_set_face")
part_get_midpoint = _method("part_get_midpoint")
part_list_midpoints = _method("part_list_midpoints")
part_set_midpoint = _method("part_set_midpoint")
part_replace_midpoints = _method("part_replace_midpoints")
part_get_named_surface = _method("part_get_named_surface")

materials_base_get_parameters = _method("materials_base_get_parameters")
base_obj_init = _method("base_obj_init")
archive_native_members = _method("archive_native_members")
base_load_get_parameters = _method("base_load_get_parameters")
base_load_set_parameters = _method("base_load_set_parameters")
base_load_init = _method("base_load_init")
continuous_load_init = _method("continuous_load_init")
body_force_init = _method("body_force_init")
pressure_init = _method("pressure_init")
concentrate_force_init = _method("concentrate_force_init")
moment_init = _method("moment_init")
boundary_condition_init = _method("boundary_condition_init")
boundary_condition_rp_init = _method("boundary_condition_rp_init")
couple_init = _method("couple_init")
reference_point_init = _method("reference_point_init")
instance_init = _method("instance_init")
surfaces_init = _method("surfaces_init")
part_init = _method("part_init")
base_element_init = _method("base_element_init")
neo_hookean_init = _method("neo_hookean_init")
linear_elastic_init = _method("linear_elastic_init")
mooney_rivlin_init = _method("mooney_rivlin_init")
yeoh_init = _method("yeoh_init")
gent_init = _method("gent_init")
arruda_boyce_init = _method("arruda_boyce_init")
ogden_init = _method("ogden_init")
dynamic_explicit_solver_init = _method("dynamic_explicit_solver_init")
dynamic_implicit_solver_init = _method("dynamic_implicit_solver_init")
static_implicit_solver_init = _method("static_implicit_solver_init")

neo_hookean_set_shear_modulus = _method("neo_hookean_set_shear_modulus")
neo_hookean_set_bulk_modulus = _method("neo_hookean_set_bulk_modulus")
adjoint_load_views = _method("static_solver_adjoint_load_views")
archived_nodes = _method("assembly_archived_nodes")
assembly_field = _method("assembly_evaluate_tensor_field")
cell_coefficients = _method("element_cell_coefficients")
cell_data = _method("element_cell_data")
cell_indices = _method("element_cell_indices")
cell_interpolate = _method("element_cell_interpolate")
collect_entries = _method("element_collect_entries")
condition_coordinate = _method("condition_modify_coordinate")
condition_masks = _method("condition_modify_masks")
conjugate_gradient = _method("sparse_solver_conjugate_gradient")
couple_dofs = _method("couple_get_dofs")
couple_response = _method("couple_modify_response")
critical_timestep = _method("dynamic_solver_critical_timestep")
deformation_gradient = _method("element_deformation_gradient")
disabled_instances = _method("assembly_disabled_instances")
display_faces = _method("element_display_faces")
element_data = _method("assembly_element_data")
equilibrium = _method("static_solver_equilibrium")
explicit_dynamics = _method("dynamic_solver_explicit_dynamics")
exterior_faces = _method("element_exterior_faces")
get_jacobian = _method("static_solver_get_jacobian")
get_jacobian_factorized = _method("static_solver_get_jacobian_factorized")
get_jacobian_sensitivity_multistep = _method(
    "static_solver_get_jacobian_sensitivity_multistep"
)
get_sensitivity = _method("static_solver_tensor_sensitivity")
get_stiffness_matrix = _method("static_solver_get_stiffness_matrix")
global_response = _method("element_global_response")
implicit_dynamics = _method("dynamic_solver_implicit_dynamics")
incremental_energy = _method("dynamic_solver_incremental_energy")
incremental_stiffness = _method("dynamic_solver_incremental_stiffness")
initialize_condition = _method("condition_initialize")
integrate_field = _method("element_integrate_field")
inverse_lumped_mass = _method("dynamic_solver_inverse_lumped_mass")
inverse_quaternion = _method("rotation_inverse_quaternion")
isotropic_constitutive = _method("material_isotropic_constitutive")
isotropic_energy = _method("material_isotropic_energy")
kinetic_energy = _method("dynamic_solver_kinetic_energy")
lame_parameters = _method("material_lame_parameters")
linear_elastic_constitutive = _method("material_linear_elastic_constitutive")
linear_elastic_energy = _method("material_linear_elastic_energy")
local_displacement = _method("element_local_displacement")
mark_components = _method("condition_mark_components")
material_invariants = _method("material_material_invariants")
material_rows = _method("element_material_rows")
merge_surface_cells = _method("element_merge_surface_cells")
named_load_jacobian = _method("static_solver_named_load_jacobian")
neo_constitutive = _method("material_neo_constitutive")
neo_energy = _method("material_neo_energy")
newmark_update = _method("dynamic_solver_newmark_update")
node_sets = _method("assembly_node_sets")
normalize_quaternion = _method("rotation_normalize_quaternion")
part_energy = _method("part_energy")
placed_nodes = _method("instance_placed_nodes")
placed_tables = _method("assembly_placed_tables")
potential_energy = _method("assembly_potential_energy")
quadratic_mesh = _method("element_quadratic_mesh")
quadrature_positions = _method("element_quadrature_positions")
quaternion_as_euler = _method("rotation_quaternion_as_euler")
quaternion_as_matrix = _method("rotation_quaternion_as_matrix")
quaternion_as_rotvec = _method("rotation_quaternion_as_rotvec")
quaternion_from_euler = _method("rotation_quaternion_from_euler")
quaternion_from_matrix = _method("rotation_quaternion_from_matrix")
quaternion_from_rotvec = _method("rotation_quaternion_from_rotvec")
quaternion_product = _method("rotation_quaternion_product")
reduced_coordinates = _method("assembly_reduced_coordinates")
reduced_mass = _method("assembly_reduced_mass")
redundant_coordinates = _method("assembly_redundant_coordinates")
rotate_vectors = _method("rotation_rotate_vectors")
rotation_derivatives = _method("rotation_rotation_derivatives")
select_faces = _method("element_select_faces")
skew_symmetric = _method("rotation_skew_symmetric")
solid_geometry = _method("element_solid_geometry")
solid_mass = _method("element_solid_mass")
solid_positions = _method("element_solid_positions")
solid_response = _method("element_solid_response")
solid_volume = _method("element_solid_volume")
solve_cg = _method("sparse_solver_conjugate_gradient_with_guess")
sum_regions = _method("material_sum_regions")
surface_jacobian = _method("element_surface_jacobian")
surface_normal = _method("element_surface_normal")
with_materials = _method("assembly_with_materials")
zero_coordinates = _method("assembly_zero_coordinates")
material_response = _method("element_material_response")
solid_stiffness = _method("element_solid_stiffness")
archive_fields = _method("archive_fields")
archive_traverse = _method("archive_traverse")
archive_encode_document = _method("archive_encode_document")
archive_decode_document = _method("archive_decode_document")
