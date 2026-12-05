"""ctypes declarations for the TorchFEA C99 ABI."""

import ctypes as ct
from contextlib import contextmanager
from importlib import metadata
import os
import sys
import weakref
from pathlib import Path

import torch  # Load the matching LibTorch runtime before the native library.


@contextmanager
def cpu_tensors():
    """Allocates Python model and callback tensors on the host for the duration of an API call."""
    with torch.device("cpu"):
        yield


def _packaged_mkl():
    """Load the oneMKL dispatcher from the active Python environment, including editable installs."""
    try:
        dist = metadata.distribution("mkl")
    except metadata.PackageNotFoundError:
        return None
    for file in dist.files or ():
        if file.name.startswith("libmkl_rt.so.") or (
            file.name.startswith("mkl_rt") and file.suffix.lower() == ".dll"
        ):
            path = dist.locate_file(file).resolve()
            if sys.platform == "win32":
                # The dispatcher loads additional DLLs on the first numerical call.
                directory = os.add_dll_directory(str(path.parent))
                try:
                    return ct.CDLL(str(path)), directory
                except OSError:
                    directory.close()
                    raise
            return ct.CDLL(str(path))
    return None


class Continuation(ct.Structure):
    _fields_ = [
        ("initial_increment", ct.c_double),
        ("maximum_increment", ct.c_double),
        ("minimum_increment", ct.c_double),
        ("cutback_factor", ct.c_double),
        ("growth_factor", ct.c_double),
        ("maximum_cutbacks", ct.c_int32),
    ]


class ResultInfo(ct.Structure):
    _fields_ = [
        ("node_count", ct.c_size_t),
        ("iterations", ct.c_int32),
        ("energy", ct.c_double),
        ("max_residual", ct.c_double),
    ]


class MeshView(ct.Structure):
    _fields_ = [
        ("node_count", ct.c_size_t),
        ("nodes", ct.c_void_p),
        ("element_count", ct.c_size_t),
        ("elements", ct.c_void_p),
        ("face_count", ct.c_size_t),
        ("faces", ct.c_void_p),
    ]


class ItemInfo(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("instance", ct.c_char_p),
        ("set_name", ct.c_char_p),
        ("value", ct.c_double),
        ("location", ct.c_double * 3),
        ("reference", ct.c_int32),
    ]


class Array(ct.Structure):
    """Borrows contiguous CPU double storage for the duration of a C call."""

    _fields_ = [("data", ct.c_void_p), ("count", ct.c_size_t)]

    @classmethod
    def borrow(cls, tensor):
        """Returns a checked view; callers retain the tensor until the call returns."""
        if (
            tensor.dtype != torch.float64
            or tensor.device.type != "cpu"
            or not tensor.is_contiguous()
        ):
            raise ValueError("Expected a contiguous CPU float64 tensor")
        return cls(tensor.data_ptr(), tensor.numel())


class InstanceMesh(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("coordinates", Array)]


class MeshTable(ct.Structure):
    _fields_ = [
        ("instance", ct.c_size_t),
        ("name", ct.c_char_p),
        ("cell_type", ct.c_char_p),
        ("indices", ct.c_void_p),
        ("count", ct.c_size_t),
    ]


class ModelHandle:
    def __init__(self, function, *arguments):
        """Takes ownership of the model created by a native constructor."""
        self.ptr = ct.c_void_p()
        check(function(*arguments, ct.byref(self.ptr)))
        weakref.finalize(self, lib.torchfea_free_model, self.ptr)

    def clone(self):
        """Copies the native configuration while sharing immutable geometry."""
        return ModelHandle(lib.torchfea_clone_model, self.ptr)

    @contextmanager
    def tensor_assembly(self):
        """Lends an immutable model snapshot to a LibTorch operator."""
        key = ct.c_int64()
        check(lib.torchfea_share_tensor_assembly(self.ptr, ct.byref(key)))
        try:
            yield key.value
        finally:
            lib.torchfea_release_tensor_assembly(key)


def _load_library():
    """Loads the native library and verifies the ABI before creating any handles."""
    name = {"win32": "torchfea.dll", "darwin": "libtorchfea.dylib"}.get(
        sys.platform, "libtorchfea.so"
    )
    override = os.getenv("TORCHFEA_LIBRARY")
    runtime = None if override else _packaged_mkl()
    library = ct.CDLL(str(override or Path(__file__).with_name(name)))
    library._mkl_runtime = runtime
    handle, string, size = ct.c_void_p, ct.c_char_p, ct.c_size_t
    out_handle, real, index = ct.POINTER(handle), ct.c_double, ct.c_int32
    status = ct.c_int
    library.torchfea_abi_version.restype = ct.c_uint32
    if library.torchfea_abi_version() != 2:
        raise ImportError(
            "TorchFEA requires native ABI 2; rebuild the library and Python package together"
        )
    signatures = {
        "abi_version": (ct.c_uint32, []),
        "error": (string, []),
        "enable_logging": (status, [index, string, index]),
        "disable_logging": (None, []),
        "log_message": (status, [index, string, string]),
        "create_assembly": (
            status,
            [ct.POINTER(InstanceMesh), size, ct.POINTER(MeshTable), size, out_handle],
        ),
        "set_instance_enabled": (status, [handle, string, ct.c_bool]),
        "input_text": (status, [handle, out_handle, ct.POINTER(size)]),
        "clone_model": (status, [handle, out_handle]),
        "solve_equilibrium": (
            status,
            [handle, handle, size, ct.POINTER(real), out_handle],
        ),
        "solve_from": (status, [handle, handle, size, real, out_handle]),
        "get_continuation": (status, [handle, ct.POINTER(Continuation)]),
        "set_continuation": (status, [handle, ct.POINTER(Continuation)]),
        "result_convergence": (
            status,
            [handle, ct.POINTER(ct.c_bool), ct.POINTER(real)],
        ),
        "result_timings": (status, [handle, index, handle, size, ct.POINTER(size)]),
        "get_solver_options": (status, [handle, ct.POINTER(real), ct.POINTER(index)]),
        "set_solver_device": (status, [handle, string]),
        "set_solver_options": (status, [handle, real, index]),
        "mesh_cells": (
            status,
            [handle, string, out_handle, ct.POINTER(size), ct.POINTER(size)],
        ),
        "mesh": (status, [handle, string, ct.POINTER(MeshView)]),
        "instance_name": (status, [handle, ct.POINTER(string)]),
        "positions": (status, [handle, handle, size, handle, size]),
        "item_count": (status, [handle, ct.c_int, ct.POINTER(size)]),
        "get_item_info": (status, [handle, ct.c_int, size, ct.POINTER(ItemInfo)]),
        "add_vector_load": (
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
        "set_node_set": (status, [handle, string, ct.POINTER(ct.c_int32), size, index]),
        "set_load_parameters": (status, [handle, size, Array]),
        "load_kind": (status, [handle, size, ct.POINTER(ct.c_int32)]),
        "set_pressure": (status, [handle, size, real]),
        "add_boundary_components": (
            status,
            [handle, string, string, index, index, string],
        ),
        "add_named_boundary": (status, [handle, string, string, string]),
        "add_named_reference": (
            status,
            [handle, real, real, real, string, ct.POINTER(index)],
        ),
        "add_named_couple": (status, [handle, string, string, index, string]),
        "save_model_options": (status, [handle, string, ct.c_bool]),
        "load_result": (status, [string, out_handle]),
        "result_time": (status, [handle, ct.POINTER(real)]),
        "save_result": (status, [handle, string]),
        "coordinates": (status, [handle, handle, size, ct.POINTER(size)]),
        "with_nodes": (status, [handle, Array, out_handle]),
        "result_load_name": (status, [handle, size, ct.POINTER(string)]),
        "result_loads": (status, [handle, handle, size, ct.POINTER(size)]),
        "apply_material_snapshot": (status, [handle, ct.c_int64]),
        "share_tensor_assembly": (status, [handle, ct.POINTER(ct.c_int64)]),
        "release_tensor_assembly": (None, [ct.c_int64]),
        "read_inp_text": (status, [string, size, out_handle]),
        "inp_records": (
            status,
            [string, size, ct.POINTER(size), size, ct.POINTER(size)],
        ),
        "read_inp": (status, [string, out_handle]),
        "load_model": (status, [string, out_handle]),
        "free_model": (None, [handle]),
        "free_result": (None, [handle]),
        "add_pressure": (status, [handle, string, string, real, string]),
        "fix_nodes": (status, [handle, string, string]),
        "add_reference_point": (status, [handle, real, real, real, ct.POINTER(index)]),
        "couple": (status, [handle, string, string, index]),
        "save_model": (status, [handle, string]),
        "solve": (status, [handle, handle, size, real, string, out_handle]),
        "get_result_info": (status, [handle, ct.POINTER(ResultInfo)]),
        "displacement": (status, [handle, handle, size]),
    }
    for symbol, (return_type, argument_types) in signatures.items():
        function = getattr(library, "torchfea_" + symbol)
        function.restype = return_type
        function.argtypes = argument_types
    return library


lib = _load_library()


def check(status):
    """Raises a Python exception with the native thread-local error description."""
    if status:
        raise RuntimeError(lib.torchfea_error().decode(errors="replace"))
