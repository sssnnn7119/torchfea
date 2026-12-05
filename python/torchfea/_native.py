"""ctypes declarations for the TorchFEA C99 ABI."""
import ctypes as ct
from importlib import metadata
import os
import sys
from pathlib import Path

import torch  # Load the matching LibTorch runtime before the native library.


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


class ResultInfo(ct.Structure):
    _fields_ = [
        ("node_count", ct.c_size_t),
        ("iterations", ct.c_int32),
        ("energy", ct.c_double),
        ("max_residual", ct.c_double),
    ]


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
    signatures = {
        "abi_version": (ct.c_uint32, []),
        "error": (string, []),
        "read_inp": (status, [string, out_handle]),
        "load_model": (status, [string, out_handle]),
        "free_model": (None, [handle]),
        "free_result": (None, [handle]),
        "add_pressure": (status, [handle, string, string, real, string]),
        "fix_nodes": (status, [handle, string, string]),
        "add_reference_point": (status, [handle, real, real, real, ct.POINTER(index)]),
        "couple": (status, [handle, string, string, index]),
        "save_model": (status, [handle, string]),
        "solve": (status, [handle, handle, size, real, ct.c_bool, string, out_handle]),
        "get_result_info": (status, [handle, ct.POINTER(ResultInfo)]),
        "displacement": (status, [handle, handle, size]),
        "pressure_vjp": (status, [handle, handle, size, handle, size]),
    }
    for symbol, (return_type, argument_types) in signatures.items():
        function = getattr(library, "torchfea_" + symbol)
        function.restype = return_type
        function.argtypes = argument_types
    if library.torchfea_abi_version() != 1:
        raise ImportError("Incompatible TorchFEA native library")
    return library


lib = _load_library()


def check(status):
    """Raises a Python exception with the native thread-local error description."""
    if status:
        raise RuntimeError(lib.torchfea_error().decode(errors="replace"))
