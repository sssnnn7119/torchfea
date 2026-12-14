"""The only layer that touches ctypes pointers and the LibTorch ownership ABI."""

from __future__ import annotations

import ctypes as ct
import logging
import os
import sys
from pathlib import Path
from weakref import finalize

import torch

from ._runtime import prepare_runtime
from ._signatures import SIGNATURES


class Error(RuntimeError):
    """A TorchFEA native operation failed."""


class Options(ct.Structure):
    _fields_ = [
        ("maximum_iteration", ct.c_int32),
        ("tolerance", ct.c_double),
        ("initial_increment", ct.c_double),
        ("minimum_increment", ct.c_double),
        ("maximum_increment", ct.c_double),
        ("cutback_factor", ct.c_double),
        ("growth_factor", ct.c_double),
        ("maximum_cutbacks", ct.c_int32),
        ("maximum_step_length", ct.c_double),
        ("worker_devices", ct.POINTER(ct.c_char_p)),
        ("worker_count", ct.c_size_t),
    ]


class ResultInfo(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("backend", ct.c_char_p),
        ("execution_device", ct.c_char_p),
        ("factor", ct.c_double),
        ("converged", ct.c_int32),
        ("has_gc", ct.c_int32),
    ]


Ptr = ct.c_void_p
Apply = ct.CFUNCTYPE(ct.c_int, Ptr, Ptr, Ptr)
Objective = ct.CFUNCTYPE(ct.c_int, ct.POINTER(Ptr), ct.c_size_t, Ptr, ct.POINTER(Ptr))
_types = {
    "string": ct.c_char_p,
    "strings": ct.POINTER(ct.c_char_p),
    "tensors": ct.POINTER(Ptr),
    "indices": ct.POINTER(ct.c_int64),
    "doubles": ct.POINTER(ct.c_double),
    "int32_t": ct.c_int32,
    "int64_t": ct.c_int64,
    "size_t": ct.c_size_t,
    "uint8_t": ct.c_uint8,
    "uint64_t": ct.c_uint64,
    "double": ct.c_double,
    "apply": Apply,
    "objective": Objective,
    "pointer": Ptr,
    "options_in": ct.POINTER(Options),
    "options": Options,
    "result_info": ResultInfo,
}
_dll_dirs = []


def _library_path() -> Path:
    if path := os.environ.get("TORCHFEA_LIBRARY"):
        return Path(path).expanduser().resolve(strict=True)
    filename = {"win32": "torchfea.dll", "darwin": "libtorchfea.dylib"}.get(
        sys.platform, "libtorchfea.so"
    )
    package = Path(__file__).resolve().parent
    candidates = [package / filename]
    if (
        package.parent.name == "python"
        and (package.parents[1] / "CMakeLists.txt").is_file()
    ):
        build = package.parents[1] / "build"
        for folder in ("vscode", "native", "capi-release"):
            for config in ("", "Release", "RelWithDebInfo", "Debug"):
                candidates.append(build / folder / config / filename)
    for path in candidates:
        if path.is_file():
            return path
    raise ImportError(
        f"Cannot find {filename}. Build torchfea_capi or set TORCHFEA_LIBRARY to the shared library."
    )


def _load():
    directories = prepare_runtime(Path(torch.__file__).resolve().parent)
    if sys.platform == "win32":
        _dll_dirs.extend(os.add_dll_directory(str(path)) for path in directories)
    path = _library_path()
    try:
        return ct.CDLL(str(path))
    except OSError as error:
        raise ImportError(
            f"Could not load {path} with PyTorch {torch.__version__}: {error}"
        ) from error


_lib = _load()
_free = {}
_functions = {}
for _name, (_inputs, _outputs) in SIGNATURES.items():
    try:
        _fn = getattr(_lib, "torchfea_" + _name)
    except AttributeError as exc:
        raise ImportError(
            f"Outdated TorchFEA library {_lib._name}. Missing torchfea_{_name}. Rebuild torchfea_capi."
        ) from exc
    _args, _results = _inputs.split(), _outputs.split()
    _fn.argtypes = [_types.get(k, Ptr) for k in _args] + [
        ct.POINTER(_types.get(k, Ptr)) for k in _results
    ]
    if _name.startswith("destroy_"):
        _fn.restype = None
        _free[_inputs] = _fn
    elif _name == "function_Error_get_last_error":
        _fn.restype = ct.c_char_p
    else:
        _fn.restype = ct.c_int
        _functions[_name.removeprefix("function_")] = (_fn, _args, _results)


def load_library() -> ct.CDLL:
    """Return the loaded C API with all argument and result types configured."""
    return _lib


def _check(status):
    if status:
        text = _lib.torchfea_function_Error_get_last_error().decode(errors="replace")
        raise {1: ValueError, 2: KeyError, 3: OSError, 4: MemoryError}.get(
            status, Error
        )(text)


class Handle:
    """Own a C handle or keep the parent of a checked, borrowed view alive."""

    __slots__ = ("__weakref__", "address", "kind", "owner")

    def __init__(self, kind, address, owner=None, *, borrowed=False):
        self.kind = kind
        self.address = address
        self.owner = owner
        if not borrowed and kind in _free:
            finalize(self, _free[kind], address)

    def check(self, expected):
        if self.kind != expected:
            raise TypeError(f"Expected {expected}, received {self.kind}")
        current = self
        while current is not None:
            if not current.address:
                raise ReferenceError(f"The {self.kind} view has expired.")
            current = current.owner
        return self.address

    def expire(self):
        self.address = None


_get_pointer = ct.pythonapi.PyCapsule_GetPointer
_get_pointer.argtypes = (ct.py_object, ct.c_char_p)
_get_pointer.restype = Ptr
_capsule = ct.pythonapi.PyCapsule_New
_capsule.argtypes = (Ptr, ct.c_char_p, Ptr)
_capsule.restype = ct.py_object


def tensor_handle(value: torch.Tensor) -> int:
    """Transfer one independent at::Tensor handle to C, retaining the graph."""
    if not isinstance(value, torch.Tensor):
        raise TypeError("Expected a torch.Tensor")
    capsule = torch._C._aoti.unsafe_alloc_void_ptr_from_tensor(value)
    pointer = _get_pointer(capsule, None)
    result = Ptr()
    status = _lib.torchfea_function_Tensor_from_aten(pointer, ct.byref(result))
    if status:
        _lib.torchfea_destroy_AtenTensor(pointer)
        _check(status)
    return result.value


def tensor_value(handle: int) -> torch.Tensor:
    """Wrap a borrowed tensor. Its C handle stays with the caller."""
    pointer = Ptr()
    _check(_lib.torchfea_function_Tensor_to_aten(handle, ct.byref(pointer)))
    try:
        capsule = _capsule(pointer, None, None)
    except BaseException:
        _lib.torchfea_destroy_AtenTensor(pointer)
        raise
    return torch._C._aoti.alloc_tensor_by_stealing_from_void_ptr(capsule)


def _string(value):
    if isinstance(value, torch.device):
        value = str(value)
    data = os.fsencode(value)
    if b"\0" in data:
        raise ValueError("Embedded NUL in TorchFEA string")
    return data


def strings(values):
    return (ct.c_char_p * len(values))(*map(_string, values))


def indices(values, *, copy=False):
    """Use contiguous CPU int64 indices, with independent storage for model inputs."""
    data = (
        values
        if isinstance(values, torch.Tensor)
        else torch.as_tensor(values, device="cpu")
    )
    if data.numel() and (
        data.is_floating_point() or data.is_complex() or data.dtype == torch.bool
    ):
        raise TypeError("Indices must be integers")
    return data.to(
        device="cpu",
        dtype=torch.int64,
        copy=copy or not data.is_contiguous(),
        memory_format=torch.contiguous_format,
    )


def _input(kind, value, temporary):
    if value is None:
        return None
    if kind == "tensors":
        return (Ptr * len(value))(*(_input("tensor", t, temporary) for t in value))
    if kind == "tensor":
        result = tensor_handle(value)
        temporary.append(result)
        return result
    if kind not in _types:
        if not isinstance(value, Handle):
            raise TypeError(f"Expected a {kind} handle")
        return value.check(kind)
    if kind == "string":
        return _string(value)
    if kind == "strings":
        return strings(value)
    if kind == "indices":
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.int64
            or value.device.type != "cpu"
            or not value.is_contiguous()
        ):
            raise TypeError("Expected contiguous CPU int64 indices")
        return ct.cast(value.data_ptr(), ct.POINTER(ct.c_int64))
    if (
        kind in ("uint8_t", "int32_t", "int64_t", "size_t")
        and _types[kind](value).value != value
    ):
        raise OverflowError(f"Value {value} cannot fit {kind}")
    return value


def call(name, *args):
    """Marshal one call, release scoped inputs, then adopt its output slots."""
    fn, inputs, outputs = _functions[name]
    temporary = []
    results = [_types.get(kind, Ptr)() for kind in outputs]
    try:
        params = [_input(k, v, temporary) for k, v in zip(inputs, args, strict=True)]
        _check(fn(*params, *(ct.byref(value) for value in results)))
        values = []
        for kind, slot in zip(outputs, results):
            if kind == "tensor":
                value = tensor_value(slot.value) if slot.value else None
            elif kind not in _types:
                borrowed = kind not in _free or name == "FEAController_get_definition"
                value = (
                    Handle(
                        kind,
                        slot.value,
                        args[0] if borrowed else None,
                        borrowed=borrowed,
                    )
                    if slot.value
                    else None
                )
            elif kind == "string":
                value = slot.value.decode() if slot.value is not None else None
            elif kind in ("options", "result_info", "indices"):
                value = slot
            else:
                value = slot.value
            values.append(value)
    finally:
        for pointer in temporary:
            _free["tensor"](pointer)
        # Multi-output calls own every tensor slot even if wrapping one fails.
        for kind, slot in zip(outputs, results):
            if kind == "tensor" and slot.value:
                _free["tensor"](slot.value)
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def names(handle: Handle, prefix: str) -> list[str]:
    return [
        call(prefix + "_name", handle, i)
        for i in range(call(prefix + "_count", handle))
    ]


def enable_logging(
    level: int = logging.INFO,
    log_file: str | os.PathLike[str] | None = None,
    file_log_level: int = logging.INFO,
) -> None:
    """Configure the native solver's console and optional append-only log file."""

    def severity(value):
        return max(0, min(3, value // 10 - 1))

    call("Logging_enable_logging", severity(level), log_file, severity(file_log_level))
