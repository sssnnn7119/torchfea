"""Library loading, C ABI prototypes, owned wrappers and the shared-runtime Tensor bridge."""
from __future__ import annotations

import ctypes as ct
import ctypes.util
from enum import IntEnum
import os
import re
from pathlib import Path
import threading

import torch

from ._signatures import HANDLE_META, OPTION_FIELDS, SIGNATURES
from ._runtime import prepare_runtime


class Dtype(IntEnum):
    """Element types understood by the public C API."""
    float64 = 0
    float32 = 1
    int64 = 2
    int32 = 3
    bool = 4


class Registry(IntEnum):
    """Named assembly registries used by enumeration and work conditions."""
    parts = 0
    instances = 1
    reference_points = 2
    loads = 3
    constraints = 4
    boundaries = 5


class Error(RuntimeError):
    """A C API status and its diagnostic copied before native cleanup."""
    def __init__(self, p_status, p_message):
        super().__init__(p_message)
        self.m_status = int(p_status)


ApplyCallback = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p)
ObjectiveCallback = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_void_p), ct.c_size_t,
                                ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p))
_library = None
_lock = threading.RLock()
_classes = {}
_dll_directories = []


def _ctype(p_type):
    """Translate a public C spelling into its exact ctypes ABI type."""
    text = re.sub(r'\bconst\b', '', p_type).strip()
    stars = text.count('*')
    base = text.replace('*', '').strip()
    if base.startswith('torchfea_handle_') or base == 'void':
        if stars == 0:
            raise TypeError(f'Invalid opaque C type: {p_type}')
        result = ct.c_void_p
        stars -= 1
    elif base == 'char' and stars:
        result = ct.c_char_p
        stars -= 1
    else:
        result = {'int': ct.c_int, 'unsigned int': ct.c_uint, 'int64_t': ct.c_int64,
                  'size_t': ct.c_size_t, 'double': ct.c_double, 'char': ct.c_char,
                  'torchfea_dtype': ct.c_int, 'torchfea_registry': ct.c_int,
                  'torchfea_apply_callback': ApplyCallback,
                  'torchfea_objective_callback': ObjectiveCallback}.get(base)
        if result is None:
            if base == 'torchfea_options_static':
                result = StaticOptions
            elif base == 'torchfea_options_contact':
                result = ContactOptions
            else:
                raise TypeError(f'Unsupported C ABI type: {p_type}')
    for _ in range(stars):
        result = ct.POINTER(result)
    return result


class StaticOptions(ct.Structure):
    """Static solver settings with native defaults and public m_ fields."""
    _fields_ = [(name, _ctype(kind)) for kind, name in OPTION_FIELDS['static']]

    def __init__(self):
        super().__init__()
        library = get_library()
        _check(library, library.torchfea_options_static_default(ct.byref(self)))


class ContactOptions(ct.Structure):
    """Contact settings with native defaults and public m_ fields."""
    _fields_ = [(name, _ctype(kind)) for kind, name in OPTION_FIELDS['contact']]

    def __init__(self):
        super().__init__()
        library = get_library()
        _check(library, library.torchfea_options_contact_default(ct.byref(self)))

    @classmethod
    def self_contact(cls):
        """Return the distinct native defaults for self-contact."""
        options = cls()
        library = get_library()
        _check(library, library.torchfea_options_contact_self_default(ct.byref(options)))
        return options


def _candidates(p_path):
    if p_path is not None or os.environ.get('TORCHFEA_LIBRARY'):
        yield os.fspath(p_path if p_path is not None else os.environ['TORCHFEA_LIBRARY'])
        return
    names = ('torchfea.dll', 'libtorchfea.dylib', 'libtorchfea.so',
             'libtorchfea.so.*', 'libtorchfea.*.dylib')
    package = Path(__file__).resolve().parent
    for name in names:
        for path in sorted(package.glob(name)):
            if path.is_file():
                yield str(path)
    # A checkout may use any build-directory name, without a machine-specific SDK path.
    for parent in package.parents:
        if (parent / 'include/torchfea.h').is_file() and (parent / 'CMakeLists.txt').is_file():
            for name in names:
                for pattern in (f'build/{name}', f'build/*/{name}', f'build/*/*/{name}'):
                    for path in sorted(parent.glob(pattern)):
                        if path.is_file():
                            yield str(path)
            break
    located = ctypes.util.find_library('torchfea')
    if located:
        yield located


def load_library(p_path=None):
    """Load the C API before creating model objects; TORCHFEA_LIBRARY can select an explicit file.

    Args:
        p_path: Optional shared-library path. Otherwise search the package, checkout builds and system.

    Returns:
        The configured ctypes.CDLL, with prototypes for the complete public C ABI.
    """
    global _library
    with _lock:
        if _library is not None:
            if p_path is not None and os.path.realpath(os.fspath(p_path)) != os.path.realpath(_library._name):
                raise RuntimeError('Select the C API library before creating TorchFEA objects.')
            return _library
        runtime_directories = prepare_runtime(Path(torch.__file__).resolve().parent)
        errors = []
        for candidate in _candidates(p_path):
            if os.name == 'nt':
                for directory in (Path(candidate).resolve().parent, *runtime_directories):
                    if directory.is_dir():
                        _dll_directories.append(os.add_dll_directory(str(directory)))
            try:
                library = ct.CDLL(candidate)
            except OSError as error:
                errors.append(str(error))
                continue
            try:
                library.torchfea_function_Runtime_get_last_error.argtypes = []
                library.torchfea_function_Runtime_get_last_error.restype = ct.c_char_p
                for name, parameters in SIGNATURES.items():
                    function = getattr(library, name)
                    function.argtypes = [_ctype(kind) for kind, _ in parameters]
                    function.restype = ct.c_int
            except AttributeError as error:
                raise ImportError(f'The C API library at {candidate} does not match this Python facade: {error}') from error
            _library = library
            return library
        detail = '; '.join(errors)
        raise ImportError('Cannot find the TorchFEA C API library. Build torchfea, install the package, '
                          'or set TORCHFEA_LIBRARY to its shared-library file.' + (' ' + detail if detail else ''))


def get_library():
    return load_library()


def _check(p_library, p_status):
    if p_status:
        message = p_library.torchfea_function_Runtime_get_last_error()
        raise Error(p_status, message.decode('utf-8', errors='replace') if message else 'C API call failed.')


class _Owned:
    """One owned C wrapper, shared by Python references and released exactly once."""
    __slots__ = ('m_pointer', 'm_library', 'm_destroy')

    def __init__(self, p_pointer, p_library, p_destroy):
        if not p_pointer:
            raise Error(1, 'Cannot adopt a null C API object.')
        self.m_pointer = p_pointer
        self.m_library = p_library
        self.m_destroy = getattr(p_library, p_destroy)

    def release(self):
        pointer, self.m_pointer = self.m_pointer, None
        return pointer

    def __del__(self):
        if getattr(self, 'm_pointer', None):
            self.m_destroy(self.m_pointer)
            self.m_pointer = None


class _Object:
    """Shared model wrapper; native registrations have independent ownership."""
    def __init__(self):
        raise TypeError(f'{type(self).__name__} is created by native getters, not directly constructed.')

    def _borrow(self):
        if self.m_handle is None:
            raise Error(1, 'The object is closed.')
        return self.m_handle.m_pointer

    def close(self):
        """Release this reference; native registrations and other retained wrappers remain alive."""
        self.m_handle = None

    @property
    def is_open(self):
        return self.m_handle is not None

    def __enter__(self):
        self._borrow()
        return self

    def __exit__(self, p_type, p_value, p_traceback):
        self.close()
        return False

    def as_type(self, p_class):
        """Retain a typed model view after validating its native archive inheritance chain."""
        if not isinstance(p_class, type) or not issubclass(p_class, _classes['Serializable']):
            raise TypeError('The requested type must be a Serializable model wrapper.')
        chain = self.class_name.split('.')
        if _normalized(p_class.__name__) not in {_normalized(item) for item in chain}:
            raise Error(1, f'{self.class_name} does not inherit {p_class.__name__}.')
        return _borrowed(p_class.__name__, self._borrow(), p_dynamic=False)


def _normalized(p_name):
    return p_name.replace('_', '').lower()


def _register_classes(p_values):
    _classes.update((name, p_values[name]) for name in HANDLE_META)


def _adopt(p_class_name, p_owner, p_dynamic=True):
    cls = _classes[p_class_name]
    if p_dynamic and issubclass(cls, _classes['Serializable']):
        # Registry getters expose base handles; recover the most specific registered Python wrapper.
        provisional = object.__new__(cls)
        provisional.m_handle = p_owner
        chain = provisional.get_class_name().split('.')
        by_name = {_normalized(name): value for name, value in _classes.items()}
        for name in reversed(chain):
            candidate = by_name.get(_normalized(name))
            if candidate is not None and issubclass(candidate, cls):
                cls = candidate
                break
    value = object.__new__(cls)
    value.m_handle = p_owner
    return value


def _borrowed(p_class_name, p_pointer, p_dynamic=True):
    library = get_library()
    _, destroy, retain = HANDLE_META[p_class_name]
    output = ct.c_void_p()
    _check(library, getattr(library, retain)(p_pointer, ct.byref(output)))
    return _adopt(p_class_name, _Owned(output.value, library, destroy), p_dynamic)


_capsule_pointer = ct.pythonapi.PyCapsule_GetPointer
_capsule_pointer.argtypes = [ct.py_object, ct.c_char_p]
_capsule_pointer.restype = ct.c_void_p
_capsule_new = ct.pythonapi.PyCapsule_New
_capsule_new.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_void_p]
_capsule_new.restype = ct.py_object


def _tensor_owner(p_tensor):
    """Retain TensorImpl, rather than importing a data pointer or detaching its graph."""
    if p_tensor is None:
        return None
    if not isinstance(p_tensor, torch.Tensor):
        raise TypeError('Tensor inputs must be torch.Tensor objects; use torch.as_tensor for host values.')
    if not hasattr(torch._C, '_tensor_impl_raw_handle') or not hasattr(torch._C, '_wrap_tensor_impl'):
        raise RuntimeError('This PyTorch build does not provide the shared-runtime Tensor capsule hooks.')
    capsule = torch._C._tensor_impl_raw_handle(p_tensor)
    pointer = _capsule_pointer(capsule, None)
    library = get_library()
    output = ct.c_void_p()
    _check(library, library.torchfea_function_Tensor_from_tensor_impl(pointer, ct.byref(output)))
    return _Owned(output.value, library, 'torchfea_destroy_tensor')


def _tensor_value(p_handle):
    library = get_library()
    pointer = ct.c_void_p()
    _check(library, library.torchfea_function_Tensor_get_tensor_impl(p_handle, ct.byref(pointer)))
    capsule = _capsule_new(pointer.value, None, None)
    return torch._C._wrap_tensor_impl(capsule)


def _invoke(p_function, *p_values):
    """Convert typed facade values to one synchronous C call and adopt all outputs."""
    library = get_library()
    spec = SIGNATURES[p_function]
    function = getattr(library, p_function)
    arguments, keep_alive, outputs = [], [], []
    values = iter(p_values)
    string_result = any(name == 'p_buffer' for _, name in spec)
    required = ct.c_size_t()
    index = 0
    while index < len(spec):
        kind, name = spec[index]
        if name == 'p_buffer':
            arguments.append(None)
        elif string_result and name == 'p_capacity':
            arguments.append(0)
        elif string_result and name == 'p_required':
            arguments.append(ct.byref(required))
        elif name.startswith('p_out_'):
            slot = ct.c_void_p() if 'torchfea_handle_' in kind else _ctype(kind[:-1].strip())()
            arguments.append(ct.byref(slot))
            outputs.append((kind, name, slot))
        else:
            value = next(values)
            if 'torchfea_handle_tensor' in kind and kind.count('*') == 1:
                owner = _tensor_owner(value)
                keep_alive.append(owner)
                arguments.append(owner.m_pointer if owner else None)
            elif 'torchfea_handle_tensor' in kind:
                owners = [_tensor_owner(item) for item in value]
                keep_alive.extend(owners)
                pointers = (ct.c_void_p * len(owners))(*(item.m_pointer for item in owners))
                keep_alive.append(pointers)
                arguments.extend((pointers, len(owners)))
                index += 1
            elif 'torchfea_handle_' in kind:
                handle_type = re.sub(r'\bconst\b', '', kind).replace('*', '').strip()
                expected = next(cls for cls, meta in HANDLE_META.items() if meta[0] == handle_type)
                if not isinstance(value, _classes[expected]):
                    raise TypeError(f'{name} must be a {expected} object.')
                arguments.append(value._borrow())
            elif kind == 'const char *const *':
                if isinstance(value, (str, bytes)):
                    raise TypeError(f'{name} requires a sequence of names.')
                encoded = [os.fspath(item).encode('utf-8') for item in value]
                array = (ct.c_char_p * len(encoded))(*encoded)
                keep_alive.extend((encoded, array))
                arguments.extend((array, len(encoded)))
                index += 1
            elif kind == 'const int64_t *':
                array = (ct.c_int64 * len(value))(*value)
                keep_alive.append(array)
                arguments.extend((array, len(value)))
                index += 1
            elif kind == 'const double *':
                if name == 'p_rest_length':
                    item = ct.c_double(value) if value is not None else None
                    keep_alive.append(item)
                    arguments.append(ct.byref(item) if item is not None else None)
                else:
                    if len(value) != 3:
                        raise ValueError(f'{name} requires exactly three components.')
                    array = (ct.c_double * 3)(*value)
                    keep_alive.append(array)
                    arguments.append(array)
            elif kind == 'const char *':
                encoded = os.fspath(value).encode('utf-8') if value is not None else None
                keep_alive.append(encoded)
                arguments.append(encoded)
            elif 'torchfea_options_' in kind:
                arguments.append(ct.byref(value) if value is not None else None)
            elif name == 'p_enabled':
                arguments.append(-1 if value is None else int(value))
            else:
                arguments.append(value)
        index += 1
    _check(library, function(*arguments))
    if string_result:
        buffer = ct.create_string_buffer(max(required.value, 1))
        arguments[next(i for i, (_, name) in enumerate(spec) if name == 'p_buffer')] = buffer
        arguments[next(i for i, (_, name) in enumerate(spec) if name == 'p_capacity')] = len(buffer)
        _check(library, function(*arguments))
        return buffer.value.decode('utf-8')
    result = []
    # Own every output before converting any Tensor or querying a model's dynamic type.
    owners = []
    for kind, name, slot in outputs:
        if 'torchfea_handle_' in kind:
            handle = kind.replace('*', '').strip()
            if handle == 'torchfea_handle_tensor':
                owners.append(_Owned(slot.value, library, 'torchfea_destroy_tensor'))
            else:
                cls = next(cls for cls, meta in HANDLE_META.items() if meta[0] == handle)
                owners.append(_Owned(slot.value, library, HANDLE_META[cls][1]))
        else:
            owners.append(None)
    for (kind, name, slot), owner in zip(outputs, owners):
        if 'torchfea_handle_tensor' in kind:
            result.append(_tensor_value(owner.m_pointer))
        elif 'torchfea_handle_' in kind:
            cls = next(cls for cls, meta in HANDLE_META.items() if meta[0] == kind.replace('*', '').strip())
            result.append(_adopt(cls, owner))
        elif name == 'p_out_enabled':
            result.append(None if slot.value < 0 else bool(slot.value))
        else:
            result.append(bool(slot.value) if name == 'p_out_converged' else slot.value)
    if not result:
        return None
    return result[0] if len(result) == 1 else tuple(result)


class Runtime:
    """Settings on the same LibTorch runtime used by PyTorch and the C API."""
    @staticmethod
    def set_default_dtype(dtype=Dtype.float64):
        library = get_library()
        _check(library, library.torchfea_function_Runtime_set_default_dtype(int(dtype)))

    @staticmethod
    def set_num_threads(thread_count):
        library = get_library()
        _check(library, library.torchfea_function_Runtime_set_num_threads(thread_count))
