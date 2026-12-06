"""ctypes bridge for the tensor and editable-object methods in torchfea.h."""

from __future__ import annotations

import ctypes as ct
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import torch

from ._native import lib


class Value(ct.Structure):
    """Borrowed C value; compound values point to contiguous child values."""

    _fields_: ClassVar = [
        ("kind", ct.c_int32),
        ("integer", ct.c_int64),
        ("real", ct.c_double),
        ("data", ct.c_void_p),
        ("count", ct.c_size_t),
    ]


_P = ct.c_void_p
_Callback = ct.CFUNCTYPE(ct.c_int, _P, ct.c_int, ct.POINTER(Value), ct.POINTER(_P))


class Call(ct.Structure):
    """One synchronous method invocation and its optional caller-owned callback."""

    _fields_: ClassVar = [
        ("arguments", ct.POINTER(Value)),
        ("count", ct.c_size_t),
        ("callback", _Callback),
        ("context", _P),
    ]


for _name, _result, _args in (
    ("value_view", ct.POINTER(Value), [_P]),
    ("value_free", None, [_P]),
    ("tensor_retain", _P, [_P]),
    ("tensor_free", None, [_P]),
    ("object_retain", _P, [_P]),
    ("object_free", None, [_P]),
    ("object_type", ct.c_char_p, [_P]),
    ("value_copy", ct.c_int, [ct.POINTER(Value), ct.POINTER(_P)]),
):
    _fn = getattr(lib, "torchfea_" + _name)
    _fn.restype, _fn.argtypes = _result, _args

# PyTorch's AOTI interop lends an owned heap at::Tensor, including its autograd metadata.
# DLPack remains available in the same C ABI for other language runtimes.
_pointer = ct.pythonapi.PyCapsule_GetPointer
_pointer.argtypes = [ct.py_object, ct.c_char_p]
_pointer.restype = _P
_capsule = ct.pythonapi.PyCapsule_New
_capsule.argtypes = [_P, ct.c_char_p, _P]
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
        return Value(4, 0, 0, ct.cast(span, _P), len(text))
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
    return Value(kind, 0, 0, ct.cast(span, _P), len(value))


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


def _check(status: int) -> None:
    """Raise the corresponding Python exception for a C API failure."""
    if status:
        error = {1: ValueError, 3: IndexError}.get(status, RuntimeError)
        raise error(lib.torchfea_library_error().decode())


def _invoke(function: Any, args: tuple, callback: Any = None) -> Any:
    """Lend an argument tree and take ownership of the returned tree."""
    owners, tensors, errors = [], [], []
    output = _P()

    def handle(context: int, which: int, incoming: Any, outgoing: Any) -> int:
        """Invoke a user-defined method and transfer its returned tensor references to C++."""
        temporary_owners: list = []
        temporary_tensors: list = []
        try:
            result = callback(which, _unpack(incoming.contents))
            reply = _pack(result, temporary_owners, temporary_tensors)
            _check(lib.torchfea_value_copy(ct.byref(reply), outgoing))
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
        _check(status)
        return _unpack(lib.torchfea_value_view(output).contents)
    finally:
        lib.torchfea_value_free(output)
        for tensor in tensors:
            lib.torchfea_tensor_free(tensor)


def _method(name: str) -> Any:
    """Bind one explicitly exported class method of the native library."""
    function = getattr(lib, "torchfea_" + name)
    function.restype = ct.c_int
    function.argtypes = [ct.POINTER(Call), ct.POINTER(_P)]

    def invoke(*args: Any, callback: Any = None) -> Any:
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
base_load_get_parameter_storage = _getter("base_load_get_parameter_storage")
base_load_set_parameter_storage = _method("base_load_set_parameter_storage")
base_load_get_indices_force = _getter("base_load_get_indices_force")
base_load_set_indices_force = _method("base_load_set_indices_force")
base_load_get_indices_matrix = _getter("base_load_get_indices_matrix")
base_load_set_indices_matrix = _method("base_load_set_indices_matrix")
base_load_get_index_matrix_coalesce = _getter("base_load_get_index_matrix_coalesce")
base_load_set_index_matrix_coalesce = _method("base_load_set_index_matrix_coalesce")
base_obj_get_enabled = _getter("base_obj_get_enabled")
base_obj_set_enabled = _method("base_obj_set_enabled")
base_obj_get_index_start = _getter("base_obj_get_index_start")
base_obj_set_index_start = _method("base_obj_set_index_start")
base_obj_get_rgc_requirements = _getter("base_obj_get_rgc_requirements")
base_obj_set_rgc_requirements = _method("base_obj_set_rgc_requirements")
base_obj_get_rgc_index = _getter("base_obj_get_rgc_index")
base_obj_set_rgc_index = _method("base_obj_set_rgc_index")
body_force_get_instance_name = _getter("body_force_get_instance_name")
body_force_set_instance_name = _method("body_force_set_instance_name")
body_force_get_element_name = _getter("body_force_get_element_name")
body_force_set_element_name = _method("body_force_set_element_name")
body_force_get_pd_u_indices = _getter("body_force_get_pd_u_indices")
body_force_set_pd_u_indices = _method("body_force_set_pd_u_indices")
body_force_get_pd_u_values = _getter("body_force_get_pd_u_values")
body_force_set_pd_u_values = _method("body_force_set_pd_u_values")
body_force_get_instance_rgc_index = _getter("body_force_get_instance_rgc_index")
body_force_set_instance_rgc_index = _method("body_force_set_instance_rgc_index")
body_force_get_element = _getter("body_force_get_element")
body_force_set_element = _method("body_force_set_element")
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
concentrate_force_get_rp_name = _getter("concentrate_force_get_rp_name")
concentrate_force_set_rp_name = _method("concentrate_force_set_rp_name")
concentrate_force_get_rp_index = _getter("concentrate_force_get_rp_index")
concentrate_force_set_rp_index = _method("concentrate_force_set_rp_index")
continuous_load_get_continuation_factor = _getter(
    "continuous_load_get_continuation_factor"
)
continuous_load_set_continuation_factor = _method(
    "continuous_load_set_continuation_factor"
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
moment_get_rp_name = _getter("moment_get_rp_name")
moment_set_rp_name = _method("moment_set_rp_name")
moment_get_rp_index = _getter("moment_get_rp_index")
moment_set_rp_index = _method("moment_set_rp_index")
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
pressure_get_instance_name = _getter("pressure_get_instance_name")
pressure_set_instance_name = _method("pressure_set_instance_name")
pressure_get_surface_set = _getter("pressure_get_surface_set")
pressure_set_surface_set = _method("pressure_set_surface_set")
pressure_get_load_index = _getter("pressure_get_load_index")
pressure_set_load_index = _method("pressure_set_load_index")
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

body_force_get_force_density = _method("body_force_get_force_density")
body_force_set_force_density = _method("body_force_set_force_density")
pressure_get_pressure = _method("pressure_get_pressure")
pressure_set_pressure = _method("pressure_set_pressure")
concentrate_force_get_force = _method("concentrate_force_get_force")
concentrate_force_set_force = _method("concentrate_force_set_force")
moment_get_moment = _method("moment_get_moment")
moment_set_moment = _method("moment_set_moment")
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
initialize_load_definition = _method("load_initialize")
integrate_field = _method("element_integrate_field")
inverse_lumped_mass = _method("dynamic_solver_inverse_lumped_mass")
inverse_quaternion = _method("rotation_inverse_quaternion")
isotropic_constitutive = _method("material_isotropic_constitutive")
isotropic_energy = _method("material_isotropic_energy")
kinetic_energy = _method("dynamic_solver_kinetic_energy")
lame_parameters = _method("material_lame_parameters")
linear_elastic_constitutive = _method("material_linear_elastic_constitutive")
linear_elastic_energy = _method("material_linear_elastic_energy")
load_definition_response = _method("load_response")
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
scale_load = _method("load_scale")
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
surface_pressure = _method("load_surface_pressure")
with_materials = _method("assembly_with_materials")
zero_coordinates = _method("assembly_zero_coordinates")
material_response = _method("element_material_response")
solid_stiffness = _method("element_solid_stiffness")
archive_fields = _method("archive_fields")
archive_traverse = _method("archive_traverse")
archive_encode_document = _method("archive_encode_document")
archive_decode_document = _method("archive_decode_document")
