"""Forwards registration and lookup of assembly objects to the native model."""

import ctypes as ct
from copy import copy

import numpy as np
import torch

from .._native import Array, ItemInfo, ModelHandle, check, cpu_tensors, lib
from ..interfaces import Serializable
from ._imported_part import ImportedPart
from .boundarys import Boundary_Condition, Boundary_Condition_RP
from .constraints import Couple
from .fields import Field, evaluate_field
from .loads import BaseLoad, BodyForce, Concentrate_Force, Moment, Pressure
from .mesh_builder import apply_materials, build_mesh
from .part import Instance, Part
from .reference_points import ReferencePoint

_LOAD, _BOUNDARY, _REFERENCE, _COUPLE = range(4)
_PREFIX = ("Pressure", "Boundary_Condition", "rp", "Couple")


class WorkCondition(Serializable):
    _serialized_attributes_exclude = ["_unnamed_values"]

    def __init__(self):
        """Stores the named load state of a static equilibrium."""
        self.ins_enabled = {}
        self.load_enabled = {}
        self.constraint_enabled = {}
        self.boundary_enabled = {}
        self.load_info: dict[str, torch.Tensor] = {}
        self._unnamed_values: torch.Tensor | None = (
            None  # Earlier NPZ files used insertion order.
        )


class Assembly(Serializable):
    _serialized_attributes = [
        "_parts",
        "_instances",
        "_loads",
        "_boundarys",
        "_constraints",
        "_reference_points",
    ]

    def __init__(self, model=None):
        """Borrows a native model and owns its Python design-tensor references."""
        self.device = torch.device("cpu")
        self._model = model
        self._load_tensors = {}
        self._authored = model is None
        self._parts, self._instances = {}, {}
        self._reference_points, self._loads, self._constraints, self._boundarys = (
            {},
            {},
            {},
            {},
        )
        if self._authored:
            return
        name = ct.c_char_p()
        check(lib.torchfea_instance_name(model.ptr, ct.byref(name)))
        assert name.value is not None
        self._part = ImportedPart(model, name.value.decode())
        self._instance = Instance(self._part.name)
        self._instance.part = self._part
        self._instance._RGC_index = self._instance._index_start = 0
        self._parts = {self._part.name: self._part}
        self._instances = {self._part.name: self._instance}

    @classmethod
    def _deserialize(cls, data):
        """Restores the editable definitions and rebuilds transient native handles on demand."""
        assembly = cls()
        for field in cls._serialized_attributes:
            if field in data[0]:
                setattr(assembly, field, cls._deserialize_obj(data[0][field]))
        for instance in assembly._instances.values():
            instance.part = assembly._parts.get(instance.part_name)
        return assembly

    def design_copy(self):
        """Copies the model definition for callbacks that update differentiable design tensors."""
        if not self._authored:
            return Assembly(self._snapshot())
        result = self._deserialize(self._definition_record())
        result.initialize()
        return result

    def _register(self, registry, value, name):
        """Adds one named definition and invalidates the compiled layout."""
        if name is None:
            prefix = (
                "rp" if registry is self._reference_points else type(value).__name__
            )
            number = len(registry)
            while f"{prefix}-{number}" in registry:
                number += 1
            name = f"{prefix}-{number}"
        if not name or name in registry:
            raise ValueError(f"Empty or duplicate assembly object name: {name}")
        registry[name] = value
        self._model = None
        self._initial_coordinates = None
        return name

    def add_part(self, part: Part, name=None):
        """Registers a reusable part definition."""
        self._ensure_editable_mesh()
        self._register(self._parts, part, name)

    def add_instance(self, instance: Instance, name=None):
        """Places a reusable part in the assembly."""
        self._ensure_editable_mesh()
        self._register(self._instances, instance, name)
        instance.part = self._parts.get(instance.part_name)

    def _ensure_editable_mesh(self):
        """Makes imported topology available for registry edits."""
        if not self._authored:
            self.__dict__.update(self._editable_definition().__dict__)

    def _editable_definition(self):
        """Reconstructs named editable registries from the retained native mesh and loads."""
        from ..converters.inp import _editable_controller
        from ..inp import FEA_INP

        address, size = ct.c_void_p(), ct.c_size_t()
        check(
            lib.torchfea_input_text(self._model.ptr, ct.byref(address), ct.byref(size))
        )
        text = ct.string_at(address, size.value).decode(
            "utf-8", errors="surrogateescape"
        )
        if text:
            if not hasattr(self, "_input_parts"):
                self._input_parts = _editable_controller(
                    FEA_INP.from_text(text), True
                ).assembly._parts
            parts = self._input_parts
        else:
            from .mesh_builder import restore_parts

            parts = restore_parts(self._model, self._part.nodes)
        editable = Assembly()
        for name, part in parts.items():
            editable.add_part(copy(part), name)
            editable.add_instance(Instance(name), name)
        with self._model.tensor_assembly() as model:
            for name in torch.ops.torchfea.disabled_instances(model):
                editable.get_instance(name).enabled = False
        if self._part.name:
            part = editable.get_part(self._part.name)
            part.nodes = self._part.nodes
            part.elems = self._part.elems
            part.set_nodes = self._part.set_nodes
        for kind, getter, registry in (
            (_REFERENCE, self.get_reference_point, editable._reference_points),
            (_BOUNDARY, self.get_boundary, editable._boundarys),
            (_COUPLE, self.get_constraint, editable._constraints),
            (_LOAD, self.get_load, editable._loads),
        ):
            for index in range(self._count(kind)):
                name = self._name(kind, index)
                value = getter(name)
                if kind == _LOAD:
                    parameters = value._parameters
                    value._index = value._assembly = None
                    value._parameters = parameters
                registry[name] = value
        return editable

    def _placed_instances(self):
        return dict(sorted(self._instances.items()))

    @cpu_tensors()
    def _compile(self):
        """Builds a single native equilibrium assembly in legacy coordinate order."""
        placed = self._placed_instances()
        for instance in placed.values():
            instance.part = self.get_part(instance.part_name)
        model = build_mesh(placed)
        for name, instance in placed.items():
            if instance.enabled is False:
                check(
                    lib.torchfea_set_instance_enabled(model.ptr, name.encode(), False)
                )
        target = Assembly(model)
        active_loads = {}
        for objects, register in (
            (self._reference_points, target.add_reference_point),
            (self._boundarys, target.add_boundary),
            (self._constraints, target.add_constraint),
            (self._loads, target.add_load),
        ):
            for name, obj in sorted(objects.items()):
                if objects is not self._reference_points and obj.enabled is False:
                    continue
                entry = copy(obj)
                entry._assembly = None
                register(entry, name)
                if objects is self._loads:
                    active_loads[len(active_loads)] = obj
        self._model = model
        self._active_loads = active_loads

    def _ensure_model(self):
        if self._model is None:
            self._compile()

    @cpu_tensors()
    def initialize(self, *args, **kwargs):
        """Initializes part quadrature and compiles the active assembly definition."""
        if not self._authored:
            for block in self._part.elems.values():
                block.initialize(self._part.nodes)
            return
        for part in self._parts.values():
            part.initialize()
        self._compile()
        offset = 0
        self._RGC_list_indexStart = [0]
        self._RGC_size = []
        registries = (
            self._instances,
            self._reference_points,
            self._loads,
            self._constraints,
            self._boundarys,
        )
        for registry in registries:
            for _, obj in sorted(registry.items()):
                if registry is self._instances:
                    obj.part = self.get_part(obj.part_name)
                    shape = tuple(obj.part.nodes.shape)
                    count = obj.part.nodes.numel()
                else:
                    shape = obj._RGC_requirements
                    count = int(np.prod(shape))
                self._RGC_size.append(shape)
                obj._RGC_index = len(self._RGC_list_indexStart) - 1
                obj._index_start = offset
                offset += count
                self._RGC_list_indexStart.append(offset)
        for registry in (self._loads, self._constraints, self._boundarys):
            for obj in registry.values():
                if obj.enabled is not False:
                    obj.initialize(self)
        self._build_constraint_execution_plan()
        self._RGC = [
            torch.zeros(shape, dtype=torch.float64) for shape in self._RGC_size
        ]
        for reference in self._reference_points.values():
            self._RGC[reference._RGC_index][-1] = 1e-5
        self._initial_coordinates = self._RGC2GC(self._RGC)

    def define_required_DoFs(self):
        """Rebuilds the active map after work conditions change and projects the last state."""
        if self._authored:
            if not hasattr(self, "_RGC"):
                self.initialize()
                return
            self._compile()
            self._initial_coordinates = self._RGC2GC(self._RGC)

    def _build_constraint_execution_plan(self):
        """Orders constraint callbacks by their declared input and output coordinates."""
        enabled = {
            name: obj
            for name, obj in self._constraints.items()
            if obj.enabled is not False
        }
        constraints = list(enabled.values())
        order = torch.ops.torchfea.constraint_order(
            list(enabled),
            [torch.as_tensor(obj.get_input_dofs()) for obj in constraints],
            [torch.as_tensor(obj.get_output_dofs()) for obj in constraints],
        )
        self._constraints_forward = [constraints[index] for index in order]
        self._constraints_backward = self._constraints_forward[::-1]

    def _nodes(self):
        if not self._authored:
            return self._part.nodes
        placed = self._placed_instances()
        return (
            torch.cat([ins.nodes for ins in placed.values()])
            if placed
            else torch.empty((0, 3), dtype=torch.float64)
        )

    def _sync_node_sets(self):
        self._ensure_model()
        if not self._authored:
            self._part._sync_node_sets()

    def _variables(self):
        """Collects the continuous inputs of the currently implemented assembly blocks."""
        return self._nodes(), self._load_parameters()

    def get_work_conditions(self):
        """Snapshots load values by name in the current assembly."""
        conditions = WorkCondition()
        if self._authored:
            for field, registry in self._work_registries(conditions):
                field.update({name: obj.enabled for name, obj in registry.items()})
            conditions.load_info = {
                name: obj._parameters.detach().reshape(-1).clone()
                for name, obj in sorted(self._loads.items())
            }
            return conditions
        for i in range(self._count(_LOAD)):
            value = self._load_values(i)
            conditions.load_info[self._name(_LOAD, i)] = (
                value.detach().reshape(-1).clone()
            )
        return conditions

    def _work_registries(self, conditions):
        return (
            (conditions.ins_enabled, self._instances),
            (conditions.load_enabled, self._loads),
            (conditions.constraint_enabled, self._constraints),
            (conditions.boundary_enabled, self._boundarys),
        )

    def set_work_conditions(self, conditions):
        """Restores the saved load parameters when replaying equilibrium."""
        if self._authored and getattr(conditions, "_unnamed_values", None) is None:
            changed = False
            for flags, registry in self._work_registries(conditions):
                for name, flag in flags.items():
                    changed |= registry[name].enabled != flag
                    registry[name].enabled = flag
            for name, value in conditions.load_info.items():
                self._loads[name]._parameters = value.reshape(-1)
            if changed:
                self.define_required_DoFs()
            return
        if getattr(conditions, "_unnamed_values", None) is not None:
            values = conditions._unnamed_values
            if len(values) != self._count(_LOAD):
                raise ValueError("Archived loads do not match the model")
        else:
            names = [self._name(_LOAD, i) for i in range(self._count(_LOAD))]
            if set(names) != conditions.load_info.keys():
                raise ValueError("Archived load names do not match the model")
            values = [conditions.load_info[name].reshape(-1) for name in names]
        for i, value in enumerate(values):
            self._set_load_values(i, value)

    @cpu_tensors()
    def _snapshot(self, loads=None):
        """Freezes geometry, boundary conditions and load values for a numerical solve."""
        self._sync_node_sets()
        nodes = self._nodes() if self._authored else self._part._design_nodes
        if (
            not self._authored
            and nodes is None
            and self._part._source_nodes is not None
            and self._part._source_nodes._version
        ):
            nodes = self._part._source_nodes
        model = (
            self._model.clone()
            if nodes is None
            else ModelHandle(
                lib.torchfea_with_nodes, self._model.ptr, Array.borrow(nodes)
            )
        )
        values = self._load_parameters() if loads is None else loads
        offset = 0
        for index in range(self._count(_LOAD)):
            count = self._load_width(index)
            data = values[offset : offset + count].detach().contiguous()
            check(
                lib.torchfea_set_load_parameters(model.ptr, index, Array.borrow(data))
            )
            offset += count
        if values.numel() != offset:
            raise ValueError("Load parameter count does not match the model")
        if self._authored:
            apply_materials(model, self._placed_instances())
        else:
            self._part._apply_materials(model)
        return model

    @property
    def _GC(self):
        if self._authored and getattr(self, "_initial_coordinates", None) is not None:
            return self._initial_coordinates
        self._ensure_model()
        with self._model.tensor_assembly() as model:
            mapping = torch.ops.torchfea.coordinate_map(model)
        return self._nodes().new_zeros(int((mapping >= 0).sum()))

    def initialize_dynamic(self):
        entries = []
        offset = 0
        for ins in self._placed_instances().values():
            if ins.enabled is not False:
                indices, values = ins.part.get_mass_matrix(ins.rotation_matrix)
                entries.append((indices + offset, values))
            offset += ins.nodes.numel()
        self._mass_matrix_indices = torch.cat(
            [indices for indices, _ in entries], dim=1
        )
        self._mass_matrix_values = torch.cat([values for _, values in entries])

    def assemble_mass_matrix(self, GC_now):
        with self._model.tensor_assembly() as model:
            return torch.ops.torchfea.reduced_mass(
                model, self._mass_matrix_indices, self._mass_matrix_values
            )

    def assemble_force(self, RGC=None, GC=None):
        """Assembles the reduced residual at the supplied redundant or generalized coordinates."""
        if RGC is not None:
            GC = RGC if isinstance(RGC, torch.Tensor) else self._RGC2GC(RGC)
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        return evaluate_field(Field.FORCE, self._snapshot(), GC, *self._variables())

    def _GC2RGC(self, GC):
        """Expands independent coordinates into the instance and reference-point fields."""
        self._sync_node_sets()
        with self._model.tensor_assembly() as snapshot:
            nodes, *references = torch.ops.torchfea.redundant_coordinates(
                snapshot, GC, self._nodes()
            )
        if not self._authored:
            return [nodes, *references]
        result = list(
            nodes.split(
                [len(ins.part.nodes) for ins in self._placed_instances().values()]
            )
        )
        result.extend(references)
        return result + [
            nodes.new_empty(0)
            for _ in range(
                len(self._loads) + len(self._constraints) + len(self._boundarys)
            )
        ]

    def _RGC2GC(self, RGC):
        """Collects active DOFs from instance and reference-point fields in solver order."""
        self._sync_node_sets()
        with self._model.tensor_assembly() as snapshot:
            if self._authored:
                fields = [
                    RGC[ins._RGC_index] for ins in self._placed_instances().values()
                ]
                nodes = torch.cat(fields) if fields else self._nodes()
                RGC = [
                    nodes,
                    *(
                        RGC[rp._RGC_index]
                        for _, rp in sorted(self._reference_points.items())
                    ),
                ]
            return torch.ops.torchfea.reduced_coordinates(snapshot, RGC)

    def _total_Potential_Energy(self, RGC=None, GC=None):
        """Returns the differentiable assembled potential in reduced coordinates."""
        if RGC is not None:
            GC = self._RGC2GC(RGC)
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        with self._snapshot().tensor_assembly() as snapshot:
            return torch.ops.torchfea.potential_energy(snapshot, GC, *self._variables())

    def assemble_Stiffness_Matrix(self, RGC=None, GC=None):
        """Returns the reduced residual, COO indices, and assembled tangent values."""
        if RGC is not None:
            GC = self._RGC2GC(RGC)
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        with self._snapshot().tensor_assembly() as snapshot:
            return torch.ops.torchfea.get_stiffness_matrix(snapshot, GC)

    def displacement(self, GC):
        """Expands generalized coordinates to differentiable Cartesian displacements."""
        self._sync_node_sets()
        return evaluate_field(Field.DISPLACEMENT, self._model, GC, *self._variables())

    def get_part(self, name):
        """Returns the native solid part with the specified name."""
        return self._parts[name]

    def get_instance(self, name):
        """Returns a placed instance by its assembly name."""
        return self._instances[name]

    def get_meshes(self, GC=None):
        """Builds the reference or deformed exterior mesh for visualization."""
        if self._authored:
            RGC = self._GC2RGC(GC) if GC is not None else None
            return {
                name: ins.get_mesh(RGC)
                for name, ins in self._placed_instances().items()
            }
        mesh = self._part.get_mesh()
        if GC is not None:
            with torch.no_grad():
                positions = self._part.nodes + self.displacement(GC)
            if "vtkOriginalPointIds" in mesh.point_data:
                positions = positions[mesh.point_data["vtkOriginalPointIds"]]
            mesh.points = positions.numpy()
        return {self._part.name: mesh}

    def show_all(self, GC=None):
        """Shows all instance meshes at the supplied equilibrium coordinates."""
        import pyvista as pv

        plotter = pv.Plotter()
        for mesh in self.get_meshes(GC).values():
            plotter.add_mesh(mesh, show_edges=True)
        plotter.show()

    def _count(self, kind):
        """Reads the native object count, including objects restored from archives."""
        self._ensure_model()
        count = ct.c_size_t()
        check(lib.torchfea_item_count(self._model.ptr, kind, ct.byref(count)))
        return count.value

    def _info(self, kind, index):
        """Reads the named object's native registration."""
        info = ItemInfo()
        check(lib.torchfea_get_item_info(self._model.ptr, kind, index, ct.byref(info)))
        return info

    def _name(self, kind, index):
        """Resolves names in both current and earlier native archives."""
        return self._info(kind, index).name.decode() or f"{_PREFIX[kind]}-{index}"

    def _index(self, kind, name):
        """Resolves a public object name to its native insertion index."""
        for index in range(self._count(kind)):
            if self._name(kind, index) == name:
                return index
        raise KeyError(name)

    def _new_name(self, kind, name):
        """Allocates a unique name in the assembly object's namespace."""
        names = {self._name(kind, i) for i in range(self._count(kind))}
        if name is None:
            index = len(names)
            name = f"{_PREFIX[kind]}-{index}"
            while name in names:
                index += 1
                name = f"{_PREFIX[kind]}-{index}"
        if not name or name in names:
            raise ValueError(f"Empty or duplicate assembly object name: {name}")
        return name

    def _load_kind(self, index):
        kind = ct.c_int32()
        check(lib.torchfea_load_kind(self._model.ptr, index, ct.byref(kind)))
        return kind.value

    def _load_width(self, index):
        return 1 if self._load_kind(index) == 0 else 3

    def _load_values(self, index):
        if self._authored:
            return self._active_loads[index]._parameters.reshape(-1)
        if index in self._load_tensors:
            return self._load_tensors[index]
        info = self._info(_LOAD, index)
        return torch.tensor(
            list(info.location)[: self._load_width(index)],
            dtype=torch.float64,
            device="cpu",
        )

    def _set_load_values(self, index, value):
        value = (
            torch.as_tensor(value, dtype=torch.float64, device="cpu")
            .reshape(-1)
            .contiguous()
        )
        check(
            lib.torchfea_set_load_parameters(
                self._model.ptr, index, Array.borrow(value)
            )
        )
        if self._authored:
            self._active_loads[index]._parameters = value
        else:
            self._load_tensors[index] = value

    def _load_parameters(self):
        values = [self._load_values(index) for index in range(self._count(_LOAD))]
        return (
            torch.cat(values)
            if values
            else torch.empty(0, dtype=torch.float64, device="cpu")
        )

    def add_load(self, load: BaseLoad, name: str | None = None):
        """Registers a native load and preserves the graph of all its parameters."""
        if self._authored:
            return self._register(self._loads, load, name)
        families = (Pressure, BodyForce, Concentrate_Force, Moment)
        if type(load) not in families:
            raise TypeError(f"Unsupported native load {type(load).__name__}")
        if load._assembly is not None:
            raise ValueError("Load is already bound to an assembly")
        index = self._count(_LOAD)
        if name is None:
            existing = {self._name(_LOAD, i) for i in range(index)}
            suffix = index
            while f"{type(load).__name__}-{suffix}" in existing:
                suffix += 1
            name = f"{type(load).__name__}-{suffix}"
        name = self._new_name(_LOAD, name)
        values = load._parameters.reshape(-1)
        kind = families.index(type(load))
        if not kind:
            check(
                lib.torchfea_add_pressure(
                    self._model.ptr,
                    load.instance_name.encode(),
                    load.surface_set.encode(),
                    values.detach().item(),
                    name.encode(),
                )
            )
        else:
            if values.numel() != 3:
                raise ValueError("Expected three load components")
            components = (ct.c_double * 3)(*values.detach().tolist())
            check(
                lib.torchfea_add_vector_load(
                    self._model.ptr,
                    kind,
                    load._instance_name.encode() if kind == 1 else None,
                    load._element_name.encode() if kind == 1 else None,
                    -1 if kind == 1 else self._index(_REFERENCE, load.rp_name),
                    components,
                    name.encode(),
                )
            )
        self._load_tensors[index] = values
        load._assembly, load._index = self, index
        return name

    def get_load(self, name):
        if self._authored:
            return self._loads[name]
        index = self._index(_LOAD, name)
        kind = self._load_kind(index)
        info = self._info(_LOAD, index)
        value = self._load_values(index)
        if kind == 0:
            load = Pressure(info.instance.decode(), info.set_name.decode(), value)
        elif kind == 1:
            load = BodyForce(info.instance.decode(), info.set_name.decode(), value)
        else:
            cls = Concentrate_Force if kind == 2 else Moment
            load = cls(self._name(_REFERENCE, info.reference), value)
        load._assembly, load._index = self, index
        return load

    def add_boundary(self, boundary, name=None):
        """Registers constrained translations on nodes or translations and rotations on an RP."""
        if self._authored:
            return self._register(self._boundarys, boundary, name)
        self._part._sync_node_sets()
        name = self._new_name(_BOUNDARY, name)
        is_reference = isinstance(boundary, Boundary_Condition_RP)
        axes = set(boundary.indexDoF)
        if any(axis not in range(6 if is_reference else 3) for axis in axes):
            raise ValueError("Invalid indexDoF")
        check(
            lib.torchfea_add_boundary_components(
                self._model.ptr,
                None if is_reference else boundary.instance_name.encode(),
                None if is_reference else boundary.set_nodes_name.encode(),
                self._index(_REFERENCE, boundary.rp_name) if is_reference else -1,
                sum(1 << axis for axis in axes),
                name.encode(),
            )
        )
        self._boundarys[name] = boundary
        return name

    def get_boundary(self, name):
        """Returns the boundary with its registered degrees of freedom."""
        if self._authored or name in self._boundarys:
            return self._boundarys[name]
        info = self._info(_BOUNDARY, self._index(_BOUNDARY, name))
        axes = tuple(i for i in range(6) if int(info.value) & (1 << i))
        if info.reference >= 0:
            return Boundary_Condition_RP(self._name(_REFERENCE, info.reference), axes)
        return Boundary_Condition(info.instance.decode(), info.set_name.decode(), axes)

    def add_reference_point(self, rp, name=None):
        """Registers a reference point and returns the name used by Couple."""
        if self._authored:
            return self._register(self._reference_points, rp, name)
        name = self._new_name(_REFERENCE, name)
        index = ct.c_int32()
        x, y, z = rp.node
        check(
            lib.torchfea_add_named_reference(
                self._model.ptr, x, y, z, name.encode(), ct.byref(index)
            )
        )
        return name

    def get_reference_point(self, name):
        """Reads a reference position from the native assembly."""
        if self._authored:
            return self._reference_points[name]
        info = self._info(_REFERENCE, self._index(_REFERENCE, name))
        return ReferencePoint(tuple(info.location))

    def add_constraint(self, constraint, name=None):
        """Registers a rigid coupling and returns its assembly name."""
        if self._authored:
            return self._register(self._constraints, constraint, name)
        self._part._sync_node_sets()
        name = self._new_name(_COUPLE, name)
        reference = self._index(_REFERENCE, constraint.rp_name)
        check(
            lib.torchfea_add_named_couple(
                self._model.ptr,
                constraint.instance_name.encode(),
                constraint.set_nodes_name.encode(),
                reference,
                name.encode(),
            )
        )
        return name

    def get_constraint(self, name):
        """Reads the node set and controlling reference point for a coupling."""
        if self._authored:
            return self._constraints[name]
        info = self._info(_COUPLE, self._index(_COUPLE, name))
        return Couple(
            info.instance.decode(),
            info.set_name.decode(),
            self._name(_REFERENCE, info.reference),
        )

    def delete_part(self, name):
        """Removes a named part from the assembly definition."""
        self._ensure_editable_mesh()
        self._delete(self._parts, name)

    def delete_instance(self, name):
        """Removes a named instance from the assembly definition."""
        self._ensure_editable_mesh()
        self._delete(self._instances, name)

    def delete_load(self, name):
        """Removes a named load from the assembly definition."""
        self._ensure_editable_mesh()
        self._delete(self._loads, name)

    def delete_reference_point(self, name):
        """Removes a named reference point from the assembly definition."""
        self._ensure_editable_mesh()
        self._delete(self._reference_points, name)

    def delete_constraint(self, name):
        """Removes a named constraint from the assembly definition."""
        self._ensure_editable_mesh()
        self._delete(self._constraints, name)

    def delete_boundary(self, name):
        """Removes a named boundary from the assembly definition."""
        self._ensure_editable_mesh()
        self._delete(self._boundarys, name)

    def get_object(self, name: str, obj_type: str = "auto"):
        """
        Retrieve an object from the assembly by its name.

        Args:
            name (str): The object name.
            obj_type (str): One of 'auto', 'instance', 'rp', 'load', 'constraint', 'boundary'.
                If 'auto', search all supported object containers and return the unique match.

        Returns:
            object: The requested assembly object.
        """
        self._ensure_editable_mesh()
        containers = {
            "instance": self._instances,
            "rp": self._reference_points,
            "load": self._loads,
            "constraint": self._constraints,
            "boundary": self._boundarys,
        }

        if obj_type == "auto":
            found = []
            for kind, data in containers.items():
                if name in data:
                    found.append((kind, data[name]))
            if len(found) == 0:
                raise ValueError(
                    f"Object '{name}' not found in instance/rp/load/constraint/boundary."
                )
            if len(found) > 1:
                kinds = [item[0] for item in found]
                raise ValueError(
                    f"Object name '{name}' is ambiguous in {kinds}. Please set obj_type explicitly."
                )
            return found[0][1]

        if obj_type not in containers:
            raise ValueError(
                "obj_type must be one of {'auto', 'instance', 'rp', 'load', 'constraint', 'boundary'}"
            )

        if name not in containers[obj_type]:
            raise ValueError(f"{obj_type} '{name}' not found in the model.")

        return containers[obj_type][name]

    def _delete(self, registry, name):
        if name not in registry:
            raise ValueError(f"Unknown assembly object {name!r}")
        del registry[name]
        self._model = None

    def add_loads(self, loads_dict):
        """Adds a mapping of load names to load objects."""
        for name, load in loads_dict.items():
            self.add_load(load, name)

    def delete_all_loads(self):
        """Removes all load definitions."""
        self._ensure_editable_mesh()
        self._loads.clear()
        self._model = None
