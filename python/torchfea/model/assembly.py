"""Forwards registration and lookup of assembly objects to the native model."""

from __future__ import annotations

import ctypes as ct
from functools import partial
from typing import TYPE_CHECKING, Any, Self

import torch

from torchfea import _native, _records

from .._binding import BindingOwner
from ..interfaces import Serializable
from ._registry import Registry, registry_view
from .boundarys import Boundary_Condition, Boundary_Condition_RP
from .constraints import Couple
from .fields import Field, evaluate_field
from .loads import BaseLoad, BodyForce, Concentrate_Force, Moment, Pressure
from .part import Instance, Part
from .reference_points import ReferencePoint

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pyvista as pv

    from torchfea.model.boundarys.base import BaseBoundary
    from torchfea.model.constraints.base import BaseConstraint
    from torchfea.model.obj_base import BaseObj


_LOAD: int
_BOUNDARY: int
_REFERENCE: int
_COUPLE: int
_LOAD, _BOUNDARY, _REFERENCE, _COUPLE = range(4)
_PREFIX: tuple[str, str, str, str] = ("Pressure", "Boundary_Condition", "rp", "Couple")


class WorkCondition(Serializable):
    """
    Store enabled assembly objects and their current load parameters.

    Attributes:
        ins_enabled: Active state of each named instance.
        load_enabled: Active state of each named load.
        constraint_enabled: Active state of each named constraint.
        boundary_enabled: Active state of each named boundary.
        load_info: Load parameter tensors keyed by registered load names.
        _unnamed_values: Load values in insertion order, used when reading older result archives.
    """

    ins_enabled: dict[str, bool]
    load_enabled: dict[str, bool]
    constraint_enabled: dict[str, bool]
    boundary_enabled: dict[str, bool]
    load_info: dict[str, torch.Tensor]
    _unnamed_values: torch.Tensor | None

    def __init__(self) -> None:
        """Stores the named load state of a static equilibrium."""
        self.ins_enabled = {}
        self.load_enabled = {}
        self.constraint_enabled = {}
        self.boundary_enabled = {}
        self.load_info = {}
        self._unnamed_values = None  # Earlier NPZ files used insertion order.


class Assembly(BindingOwner):
    """
    Manage the parts, placed instances, boundary conditions, constraints and loads of a model.

    Attributes:
        device: CPU device used for the assembly’s public coordinate and load tensors.
        _model: Handle retaining the compiled native model.
        _parts: Reusable part definitions keyed by name.
        _instances: Placed instances keyed by their assembly names.
        _reference_points: Reference points keyed by their assembly names.
        _loads: Dictionary to store loads with load names as keys and Load objects
            as values.
        _constraints: Constraints keyed by their registered names.
        _boundarys: Boundary conditions keyed by their registered names.
        _initial_coordinates: Initial reduced coordinate vector cached after
            initialization.
        _RGC_list_indexStart: Record the start index of the RGC
        _RGC: record the redundant generalized coordinates
        _mass_matrix_indices: The indices of the mass matrix
        _mass_matrix_values: The values of the mass matrix
    """

    @property
    def _initial_coordinates(self) -> torch.Tensor | None:
        """Return the native initial_coordinates value.

        Returns:
            Initial reduced coordinate vector cached after.
        """
        return _native.assembly_get_initial_coordinates(self._definition_fields)

    @_initial_coordinates.setter
    def _initial_coordinates(self, value: torch.Tensor | None) -> None:
        """Update the native initial_coordinates value.

        Args:
            value: Initial reduced coordinate vector cached after.
        """
        _native.assembly_set_initial_coordinates(self._definition_fields, value)

    @property
    def _mass_matrix_indices(self) -> torch.Tensor | None:
        """Return the native mass_matrix_indices value.

        Returns:
            The indices of the mass matrix.
        """
        return _native.assembly_get_mass_matrix_indices(self._definition_fields)

    @_mass_matrix_indices.setter
    def _mass_matrix_indices(self, value: torch.Tensor | None) -> None:
        """Update the native mass_matrix_indices value.

        Args:
            value: The indices of the mass matrix.
        """
        _native.assembly_set_mass_matrix_indices(self._definition_fields, value)

    @property
    def _mass_matrix_values(self) -> torch.Tensor | None:
        """Return the native mass_matrix_values value.

        Returns:
            The values of the mass matrix.
        """
        return _native.assembly_get_mass_matrix_values(self._definition_fields)

    @_mass_matrix_values.setter
    def _mass_matrix_values(self, value: torch.Tensor | None) -> None:
        """Update the native mass_matrix_values value.

        Args:
            value: The values of the mass matrix.
        """
        _native.assembly_set_mass_matrix_values(self._definition_fields, value)

    _model: _native.ModelHandle | None
    _definition: _native.AssemblyDefinition
    device: torch.device

    def _invalidate_model(self) -> None:
        """Discard the numerical snapshot and reduced state after a registry edit."""
        self._model = None
        self._initial_coordinates = None

    @property
    def _parts(self) -> Registry[Part]:
        """Return the live part registry owned by the native assembly."""
        return registry_view(
            self,
            _native.assembly_get_parts,
            _native.assembly_get_parts(self._definition),
            self._invalidate_model,
        )

    @_parts.setter
    def _parts(self, values: Mapping[str, Part]) -> None:
        """Replace the registered part definitions and invalidate the compiled model.

        Args:
            values: Objects keyed by registration name.
        """
        self._parts._replace(
            values, partial(_native.assembly_set_parts, self._definition)
        )

    @property
    def _instances(self) -> Registry[Instance]:
        """Return the live instance registry owned by the native assembly."""
        return registry_view(
            self,
            _native.assembly_get_instances,
            _native.assembly_get_instances(self._definition),
            self._invalidate_model,
        )

    @_instances.setter
    def _instances(self, values: Mapping[str, Instance]) -> None:
        """Replace the registered instance definitions and invalidate the compiled model.

        Args:
            values: Objects keyed by registration name.
        """
        self._instances._replace(
            values, partial(_native.assembly_set_instances, self._definition)
        )

    @property
    def _loads(self) -> Registry[BaseLoad]:
        """Return the live load registry owned by the native assembly."""
        return registry_view(
            self,
            _native.assembly_get_loads,
            _native.assembly_get_loads(self._definition),
            self._invalidate_model,
        )

    @_loads.setter
    def _loads(self, values: Mapping[str, BaseLoad]) -> None:
        """Replace the registered load definitions and invalidate the compiled model.

        Args:
            values: Objects keyed by registration name.
        """
        self._loads._replace(
            values, partial(_native.assembly_set_loads, self._definition)
        )

    @property
    def _boundarys(self) -> Registry[BaseBoundary]:
        """Return the live boundary registry owned by the native assembly."""
        return registry_view(
            self,
            _native.assembly_get_boundaries,
            _native.assembly_get_boundaries(self._definition),
            self._invalidate_model,
        )

    @_boundarys.setter
    def _boundarys(self, values: Mapping[str, BaseBoundary]) -> None:
        """Replace the registered boundary definitions and invalidate the compiled model.

        Args:
            values: Objects keyed by registration name.
        """
        self._boundarys._replace(
            values, partial(_native.assembly_set_boundaries, self._definition)
        )

    @property
    def _constraints(self) -> Registry[BaseConstraint]:
        """Return the live constraint registry owned by the native assembly."""
        return registry_view(
            self,
            _native.assembly_get_constraints,
            _native.assembly_get_constraints(self._definition),
            self._invalidate_model,
        )

    @_constraints.setter
    def _constraints(self, values: Mapping[str, BaseConstraint]) -> None:
        """Replace the registered constraint definitions and invalidate the compiled model.

        Args:
            values: Objects keyed by registration name.
        """
        self._constraints._replace(
            values, partial(_native.assembly_set_constraints, self._definition)
        )

    @property
    def _reference_points(self) -> Registry[ReferencePoint]:
        """Return the live rp registry owned by the native assembly."""
        return registry_view(
            self,
            _native.assembly_get_reference_points,
            _native.assembly_get_reference_points(self._definition),
            self._invalidate_model,
        )

    @_reference_points.setter
    def _reference_points(self, values: Mapping[str, ReferencePoint]) -> None:
        """Replace the registered rp definitions and invalidate the compiled model.

        Args:
            values: Objects keyed by registration name.
        """
        self._reference_points._replace(
            values, partial(_native.assembly_set_reference_points, self._definition)
        )

    def __init__(self, model: _native.ModelHandle | None = None) -> None:
        """
        Create binding views over the native definition and optional compiled model.

        Args:
            model: Handle to the native model definition.
        """
        self.device = torch.device("cpu")
        self._model = model
        self._definition = _native.AssemblyDefinition()
        if model is not None:
            self._restore_model(model)

    @classmethod
    def _deserialize(cls, data: tuple[Any, Any]) -> Self:
        """
        Restores the editable definitions and rebuilds transient native handles on demand.

        Args:
            data: Data to parse or restore in the current record.

        Returns:
            An instance of this class with the requested state.
        """
        assembly: Self = cls()
        _records.deserialize(cls, data, assembly)
        for instance in assembly._instances.values():
            instance.part = assembly._parts.get(instance.part_name)
        return assembly

    def design_copy(self) -> Assembly:
        """
        Copies the model definition for callbacks that update differentiable design tensors.

        Returns:
            Design copy.
        """
        result: Self = self._deserialize(self._definition_record())
        result.initialize()
        return result

    def _register(self, registry: Registry, value: Any, name: str | None) -> str:
        """
        Adds one named definition and invalidates the compiled layout.

        Args:
            registry: Mapping of registered names to assembly objects.
            value: Value to store or convert.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        prefix: str = (
            "rp" if isinstance(value, ReferencePoint) else type(value).__name__
        )
        return registry.add(name, value, prefix)

    def add_part(self, part: Part, name: str | None = None) -> None:
        """
        Registers a reusable part definition.

        Args:
            part: Part definition providing local geometry and element blocks.
            name: Name used for registration or lookup.
        """
        self._register(self._parts, part, name)

    def add_instance(self, instance: Instance, name: str | None = None) -> None:
        """
        Places a reusable part in the assembly.

        Args:
            instance: Instance that owns the selected mesh region.
            name: Name used for registration or lookup.
        """
        self._register(self._instances, instance, name)
        instance.part = self._parts.get(instance.part_name)

    def _restore_model(self, model: _native.ModelHandle) -> None:
        """Populate the normal part and object registries from an archived native model.

        Args:
            model: Source model holding the saved mesh, boundary conditions and loads.
        """
        from .mesh_builder import restore_parts

        address, size, instance = ct.c_void_p(), ct.c_size_t(), ct.c_char_p()
        _native.check(
            _native.lib.torchfea_model_input_text(
                model.ptr, ct.byref(address), ct.byref(size)
            )
        )
        _native.check(
            _native.lib.torchfea_assembly_instance_name(model.ptr, ct.byref(instance))
        )
        parts: dict[str, Part] = restore_parts(
            model, ct.string_at(address, size.value), (instance.value or b"").decode()
        )
        # Read every archived item before registry edits invalidate the original numerical snapshot.
        items = [
            (registry, self._name(kind, index), self._read_item(kind, index))
            for kind, registry in (
                (_REFERENCE, self._reference_points),
                (_BOUNDARY, self._boundarys),
                (_COUPLE, self._constraints),
                (_LOAD, self._loads),
            )
            for index in range(self._count(kind))
        ]
        for name, part in parts.items():
            self._parts[name] = part
            placement: Instance = Instance(name)
            placement.part = part
            self._instances[name] = placement
        with model.tensor_assembly() as snapshot:
            for name in _native.disabled_instances(snapshot):
                self._instances[name].enabled = False
        for registry, name, item in items:
            registry[name] = item
        # Recompile the same editable definition used for all other models on demand.
        self._model = None

    def _placed_instances(self) -> dict[str, Instance]:
        """
        Collect the placed instances in deterministic assembly order.

        Returns:
            Instances ordered by their assembly names.
        """
        return dict(sorted(self._instances.items()))

    @_native.cpu_tensors()
    def _compile(self) -> None:
        """Builds a single native equilibrium assembly in legacy coordinate order."""
        for instance in self._instances.values():
            instance.part = self.get_part(instance.part_name)
        definition: int = self._definition.compile()
        try:
            self._model = _native.ModelHandle(
                _native.lib.torchfea_model_from_definition, definition
            )
        finally:
            _native.lib.torchfea_assembly_release_snapshot(definition)

    def _ensure_model(self) -> None:
        """Compile the assembly if its native model is stale."""
        if self._model is None:
            self._compile()

    @_native.cpu_tensors()
    def initialize(self, *args: Any, **kwargs: Any) -> None:
        """
        Initializes part quadrature and compiles the active assembly definition.

        Args:
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.
        """
        for part in self._parts.values():
            part.initialize()
        self._compile()
        self._definition.initialize_layout()
        for group in (self._constraints, self._boundarys):
            for item in group.values():
                if item.enabled is not False:
                    item.initialize(self)
        active = [
            (name, c) for name, c in self._constraints.items() if c.enabled is not False
        ]
        self._definition.plan_constraints(
            [name for name, c in active],
            [torch.as_tensor(c.get_input_dofs()) for name, c in active],
            [torch.as_tensor(c.get_output_dofs()) for name, c in active],
        )
        self._initial_coordinates = self._RGC2GC(self._RGC)

    @property
    def _RGC_list_indexStart(self) -> list[int]:
        """Return the native offsets of the redundant coordinate blocks.

        Returns:
            Prefix sums in assembly order.
        """
        return self._definition.offsets()

    @property
    def _RGC(self) -> list[torch.Tensor]:
        """Read the current redundant coordinates.

        Returns:
            CPU tensor views of the native coordinate blocks.
        """
        return self._definition.coordinates()

    @_RGC.setter
    def _RGC(self, fields: list[torch.Tensor]) -> None:
        """Replace the redundant coordinate blocks after a solve.

        Args:
            fields: Current coordinates in assembly order.
        """
        self._definition.set_coordinates(fields)

    def define_required_DoFs(self) -> None:
        """Rebuilds the active map after work conditions change and projects the last state."""
        if not self._definition.offsets():
            self.initialize()
            return
        self._compile()
        self._initial_coordinates = self._RGC2GC(self._RGC)

    def _variables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Collects the continuous inputs of the currently implemented assembly blocks.

        Returns:
            Variables.
        """
        return self._definition.nodes(), self._definition.parameters()

    def get_work_conditions(self) -> WorkCondition:
        """
        Snapshots load values by name in the current assembly.

        Returns:
            Get work conditions.
        """
        conditions: WorkCondition = WorkCondition()
        (
            conditions.ins_enabled,
            conditions.load_enabled,
            conditions.constraint_enabled,
            conditions.boundary_enabled,
            conditions.load_info,
        ) = self._definition.work_conditions()
        return conditions

    def set_work_conditions(self, conditions: WorkCondition) -> None:
        """
        Restores the saved load parameters when replaying equilibrium.

        Args:
            conditions: Active objects and load values for this solve.
        """
        if getattr(conditions, "_unnamed_values", None) is not None:
            self._ensure_model()
            names: list[str] = [
                self._name(_LOAD, index) for index in range(self._count(_LOAD))
            ]
            if len(names) != len(conditions._unnamed_values):
                raise ValueError("Archived loads do not match the model")
            values = dict(zip(names, conditions._unnamed_values))
        else:
            values = conditions.load_info
        changed: bool = self._definition.set_work_conditions(
            (
                conditions.ins_enabled,
                conditions.load_enabled,
                conditions.constraint_enabled,
                conditions.boundary_enabled,
                values,
            )
        )
        if changed:
            self.define_required_DoFs()

    @_native.cpu_tensors()
    def _snapshot(self, loads: torch.Tensor | None = None) -> _native.ModelHandle:
        """
        Freezes geometry, boundary conditions and load values for a numerical solve.

        Args:
            loads: Applied load parameters in assembly order.

        Returns:
            Snapshot.
        """
        self._ensure_model()
        nodes: torch.Tensor = self._definition.nodes()
        model: _native.ModelHandle = _native.ModelHandle(
            _native.lib.torchfea_assembly_with_nodes,
            self._model.ptr,
            _native.Array.borrow(nodes),
        )
        values: torch.Tensor = self._definition.parameters() if loads is None else loads
        values = values.detach().contiguous()
        _native.check(
            _native.lib.torchfea_assembly_set_all_load_parameters(
                model.ptr, _native.Array.borrow(values)
            )
        )
        with model.tensor_assembly() as source:
            updated: int = self._definition.material_snapshot(source)
        try:
            _native.check(
                _native.lib.torchfea_assembly_apply_material_snapshot(
                    model.ptr, updated
                )
            )
        finally:
            _native.lib.torchfea_assembly_release_snapshot(updated)
        return model

    @property
    def _GC(self) -> torch.Tensor:
        """
        Return the initial generalized coordinates for the current reduction.

        Returns:
            Initial generalized coordinates for the current reduction.
        """
        if getattr(self, "_initial_coordinates", None) is not None:
            return self._initial_coordinates
        self._ensure_model()
        with self._model.tensor_assembly() as model:
            return _native.zero_coordinates(model, self._definition.nodes())

    def initialize_dynamic(self) -> None:
        """Prepare transient fields for time integration."""
        instances = list(self._placed_instances().values())
        entries = [
            i.part.get_mass_matrix(i.rotation_matrix) if i.enabled is not False else ()
            for i in instances
        ]
        self._mass_matrix_indices, self._mass_matrix_values = _native.collect_entries(
            entries, [i.nodes.numel() for i in instances]
        )

    def assemble_mass_matrix(
        self, GC_now: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Map sparse mass entries to the independent coordinates.

        Args:
            GC_now: Current independent generalized coordinates.

        Returns:
            Sparse mass indices and values in reduced coordinates.
        """
        with self._model.tensor_assembly() as model:
            return _native.reduced_mass(
                model, self._mass_matrix_indices, self._mass_matrix_values
            )

    def assemble_force(
        self, RGC: list[torch.Tensor] | None = None, GC: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Assembles the reduced residual at the supplied redundant or generalized coordinates.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Reduced residual at the supplied redundant or generalized coordinates.
        """
        if RGC is not None:
            GC = RGC if isinstance(RGC, torch.Tensor) else self._RGC2GC(RGC)
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        return evaluate_field(Field.FORCE, self._snapshot(), GC, *self._variables())

    def _GC2RGC(self, GC: torch.Tensor) -> list[torch.Tensor]:
        """
        Expands independent coordinates into the instance and reference-point fields.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            GC2RGC.
        """
        self._ensure_model()
        with self._model.tensor_assembly() as snapshot:
            return self._definition.expand(snapshot, GC)

    def _RGC2GC(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Collects active DOFs from instance and reference-point fields in solver order.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            RGC2GC.
        """
        self._ensure_model()
        with self._model.tensor_assembly() as snapshot:
            return self._definition.reduce(snapshot, RGC)

    def _total_Potential_Energy(
        self, RGC: list[torch.Tensor] | None = None, GC: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Returns the differentiable assembled potential in reduced coordinates.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Differentiable assembled potential in reduced coordinates.
        """
        if RGC is not None:
            GC = self._RGC2GC(RGC)
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        with self._snapshot().tensor_assembly() as snapshot:
            return _native.potential_energy(snapshot, GC, *self._variables())

    def assemble_Stiffness_Matrix(
        self, RGC: list[torch.Tensor] | None = None, GC: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns the reduced residual, COO indices, and assembled tangent values.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Reduced residual, sparse tangent indices and tangent values.
        """
        if RGC is not None:
            GC = self._RGC2GC(RGC)
        if GC is None:
            raise ValueError("Either RGC or GC must be provided.")
        with self._snapshot().tensor_assembly() as snapshot:
            return _native.get_stiffness_matrix(snapshot, GC)

    def displacement(self, GC: torch.Tensor) -> torch.Tensor:
        """
        Expands generalized coordinates to differentiable Cartesian displacements.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Displacement.
        """
        self._ensure_model()
        return evaluate_field(Field.DISPLACEMENT, self._model, GC, *self._variables())

    def get_part(self, name: str) -> Part:
        """
        Returns the native solid part with the specified name.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Native solid part with the specified name.
        """
        return self._parts[name]

    def get_instance(self, name: str) -> Instance:
        """
        Returns a placed instance by its assembly name.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Placed instance by its assembly name.
        """
        return self._instances[name]

    def get_meshes(self, GC: torch.Tensor | None = None) -> dict[str, pv.DataSet]:
        """
        Builds the reference or deformed exterior mesh for visualization.

        Args:
            GC: Independent generalized coordinates in assembly order.

        Returns:
            Reference or deformed exterior mesh for visualization.
        """
        RGC: list[torch.Tensor] | None = self._GC2RGC(GC) if GC is not None else None
        return {
            name: ins.get_mesh(RGC) for name, ins in self._placed_instances().items()
        }

    def show_all(self, GC: torch.Tensor | None = None) -> None:
        """
        Shows all instance meshes at the supplied equilibrium coordinates.

        Args:
            GC: Independent generalized coordinates in assembly order.
        """
        import pyvista as pv

        plotter: Any = pv.Plotter()
        for mesh in self.get_meshes(GC).values():
            plotter.add_mesh(mesh, show_edges=True)
        plotter.show()

    def _count(self, kind: int) -> int:
        """
        Reads the native object count, including objects restored from archives.

        Args:
            kind: Native enumeration identifying the type of assembly entry.

        Returns:
            Native object count, including objects restored from archives.
        """
        self._ensure_model()
        count: ct.c_size_t = ct.c_size_t()
        _native.check(
            _native.lib.torchfea_assembly_item_count(
                self._model.ptr, kind, ct.byref(count)
            )
        )
        return count.value

    def _info(self, kind: int, index: int) -> _native.ItemInfo:
        """
        Reads the named object's native registration.

        Args:
            kind: Native enumeration identifying the type of assembly entry.
            index: Zero-based position in the requested collection.

        Returns:
            Named object's native registration.
        """
        info: _native.ItemInfo = _native.ItemInfo()
        _native.check(
            _native.lib.torchfea_assembly_get_item_info(
                self._model.ptr, kind, index, ct.byref(info)
            )
        )
        return info

    def _name(self, kind: int, index: int) -> str:
        """
        Resolves names in both current and earlier native archives.

        Args:
            kind: Native enumeration identifying the type of assembly entry.
            index: Zero-based position in the requested collection.

        Returns:
            Name.
        """
        return self._info(kind, index).name.decode() or f"{_PREFIX[kind]}-{index}"

    def _load_kind(self, index: int) -> int:
        """
        Identify the native load type at the given index.

        Args:
            index: Zero-based position in the requested collection.

        Returns:
            Load kind.
        """
        kind: ct.c_int32 = ct.c_int32()
        _native.check(
            _native.lib.torchfea_assembly_load_kind(
                self._model.ptr, index, ct.byref(kind)
            )
        )
        return kind.value

    def _read_item(self, kind: int, index: int) -> BaseObj:
        """Create a binding from a native solver archive entry.

        Args:
            kind: Native item family.
            index: Registration position in the archive.

        Returns:
            Model object with its native definition fields.
        """
        info: _native.ItemInfo = self._info(kind, index)
        if kind == _REFERENCE:
            return ReferencePoint(tuple(info.location))
        if kind == _COUPLE:
            return Couple(
                info.instance.decode(),
                info.set_name.decode(),
                self._name(_REFERENCE, info.reference),
            )
        if kind == _BOUNDARY:
            axes: tuple[int, ...] = tuple(
                i for i in range(6) if int(info.value) & (1 << i)
            )
            if info.reference >= 0:
                return Boundary_Condition_RP(
                    self._name(_REFERENCE, info.reference), axes
                )
            return Boundary_Condition(
                info.instance.decode(), info.set_name.decode(), axes
            )
        load_type: int = self._load_kind(index)
        tensor: ct.c_void_p = ct.c_void_p()
        _native.check(
            _native.lib.torchfea_assembly_get_load_tensor(
                self._model.ptr, index, ct.byref(tensor)
            )
        )
        value: torch.Tensor = _native.take_tensor(tensor.value)
        if load_type == 0:
            return Pressure(info.instance.decode(), info.set_name.decode(), value)
        if load_type == 1:
            return BodyForce(info.instance.decode(), info.set_name.decode(), value)
        cls: type[Concentrate_Force | Moment] = (
            Concentrate_Force if load_type == 2 else Moment
        )
        return cls(self._name(_REFERENCE, info.reference), value)

    def add_load(self, load: BaseLoad, name: str | None = None) -> str:
        """
        Registers a native load and preserves the graph of all its parameters.

        Args:
            load: The load to be added.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._loads, load, name)

    def get_load(self, name: str) -> BaseLoad:
        """
        Retrieve a load from the FEA model.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Load from the FEA model.
        """
        return self._loads[name]

    def add_boundary(self, boundary: BaseBoundary, name: str | None = None) -> str:
        """
        Registers constrained translations on nodes or translations and rotations on an RP.

        Args:
            boundary: Boundary condition to register with the assembly.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._boundarys, boundary, name)

    def get_boundary(self, name: str) -> BaseBoundary:
        """
        Returns the boundary with its registered degrees of freedom.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Boundary with its registered degrees of freedom.
        """
        return self._boundarys[name]

    def add_reference_point(self, rp: ReferencePoint, name: str | None = None) -> str:
        """
        Registers a reference point and returns the name used by Couple.

        Args:
            rp: Reference point to register with the assembly.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._reference_points, rp, name)

    def get_reference_point(self, name: str) -> ReferencePoint:
        """
        Reads a reference position from the native assembly.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Reference position from the native assembly.
        """
        return self._reference_points[name]

    def add_constraint(
        self, constraint: BaseConstraint, name: str | None = None
    ) -> str:
        """
        Registers a rigid coupling and returns its assembly name.

        Args:
            constraint: Kinematic constraint to register with the assembly.
            name: Name used for registration or lookup.

        Returns:
            Name under which the object was registered.
        """
        return self._register(self._constraints, constraint, name)

    def get_constraint(self, name: str) -> BaseConstraint:
        """
        Reads the node set and controlling reference point for a coupling.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Node set and controlling reference point for a coupling.
        """
        return self._constraints[name]

    def delete_part(self, name: str) -> None:
        """
        Removes a named part from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._parts, name)

    def delete_instance(self, name: str) -> None:
        """
        Removes a named instance from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._instances, name)

    def delete_load(self, name: str) -> None:
        """
        Removes a named load from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._loads, name)

    def delete_reference_point(self, name: str) -> None:
        """
        Removes a named reference point from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._reference_points, name)

    def delete_constraint(self, name: str) -> None:
        """
        Removes a named constraint from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._constraints, name)

    def delete_boundary(self, name: str) -> None:
        """
        Removes a named boundary from the assembly definition.

        Args:
            name: Name used for registration or lookup.
        """
        self._delete(self._boundarys, name)

    def get_object(
        self, name: str, obj_type: str = "auto"
    ) -> BaseObj | Part | BaseLoad:
        """
        Retrieve an object from the assembly by its name.

        Args:
            name (str): The object name.
            obj_type (str): One of 'auto', 'instance', 'rp', 'load', 'constraint', 'boundary'.
                If 'auto', search all supported object containers and return the unique match.

        Returns:
            object: The requested assembly object.
        """
        try:
            kind: str = self._definition.resolve(obj_type, name)
        except RuntimeError as error:
            raise ValueError(str(error)) from error
        return self._wrap_fields(self._definition.registry(kind).get(name))

    def _delete(self, registry: Registry[Any], name: str) -> None:
        """
        Remove a named definition and invalidate the cached model.

        Args:
            registry: Mapping of registered names to assembly objects.
            name: Name used for registration or lookup.
        """
        if name not in registry:
            raise ValueError(f"Unknown assembly object {name!r}")
        del registry[name]

    def add_loads(self, loads_dict: dict[str, BaseLoad]) -> None:
        """
        Adds a mapping of load names to load objects.

        Args:
            loads_dict: A dictionary where keys are load names and values are
                Load.Force_Base objects.
        """
        for name, load in loads_dict.items():
            self.add_load(load, name)

    def delete_all_loads(self) -> None:
        """Removes all load definitions."""
        self._loads.clear()
        self._model = None
